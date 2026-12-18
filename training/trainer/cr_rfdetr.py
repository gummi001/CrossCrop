from __future__ import annotations

import contextlib
import functools
import importlib
import inspect
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

import cr_aug
from cr_common import (PRED, SCRIPTS, Ctx, bad, check_prediction_files, done_info, dump_samples, exit_code,
                       finish_inference, finish_training, free_gpu, info, mark_trained, ok, paper_meta, parse_args,
                       run_cmd,
                       sha256_file, start, step, stop, update_meta, versions, write_check_report)
from cr_registry import CHECKS_DIR, COMPONENTS, site_path

REPLICATE_DIR = SCRIPTS / "replicate"
PAIRED_OUT = site_path("RFDETR_PAIRED_OUT")
PAPER_SYSTEM = COMPONENTS["RF-DETR-Seg-xl"]["paper_system"]
RFDETR_VERSION = "1.8.3"
PRETRAIN_SHA = "77d67f2b8033"
SELECTED = "checkpoint_best_total.pth"
MARKER, SIZES = "cr_train_transform.pids", "cr_train_sizes.txt"

PINNED = {REPLICATE_DIR / "rfdetr_seeds.py": "12a60a1fe9aa0acbd5fa5cff3829b82f65029487d0d6fb5c67d82efe10100eb6",
          REPLICATE_DIR / "adapt_rfdetr_fewshot.py": "9c90b632fcbaf445928402a50a2696b633616eee60aea5eb66b699911f472db7",
          REPLICATE_DIR / "training_config_rfdetr_seg_xlarge_corn_1008_150ep.json":
              "972ed312f4012950ee66d9a2162f6227add39ea2311ec74448f45d7db47227cd",
          SCRIPTS / "infer_rfdetr_seg.py": "447ea86a1daba1a33c15bf876f2a9654068bf95e47cde80b46cd491967a19595",
          SCRIPTS / "common_is.py": "191c8062912073f03ec6809ee4512b9acbd6ad351f93db562545cc5639eb49cd"}

CHANGED = ("seed", "output_dir", "resume")
ABLATION = {"multi_scale": False}
EXPORT_FLAGS = {"model_class": "--model-class", "resolution": "--resolution", "score_threshold": "--score-threshold",
                "mask_threshold": "--mask-threshold", "max_det": "--max-det", "seed": "--seed"}
EXPORT_KEYS = ("category_id", *EXPORT_FLAGS)
KNOWN_KEYS = {"boxes", "masks", "labels", "image_id", "area", "iscrowd", "orig_size", "size"}
NS_KEYS = ("dataset_file", "dataset_dir", "resolution", "square_resize_div_64", "multi_scale", "expanded_scales",
           "do_random_resize_via_padding", "augmentation_backend", "aug_config", "segmentation_head", "num_workers",
           "persistent_workers")
BUILDER = re.compile(r"^def (make_\w*transforms\w*)\(", re.M)
WATCH = re.compile(r"multi_scale|do_random_resize_via_padding|augmentation_backend|aug_config|make_\w*transforms"
                   r"|interpolate\(")
FLIPS = ((False, False), (True, False), (False, True), (True, True))
RAW_GAP, OUT_GAP = 1.5, 2.5


class ProcessRng:
    def __init__(self):
        self.key = self.rng = None

    def get(self) -> np.random.Generator:
        import torch
        key = (os.getpid(), torch.initial_seed())
        if key != self.key:
            self.key, self.rng = key, np.random.default_rng(key[1])
        return self.rng


class TrainTransform:
    def __init__(self, val_tf, recipe: str, marker: Path | None):
        self.val_tf, self.augment, self.p, self.marker = val_tf, recipe == "commonaug", cr_aug.params(recipe), marker
        self._rng, self._marked = ProcessRng(), None

    def __call__(self, img, target):
        if self.marker is not None and self._marked != os.getpid():
            self._marked = os.getpid()
            with open(self.marker, "a") as f:
                f.write(f"{self._marked}\n")
        if self.augment:
            img, target = augment(img, target, cr_aug.draw(self._rng.get(), self.p))
        return self.val_tf(img, target)

    def __repr__(self) -> str:
        pre = f"cr_aug {self.p} (one draw per sample), then " if self.augment else ""
        return f"TrainTransform({pre}rfdetr's validation transform {self.val_tf!r})"


def check_pair(img, target) -> None:
    if not isinstance(img, Image.Image) or img.mode != "RGB":
        raise TypeError(f"commonaug expects a PIL RGB image, got {type(img).__name__} {getattr(img, 'mode', '')}")
    boxes = target.get("boxes") if isinstance(target, dict) else None
    if boxes is None or boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"commonaug expects target['boxes'] of shape (N, 4), got {getattr(boxes, 'shape', boxes)}")
    masks = target.get("masks")
    if masks is not None and tuple(masks.shape) != (len(boxes), img.size[1], img.size[0]):
        raise ValueError(f"target['masks'] {tuple(masks.shape)} does not match {len(boxes)} boxes on {img.size}")
    odd = [k for k in target if k not in KNOWN_KEYS and not (hasattr(target[k], "numel") and target[k].numel() == 0)]
    if odd:
        raise ValueError(f"target keys {odd} would have to move with a flip; commonaug flips boxes and masks only")


def flipped(t, dims: list):
    out = t.clone()
    out.copy_(t.flip(dims))
    return out


def flip_target(target: dict, w: int, h: int, hflip: bool, vflip: bool) -> dict:
    out = dict(target)
    if not (hflip or vflip):
        return out
    b, nb = target["boxes"], target["boxes"].clone()
    if hflip:
        nb[:, 0], nb[:, 2] = w - b[:, 2], w - b[:, 0]
    if vflip:
        nb[:, 1], nb[:, 3] = h - b[:, 3], h - b[:, 1]
    out["boxes"] = nb
    if "masks" in target:
        out["masks"] = flipped(target["masks"], [d for d, f in ((-1, hflip), (-2, vflip)) if f])
    return out


def augment(img, target: dict, d: dict):
    check_pair(img, target)
    arr = cr_aug.flip_array(cr_aug.hsv_rgb(np.asarray(img), d["gains"]), d["hflip"], d["vflip"])
    return Image.fromarray(arr), flip_target(target, img.size[0], img.size[1], d["hflip"], d["vflip"])


def forced(hflip: bool, vflip: bool) -> dict:
    return {**cr_aug.params("noaug"), "hflip_p": float(hflip), "vflip_p": float(vflip)}


def builders() -> dict:
    import rfdetr
    root = Path(rfdetr.__file__).resolve().parent
    found = {}
    for path in sorted(root.rglob("*.py")):
        names = BUILDER.findall(path.read_text(errors="ignore"))
        if not names:
            continue
        mod = importlib.import_module(".".join(["rfdetr", *path.relative_to(root).with_suffix("").parts])
                                      .removesuffix(".__init__"))
        for name in names:
            fn = getattr(mod, name, None)
            if callable(fn) and next(iter(inspect.signature(fn).parameters), None) == "image_set":
                found[f"{mod.__name__}.{name}"] = fn
    return found


def wrap(fn, recipe: str, marker: Path | None, made: dict):
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def build(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        if bound.arguments["image_set"] != "train":
            tf = fn(*args, **kwargs)
            made["other"].append((bound.arguments["image_set"], tf))
            return tf
        bound.arguments["image_set"] = "val"
        tt = TrainTransform(fn(*bound.args, **bound.kwargs), recipe, marker)
        made["train"].append(tt)
        return tt

    return build


def install(recipe: str, marker: Path | None = None) -> tuple:
    found = builders()
    if not found:
        stop("no rfdetr function make_*transforms*(image_set, ...): the training transform cannot be replaced")
    made = {"train": [], "other": []}
    for fn in found.values():
        new = wrap(fn, recipe, marker, made)
        for mod in [m for n, m in list(sys.modules.items()) if n.split(".")[0] == "rfdetr" and m is not None]:
            for attr, val in list(vars(mod).items()):
                if val is fn:
                    setattr(mod, attr, new)
    return made, found


def watch_train_inputs(path: Path):
    import torch
    seen = set(path.read_text().split()) if path.is_file() else set()

    def hook(module, args):
        if module.training and type(module).__name__ == "LWDETR":
            x = getattr(args[0], "tensors", args[0]) if args else None
            shape = getattr(x, "shape", None)
            size = type(x).__name__ if shape is None else "x".join(map(str, shape[-2:]))
            if size not in seen:
                seen.add(size)
                with open(path, "a") as f:
                    f.write(f"{size}\n")

    return torch.nn.modules.module.register_module_forward_pre_hook(hook)


def replicate_modules():
    sys.dont_write_bytecode = True
    if str(REPLICATE_DIR) not in sys.path:
        sys.path.append(str(REPLICATE_DIR))
    import adapt_rfdetr_fewshot
    import rfdetr_seeds
    return rfdetr_seeds, adapt_rfdetr_fewshot


def pin_problems(pinned: dict) -> list:
    got = {p: sha256_file(p) if p.is_file() else "missing" for p in pinned}
    return [f"{p}: sha256 {got[p][:12]}, pinned copy {want[:12]}" for p, want in pinned.items() if got[p] != want]


def train_kwargs(train_cfg: dict, out_dir: Path, seed: int, recipe: str, resume: Path | None = None,
                 smoke: bool = False) -> dict:
    kwargs = {k: v for k, v in train_cfg.items() if k not in CHANGED}
    kwargs.update(output_dir=str(out_dir), seed=seed, **({} if recipe == "paper" else ABLATION))
    if resume is not None:
        kwargs["resume"] = str(resume)
    if smoke:
        kwargs["epochs"] = 1
    return kwargs


def changed_keys(a: dict, b: dict) -> set:
    return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}


def config_problems(written: dict, kwargs: dict) -> list:
    return [f"{k}: rfdetr wrote {written.get(k)!r}, passed {v!r}" for k, v in kwargs.items()
            if k != "resume" and written.get(k) != v]


def train(ctx, resume: bool) -> None:
    seeds, adapt = replicate_modules()
    train_cfg, model_cfg = seeds.paper_config()
    last = ctx.train_dir / "last.ckpt"
    if resume and not last.is_file():
        stop(f"{ctx.train_dir} has files but no last.ckpt to resume: move {ctx.dir} aside and resubmit", 3)
    kwargs = train_kwargs(train_cfg, ctx.train_dir, ctx.seed, ctx.recipe, last if resume else None,
                          ctx.mode == "smoke")
    patched = ctx.recipe != "paper"
    found = install(ctx.recipe, ctx.train_dir / MARKER)[1] if patched else {}
    changes = {k: [train_cfg.get(k), kwargs.get(k)] for k in sorted(changed_keys(train_cfg, kwargs))}
    update_meta(ctx, paper_config=str(seeds.CONFIG), train_kwargs=kwargs, changed_from_paper=changes,
                train_transform_builders=sorted(found), rfdetr=adapt.rfdetr_info())
    hook = watch_train_inputs(ctx.train_dir / SIZES)
    seeds.seed_all(ctx.seed)
    model = seeds.build(model_cfg)
    model.train(**kwargs)
    hook.remove()
    del model
    free_gpu(ctx.run_id)
    verify_training(ctx, model_cfg["resolution"], kwargs, patched)


def verify_training(ctx, resolution: int, kwargs: dict, patched: bool) -> None:
    marker, sizes, written = (ctx.train_dir / f for f in (MARKER, SIZES, "training_config.json"))
    pids = set(marker.read_text().split()) if marker.is_file() else set()
    seen = set(sizes.read_text().split()) if sizes.is_file() else set()
    if written.is_file():
        wrong = config_problems(json.load(open(written))["train_config"], kwargs)
    else:
        wrong = [f"{written} missing"]
    if patched and not pids:
        wrong.append("rfdetr trained without the run's training transform")
    if patched and seen != {f"{resolution}x{resolution}"}:
        wrong.append(f"training batches were {sorted(seen)}, expected only {resolution}x{resolution}")
    if wrong:
        stop(f"{ctx.run_id}: " + "; ".join(wrong))
    mark_trained(ctx, output_dir=str(ctx.train_dir), selected=SELECTED, train_input_sizes=sorted(seen),
                 **({"train_transform_processes": len(pids)} if patched else {}))


def finish(ctx) -> None:
    import torch
    seeds, adapt = replicate_modules()
    out = Path(json.load(open(ctx.trained_path))["output_dir"])
    ckpt = out / SELECTED
    if not ckpt.is_file():
        stop(f"{ckpt} missing")
    missing, unused, reshaped = adapt.key_audit(adapt.build(ckpt, num_classes=1), ckpt)
    if missing or unused or reshaped:
        stop(f"{ckpt} on {adapt.MODEL_CLASS}: {len(missing)} missing, {len(unused)} unused, {len(reshaped)} reshaped")
    kept = seeds.weights(ckpt)
    equals = [n for n in ("checkpoint_best_ema.pth", "checkpoint_best_regular.pth")
              if (out / n).is_file() and seeds.same_weights(seeds.weights(out / n), kept)]
    finish_training(ctx, ckpt, f"{SELECTED}: rfdetr's better of its best regular and best EMA checkpoints by IS-Valid "
                               "segm mAP@[.50:.95], the file the paper kept",
                    extra_files=[out / "training_config.json"], kept_equals=equals,
                    kept_global_step=torch.load(ckpt, map_location="cpu", weights_only=False).get("global_step"),
                    model_class=adapt.MODEL_CLASS, resolution=adapt.RESOLUTION)


def export_args(meta: dict, flags: dict) -> list:
    missing = [k for k in flags if k not in meta]
    if missing:
        stop(f"paper meta {meta.get('out_json', '')} lacks {missing}")
    return [a for k, flag in flags.items() for a in (flag, str(meta[k]))]


def paper_export(ds: str, model_class: str, resolution: int) -> dict:
    meta = paper_meta(PAPER_SYSTEM, ds)
    if not meta:
        stop(f"{PRED / PAPER_SYSTEM / f'{ds}_meta.json'} missing: no paper export settings for {ds}")
    if (meta.get("model_class"), meta.get("resolution")) != (model_class, resolution):
        stop(f"{PAPER_SYSTEM}/{ds}_meta.json: {meta.get('model_class')} at {meta.get('resolution')}, "
             f"expected {model_class} at {resolution}")
    export_args(meta, EXPORT_FLAGS)
    return meta


def infer_cmd(adapt, ckpt: Path, system: str, image_dir: Path, coco_json: Path, out: Path, meta: dict) -> list:
    return [sys.executable, str(adapt.INFER), "--model-id", system, "--checkpoint", str(ckpt),
            "--image-dir", str(image_dir), "--coco-json", str(coco_json), "--out-json", str(out),
            "--device", "cuda:0", *export_args(meta, EXPORT_FLAGS)]


def existing_prediction(pred: Path, want: dict) -> bool:
    meta = pred.with_name(f"{pred.stem}_meta.json")
    if not pred.exists() and not meta.exists():
        return False
    if pred.exists() and meta.exists() and all(json.load(open(meta)).get(k) == v for k, v in want.items()):
        return True
    stop(f"{pred} exists but its {meta.name} does not carry this run's {want}; move it aside")


def predict(ctx) -> None:
    _, adapt = replicate_modules()
    done = done_info(ctx)
    ckpt, sha = Path(done["weights"]), done["weights_sha256"]
    system = ctx.run["systems"][0]
    metas = {ds: paper_export(ds, adapt.MODEL_CLASS, adapt.RESOLUTION) for ds in ctx.datasets}
    step(f"{system}: {adapt.MODEL_CLASS} {ckpt.name} {sha[:12]} on {len(ctx.datasets)} dataset(s)")
    for ds in ctx.datasets:
        out = ctx.pred_json(system, ds)
        if not existing_prediction(out, {"checkpoint_sha256": sha}) and run_cmd(
                infer_cmd(adapt, ckpt, system, ctx.image_dir(ds), ctx.dataset_json(ds), out, metas[ds]),
                cwd=SCRIPTS) != 0:
            stop(f"{system} on {ds} failed")
    finish_inference(ctx, {system: check_prediction_files(ctx, system, "checkpoint_sha256", sha, EXPORT_KEYS,
                                                          paper_system=PAPER_SYSTEM)})


def coco_pair(coco: dict, image_dir: Path, image_id: int) -> tuple:
    from pycocotools import mask as mask_utils
    im = next(i for i in coco["images"] if i["id"] == image_id)
    img = Image.open(image_dir / im["file_name"]).convert("RGB")
    w, h = img.size
    anns = [a for a in coco["annotations"] if a["image_id"] == image_id and not a.get("iscrowd", 0)]
    boxes = np.array([[x, y, x + bw, y + bh] for x, y, bw, bh in (a["bbox"] for a in anns)], np.float32).reshape(-1, 4)
    boxes[:, 0::2], boxes[:, 1::2] = boxes[:, 0::2].clip(0, w), boxes[:, 1::2].clip(0, h)
    masks = [mask_utils.decode(mask_utils.merge(mask_utils.frPyObjects(a["segmentation"], h, w))) for a in anns]
    return img, {"boxes": boxes, "masks": np.array(masks, dtype=bool).reshape(-1, h, w)}


def describe(d: dict) -> str:
    return f"hflip {int(d['hflip'])} vflip {int(d['vflip'])} S x{1 + d['gains'][1]:.2f} V x{1 + d['gains'][2]:.2f}"


def dump_train_samples(ctx) -> None:
    if ctx.recipe == "paper":
        info("paper recipe: rfdetr's own training transforms, nothing patched; no samples dumped")
        return
    import torch
    seeds, _ = replicate_modules()
    root = Path(seeds.paper_config()[0]["dataset_dir"]) / "train"
    coco = json.load(open(root / "_annotations.coco.json"))
    rng, p = np.random.default_rng(ctx.seed), cr_aug.params(ctx.recipe)
    out = []
    for im in sorted(coco["images"], key=lambda i: i["id"])[:4]:
        img, tgt = coco_pair(coco, root, im["id"])
        d = cr_aug.draw(rng, p)
        img, tgt = augment(img, {k: torch.as_tensor(v) for k, v in tgt.items()}, d)
        out.append({"image": np.asarray(img), "boxes": np.asarray(tgt["boxes"]), "masks": np.asarray(tgt["masks"]),
                    "note": f"{ctx.recipe} {describe(d)}"})
    dump_samples(ctx, out)


class Tee:
    def __init__(self):
        self.parts, self.stream = [], sys.stdout

    def write(self, s: str) -> int:
        self.parts.append(s)
        return self.stream.write(s)

    def flush(self) -> None:
        self.stream.flush()


def guarded(fn, *args):
    try:
        return fn(*args)
    except (Exception, SystemExit) as e:
        bad(f"{fn.__name__}: {type(e).__name__}: {e}")
        return None


def pil_flip(img: Image.Image, hflip: bool, vflip: bool) -> Image.Image:
    if hflip:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return img.transpose(Image.Transpose.FLIP_TOP_BOTTOM) if vflip else img


def box_mask_gaps(boxes_xyxy: np.ndarray, masks: np.ndarray) -> np.ndarray:
    out = []
    for b, m in zip(np.asarray(boxes_xyxy, np.float64), np.asarray(masks)):
        ys, xs = np.nonzero(m)
        out.append(np.abs(np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]) - b).max() if xs.size else np.nan)
    return np.array(out)


def cxcywh_to_xyxy(boxes: np.ndarray, w: int, h: int) -> np.ndarray:
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    return np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2],
                    1) * [w, h, w, h]


def mirrored_cxcywh(boxes: np.ndarray, hflip: bool, vflip: bool) -> np.ndarray:
    out = np.array(boxes, dtype=np.float64)
    if hflip:
        out[:, 0] = 1 - out[:, 0]
    if vflip:
        out[:, 1] = 1 - out[:, 1]
    return out


def output_gap(pair) -> float:
    _, t = pair
    h, w = np.shape(t["masks"])[-2:]
    return float(np.nanmedian(box_mask_gaps(cxcywh_to_xyxy(t["boxes"], w, h), t["masks"])))


def raw_diff(a, b) -> list:
    (ia, ta), (ib, tb) = a, b
    out = [] if np.array_equal(np.asarray(ia), np.asarray(ib)) else ["image"]
    ba, bb = np.asarray(ta["boxes"], np.float64), np.asarray(tb["boxes"], np.float64)
    if ba.shape != bb.shape or not np.allclose(ba, bb, atol=1e-3):
        out.append("boxes")
    ma, mb = np.asarray(ta["masks"]).astype(bool), np.asarray(tb["masks"]).astype(bool)
    return out + ([] if ma.shape == mb.shape and np.array_equal(ma, mb) else ["masks"])


def output_diff(a, b) -> list:
    (ia, ta), (ib, tb) = a, b
    out = [] if np.array_equal(np.asarray(ia), np.asarray(ib)) else ["image"]
    if set(ta) != set(tb):
        return out + [f"keys {sorted(set(ta) ^ set(tb))}"]
    return out + [k for k in ta if not np.array_equal(np.asarray(ta[k]), np.asarray(tb[k]))]


def pair_flip_problems(img, tgt, aimg, atgt, hflip: bool, vflip: bool) -> list:
    out = [] if np.array_equal(np.asarray(aimg), np.asarray(pil_flip(img, hflip, vflip))) else ["image"]
    m, am = np.asarray(tgt["masks"]), np.asarray(atgt["masks"])
    if am.shape != m.shape or not np.array_equal(am, cr_aug.flip_array(m, hflip, vflip, hw_axes=(1, 2))):
        return out + ["masks"]
    g0, g1 = box_mask_gaps(tgt["boxes"], m), box_mask_gaps(atgt["boxes"], am)
    if not np.allclose(g0, g1, atol=1e-4, equal_nan=True):
        out.append("boxes moved off their masks")
    return out + [k for k in tgt if k not in ("boxes", "masks")
                  and not np.array_equal(np.asarray(tgt[k]), np.asarray(atgt[k]))]


def capture(ds, tt: TrainTransform, p: dict, idx: int = 0):
    real, tt.val_tf, tt.p = tt.val_tf, (lambda img, tgt: (img, tgt)), p
    try:
        return ds[idx]
    finally:
        tt.val_tf = real


def rf_dataset(model, kwargs: dict, image_set: str) -> tuple:
    from rfdetr._namespace import build_namespace
    from rfdetr.datasets import build_dataset
    ns = build_namespace(model.model_config, model.get_train_config(**kwargs))
    return build_dataset(image_set, ns, model.model_config.resolution), ns


def built(made: dict, fn) -> tuple:
    n_train, n_other = len(made["train"]), len(made["other"])
    result = fn()
    return result, made["train"][n_train:], [tf for s, tf in made["other"][n_other:] if s == "val"]


def check_env() -> None:
    import multiprocessing
    _, adapt = replicate_modules()
    rf = adapt.rfdetr_info()
    for k, v in rf.items():
        info(f"{k}: {v}")
    (ok if rf["rfdetr_version"] == RFDETR_VERSION else bad)(f"rfdetr {rf['rfdetr_version']} (paper and earlier "
                                                            f"runs: {RFDETR_VERSION})")
    info(f"DataLoader workers start by {multiprocessing.get_start_method()}")


def check_recipe(ctx):
    seeds, adapt = replicate_modules()
    train_cfg, model_cfg = seeds.paper_config()
    pre = Path(model_cfg["pretrain_weights"])
    sha = adapt.sha256(pre) if pre.is_file() else "missing"
    (ok if sha.startswith(PRETRAIN_SHA) else bad)(f"pretrained {pre}: sha256 {sha[:12]} (earlier runs {PRETRAIN_SHA})")
    data = Path(train_cfg["dataset_dir"])
    for split, want in (("train", 147), ("valid", 18)):
        n = len(json.load(open(data / split / "_annotations.coco.json"))["images"])
        (ok if n == want else bad)(f"{data / split}: {n} images (paper {want})")
    kwargs = train_kwargs(train_cfg, CHECKS_DIR / ctx.run_id / "rfdetr", ctx.seed, ctx.recipe)
    diff = changed_keys(train_cfg, kwargs)
    allowed = set(CHANGED) | (set() if ctx.recipe == "paper" else set(ABLATION))
    (ok if diff <= allowed else bad)("changed from the paper train_config: " + ", ".join(
        f"{k} {train_cfg.get(k)!r} -> {kwargs.get(k, '<unset>')!r}" for k in sorted(diff)))
    seeds.seed_all(0)
    model = seeds.build(model_cfg, device="cpu")
    got = model.model_config.model_dump()
    diff = {k: (v, got.get(k)) for k, v in model_cfg.items()
            if k not in ("pretrain_weights", "device", "model_name") and got.get(k) != v}
    (ok if not diff else bad)("model config = the paper's" + (f"; differs: {diff}" if diff else ""))
    cfg = model.get_train_config(**kwargs).model_dump()
    ignored = sorted(set(kwargs) - set(cfg))
    altered = {k: (v, cfg[k]) for k, v in kwargs.items() if k in cfg and cfg[k] != v and k != "output_dir"}
    (ok if not ignored and not altered else bad)(f"rfdetr reads all {len(kwargs)} train keys as passed" if not (
        ignored or altered) else f"rfdetr ignores {ignored}, alters {altered}")
    net = type(model.model.model).__name__
    (ok if net == "LWDETR" else bad)(f"the network is {net} (the batch-size watcher looks for LWDETR)")
    paired = PAIRED_OUT / "training_config.json"
    if paired.is_file():
        s1 = json.load(open(paired))["train_config"]
        diff = sorted(changed_keys(train_cfg, s1))
        (ok if set(diff) <= set(CHANGED) and s1.get("seed") == 1 else bad)(
            f"RF-DETR-Seg-xl-s1 ran the paper train_config at seed {s1.get('seed')}, changing only {diff}")
        if ctx.recipe == "paper":
            diff = sorted(changed_keys(s1, kwargs) - {"seed", "output_dir"})
            (ok if not diff else bad)("this run passes RF-DETR-Seg-xl-s1's recorded train_config but for seed and "
                                      "output dir" + (f"; also differs in {diff}" if diff else ""))
    else:
        info(f"{paired} not found: the pairing with RF-DETR-Seg-xl-s1 rests on rfdetr_seeds.py")
    return SimpleNamespace(model=model, kwargs=kwargs, train_cfg=train_cfg)


def check_sources(found: dict) -> None:
    import rfdetr
    for name, fn in found.items():
        info(f"replaced {name}{inspect.signature(fn)}:\n{inspect.getsource(fn)}")
    root = Path(rfdetr.__file__).resolve().parent
    hits = [f"{p.relative_to(root)}:{i}: {line.strip()}" for p in sorted(root.rglob("*.py"))
            for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1) if WATCH.search(line)]
    info(f"{len(hits)} rfdetr lines on scales, augmentation and transform builders:\n"
         + "\n".join(f"        {h[:160]}" for h in hits[:250]))


def check_transforms(ctx, rf) -> None:
    made, found = install(ctx.recipe)
    check_sources(found)
    (tr, ns), tts, _ = built(made, lambda: rf_dataset(rf.model, rf.kwargs, "train"))
    for k in NS_KEYS:
        info(f"rfdetr namespace {k} = {getattr(ns, k, '<absent>')!r}")
    backend = getattr(ns, "augmentation_backend", "cpu")
    (ok if backend == "cpu" else bad)(f"augmentation backend {backend!r}: no GPU-side augmentation")
    (va, _), _, vals = built(made, lambda: rf_dataset(rf.model, rf.kwargs, "val"))
    paper_kwargs = {**rf.kwargs, **{k: rf.train_cfg[k] for k in ABLATION}}
    _, _, paper_vals = built(made, lambda: rf_dataset(rf.model, paper_kwargs, "val"))
    if not (len(tts) == len(vals) == len(paper_vals) == 1):
        bad(f"the patched builders made {len(tts)} train and {len(vals)}/{len(paper_vals)} val transforms, expected 1")
        return
    tt, val_tf, paper_val_tf = tts[0], vals[0], paper_vals[0]
    info(f"training transform as it will run: {tt!r}")
    (ok if (len(tr), len(va)) == (147, 18) else bad)(f"rfdetr datasets: {len(tr)} train, {len(va)} val images")

    noaug = cr_aug.params("noaug")
    raws = [capture(tr, tt, noaug) for _ in range(3)]
    img, tgt = raws[0]
    iid = int(np.asarray(tgt["image_id"]).reshape(-1)[0])
    root = Path(ns.dataset_dir) / "train"
    ref = coco_pair(json.load(open(root / "_annotations.coco.json")), root, iid)
    diffs = [raw_diff(r, ref) for r in raws]
    (ok if not any(diffs) else bad)(f"the training transform receives the annotation as is (image {iid}, "
                                    f"{len(ref[1]['boxes'])} instances, 3 reads)"
                                    + (f": {diffs}" if any(diffs) else ""))
    info("target: " + ", ".join(f"{k} {tuple(np.shape(v))} {getattr(v, 'dtype', type(v).__name__)}"
                                for k, v in tgt.items()))
    gap = float(np.nanmedian(box_mask_gaps(tgt["boxes"], tgt["masks"])))
    (ok if gap <= RAW_GAP else bad)(f"boxes are pixel xyxy on their masks (median gap {gap:.2f} px)")
    want = val_tf(*capture(tr, tt, noaug))
    diffs = [output_diff(tr[0], want) for _ in range(3)]
    (ok if not any(diffs) else bad)(("flips off and zero gains" if tt.augment else "noaug") + ": the training sample "
                                    "equals rfdetr's validation transform of it, tensor and target (3 reads)"
                                    + (f": {diffs}" if any(diffs) else ""))
    diff = output_diff(paper_val_tf(*capture(tr, tt, noaug)), want)
    (ok if not diff else bad)("multi_scale=False leaves rfdetr's validation transform unchanged"
                              + (f": {diff}" if diff else ""))
    gap = output_gap(want)
    (ok if gap <= OUT_GAP else bad)(f"after the validation transform: image {tuple(np.shape(want[0]))}, boxes "
                                    f"normalized cxcywh on masks {tuple(np.shape(want[1]['masks']))[-2:]} "
                                    f"(median gap {gap:.2f} px)")
    if tt.augment:
        check_commonaug(ctx, tr, tt, want)


def check_commonaug(ctx, tr, tt: TrainTransform, want) -> None:
    samples = []
    for hf, vf in FLIPS[1:]:
        raw, aug = capture(tr, tt, cr_aug.params("noaug")), capture(tr, tt, forced(hf, vf))
        wrong = pair_flip_problems(*raw, *aug, hf, vf)
        (ok if not wrong else bad)(f"hflip {hf}, vflip {vf}: image is the PIL flip, masks flipped, every box on its "
                                   f"mask as before" + (f": {wrong}" if wrong else ""))
        tt.p = forced(hf, vf)
        out = tr[0]
        err = float(np.abs(np.asarray(out[1]["boxes"], np.float64)
                           - mirrored_cxcywh(np.asarray(want[1]["boxes"]), hf, vf)).max())
        gap = output_gap(out)
        (ok if err < 1e-4 and gap <= OUT_GAP else bad)(f"  after the validation transform: boxes mirrored (max error "
                                                       f"{err:.1e}), median gap to masks {gap:.2f} px")
        samples.append({"image": np.asarray(aug[0]), "boxes": np.asarray(aug[1]["boxes"]),
                        "masks": np.asarray(aug[1]["masks"]).astype(bool),
                        "note": f"forced hflip {int(hf)} vflip {int(vf)}"})
    img, tgt = capture(tr, tt, cr_aug.params("noaug"))
    g = np.array([0.0, 0.5, -0.3])
    aimg, atgt = augment(img, tgt, {"hflip": False, "vflip": False, "gains": g})
    (ok if np.array_equal(np.asarray(aimg), cr_aug.hsv_rgb(np.asarray(img), g)) and all(
        atgt[k] is tgt[k] for k in tgt) else bad)("HSV gains reach the image as cr_aug.hsv_rgb; target untouched")
    tt.p = cr_aug.params("commonaug")
    dump_samples(ctx, samples, "check_flips", out_dir=CHECKS_DIR / ctx.run_id / "samples")


def check_outputs(ctx) -> None:
    info(f"run dir {ctx.dir} ({'exists' if ctx.dir.exists() else 'new'}); training writes only to {ctx.train_dir}")
    for s in ctx.run["systems"]:
        n = len(list((ctx.pred_root / s).glob("*.json")))
        (info if not n or ctx.done_path.exists() else bad)(f"predictions {ctx.pred_root / s}: {n} files")
    _, adapt = replicate_modules()
    for ds in ctx.datasets:
        meta = guarded(paper_export, ds, adapt.MODEL_CLASS, adapt.RESOLUTION)
        if meta is not None:
            ok(f"{ds}: export as {PAPER_SYSTEM}: " + " ".join(export_args(meta, EXPORT_FLAGS)))


def check(ctx) -> int:
    tee = Tee()
    with contextlib.redirect_stdout(tee):
        step(f"{ctx.run_id}: check ({ctx.recipe}, seed {ctx.seed})")
        for k, v in versions(("torch", "rfdetr")).items():
            info(f"{k} {v}")
        wrong = pin_problems(PINNED)
        for w in wrong:
            bad(w)
        if not wrong:
            ok("rfdetr_seeds.py, adapt_rfdetr_fewshot.py, the paper train_config and the inference code are the "
               "pinned copies")
        guarded(check_env)
        rf = guarded(check_recipe, ctx)
        if ctx.recipe == "paper":
            ok("paper recipe: rfdetr's own training transforms and multi-scale batches, nothing patched")
        elif rf is not None:
            guarded(check_transforms, ctx, rf)
        guarded(check_outputs, ctx)
        code = exit_code()
    write_check_report(ctx.run_id, "".join(tee.parts).splitlines())
    return code


def main() -> int:
    args = parse_args("RF-DETR-Seg XLarge: paper-recipe seed run, commonaug and noaug runs of the paper train_config")
    ctx = Ctx(args.run_id, args.mode, "RF-DETR-Seg-xl")
    if ctx.mode == "check":
        return check(ctx)
    wrong = pin_problems(PINNED)
    if wrong:
        stop("; ".join(wrong))
    state = start(ctx, modules=("torch", "rfdetr"), allow_resume=True)
    if state in ("train", "resume"):
        if ctx.mode == "smoke":
            dump_train_samples(ctx)
        train(ctx, state == "resume")
    if state in ("train", "resume", "select"):
        finish(ctx)
    predict(ctx)
    return exit_code()


if __name__ == "__main__":
    raise SystemExit(main())
