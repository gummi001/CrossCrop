from __future__ import annotations

import contextlib
import copy
import importlib
import io
import json
import os
import re
import sys
import traceback
from pathlib import Path

import cr_aug
import cr_common as cc
import cr_sam_common as sc
from cr_registry import DATASETS, ROOT, SCRIPTS, site_path

COMPONENT = "SAM3"
PAPER_SYSTEM = "SAM3"
TRAIN_DIR = site_path("SAM3_TRAIN_DIR")
CFG_DIR = TRAIN_DIR / "configs"
PAPER_CFG = ROOT / "model_weights" / "SAM3" / "config.yaml"
PAPER_CKPT = ROOT / "model_weights" / "SAM3" / "SAM3.pt"
PAPER_CKPT_SHA256 = "5f34b4aec66c33746245e29e79b9b5c9d041be9b61d1b06fbd49f2e6ed9f1723"
BASE = site_path("SAM3_BASE_WEIGHTS")
BASE_SHA256 = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
BPE = site_path("SAM3_BPE_PATH")
HEADER = "# @package _global_\ndefaults:\n  - _self_\n\n"
SHA_KEY = "finetuned_checkpoint_sha256"
MODULES = ("torch", "torchvision", "numpy", "cv2", "hydra", "omegaconf")

PAPER = {"trainer.seed_value": 123, "trainer.checkpoint.save_freq": 1, "trainer.mode": "train",
         "trainer.val_epoch_freq": 2, "scratch.max_data_epochs": 60, "scratch.train_batch_size": 8,
         "scratch.resolution": 1008, "launcher.gpus_per_node": 2}
EPOCHS, TRAIN_STEPS, RESOLUTION, TRAIN_IMAGES, VALID_IMAGES, SAVE_FREQ = 60, 540, 1008, 147, 18, 2
SMOKE_IMAGES = 16
KEYS = ("trainer.seed_value", "paths.experiment_log_dir", "trainer.checkpoint.save_freq")
SMOKE_KEYS = ("odinw_train.num_images", "scratch.max_data_epochs")
LIST_KEY, VAL_KEY = "odinw_train.train_transforms", "odinw_train.val_transforms"
LISTS = {
    "paper": ["FlexibleFilterFindGetQueries", "RandomizeInputBbox", "DecodeRle", "RandomResizeAPI", "PadToSizeAPI",
              "ToTensorAPI", "FlexibleFilterFindGetQueries", "NormalizeAPI", "FlexibleFilterFindGetQueries"],
    "val": ["DecodeRle", "RandomResizeAPI", "ToTensorAPI", "NormalizeAPI"],
}
LISTS["noaug"] = LISTS["paper"]
LISTS["commonaug"] = LISTS["paper"][:5] + ["Sam3CommonAug"] + LISTS["paper"][5:]
WHY = {
    "trainer.seed_value": "the run's seed; rank r is seeded with (seed + r) x 60, so seeds on two GPUs differ by >= 2",
    "paths.experiment_log_dir": "this run's train/ folder",
    "trainer.checkpoint.save_freq": f"1 -> {SAVE_FREQ}: a checkpoint is ~10 GB; as in the earlier SAM3-s1/SAM3-s3, "
                                    f"every second epoch is kept (checkpoint_2 ... checkpoint_60, ~300 GB) and "
                                    f"selection scores each of them",
    "odinw_train.train_transforms": "noaug: the multi-scale RandomResizeAPI (squares of 480-992 px, padded at a "
                                    "random offset to 1008) replaced by val_transforms' RandomResizeAPI (one 1008 "
                                    "square, so PadToSizeAPI pads nothing); filters, RandomizeInputBbox (kept but "
                                    "inactive: these text-only queries carry no input box), DecodeRle, "
                                    "ToTensorAPI, NormalizeAPI kept; commonaug: as noaug plus "
                                    "cr_sam_transforms.Sam3CommonAug after PadToSizeAPI and before ToTensorAPI "
                                    "(uint8 PIL image; Ultralytics also applies HSV and flips after its resize)",
    "odinw_train.num_images": f"smoke only: {SMOKE_IMAGES} training images",
    "scratch.max_data_epochs": "smoke only: 1 epoch",
}
SELECTION = ("max IS-Valid COCO segm AP (maxDets 100) over the saved checkpoint_<epoch>.pt, earliest on ties, scored "
             "with infer_sam3_is.py as replicate/sam3_pick_and_infer.py; the paper SAM3.pt is scored as reference")
FLAGS = {"score_threshold": "--score-threshold", "mask_threshold": "--mask-threshold", "max_det": "--max-det",
         "text_prompt": "--text-prompt", "seed": "--seed"}
EXPORT = tuple(FLAGS) + sc.CHECKED_TOO + ("base_weights_sha256",)


def check_paper_values(lines: list[str], want: dict) -> None:
    got = {k: sc.value(lines, k) for k in want}
    moved = {k: v for k, v in got.items() if v != str(want[k])}
    if moved:
        raise ValueError(f"paper config differs from the paper recipe: {moved}")


def edit_transforms(lines: list[str], recipe: str) -> list[str]:
    items, lo, hi = sc.compose_items(lines, LIST_KEY)
    names = [sc.short(t) for t, _ in items]
    if names != LISTS["paper"]:
        raise ValueError(f"paper training transforms changed: {names}")
    if recipe == "paper":
        return lines
    val, _, _ = sc.compose_items(lines, VAL_KEY)
    if [sc.short(t) for t, _ in val] != LISTS["val"]:
        raise ValueError(f"paper validation transforms changed: {[sc.short(t) for t, _ in val]}")
    resize = next(item for t, item in val if sc.short(t) == "RandomResizeAPI")
    new = [(t, sc.reindent(resize, item) if sc.short(t) == "RandomResizeAPI" else item) for t, item in items]
    if recipe == "commonaug":
        i = [sc.short(t) for t, _ in new].index("ToTensorAPI")
        new.insert(i, sc.aug_item("cr_sam_transforms.Sam3CommonAug", cr_aug.params("commonaug"), new[i - 1][1]))
    if [sc.short(t) for t, _ in new] != LISTS[recipe]:
        raise ValueError(f"{recipe} list came out as {[sc.short(t) for t, _ in new]}")
    return lines[:lo] + [line for _, item in new for line in item] + lines[hi:]


def make_config(paper: str, recipe: str, seed: int, log_dir, smoke: bool = False) -> str:
    lines = sc.with_header(paper, HEADER).splitlines(keepends=True)
    check_paper_values(lines, PAPER)
    sc.set_value(lines, "trainer.seed_value", seed)
    sc.set_value(lines, "paths.experiment_log_dir", log_dir)
    sc.set_value(lines, "trainer.checkpoint.save_freq", 1 if smoke else SAVE_FREQ)
    if smoke:
        sc.set_value(lines, "odinw_train.num_images", SMOKE_IMAGES)
        sc.set_value(lines, "scratch.max_data_epochs", 1)
    return "".join(edit_transforms(lines, recipe))


def config_name(ctx) -> str:
    return f"cr_{ctx.run_id}{'_smoke' if ctx.mode == 'smoke' else ''}.yaml"


def prepare(ctx):
    from sam3.train.utils.train_utils import register_omegaconf_resolvers
    raw = PAPER_CFG.read_text()
    paper = sc.with_header(raw, HEADER)
    if paper != raw:
        cc.info("the paper's saved config.yaml has no Hydra header; '# @package _global_' and 'defaults: [_self_]' "
                "are prepended (as in the earlier runs) and the diff below is taken after that")
    smoke = ctx.mode == "smoke"
    text = make_config(raw, ctx.recipe, ctx.seed, ctx.train_dir, smoke)
    scalars = KEYS + (SMOKE_KEYS if smoke else ())
    list_key = LIST_KEY if ctx.recipe != "paper" else None
    keys = scalars + ((list_key,) if list_key else ())
    allowed, span = sc.allowed_lines(paper.splitlines(), scalars, list_key)
    name = config_name(ctx)
    lines, outside = sc.diff(paper, text, allowed, span)
    cc.info(f"{name} vs {PAPER_CFG}, line by line (- paper line, + generated line):")
    for line in lines:
        print(line, flush=True)
    for o in outside:
        cc.bad(o)
    path = CFG_DIR / name
    sc.write_if_changed(path, text)
    cc.ok(f"wrote {path}")
    sc.resolvers(register_omegaconf_resolvers)
    cfg = sc.compose("sam3.train", f"configs/{name}")
    ts = sc.check_config(cfg, PAPER_CFG, keys, LIST_KEY)
    rs = [t for t in sc.compose_list(ts) if type(t).__name__ == "RandomResizeAPI"][0]
    if ctx.recipe == "paper":
        cc.info(f"paper RandomResizeAPI squares: {rs.sizes}, padded to {RESOLUTION} at a random offset")
    else:
        (cc.ok if rs.sizes == [RESOLUTION] and rs.square else cc.bad)(
            f"RandomResizeAPI is one fixed {RESOLUTION} x {RESOLUTION} square (deterministic; PadToSizeAPI adds 0 px)")
    meta = {"train_dir": str(TRAIN_DIR), "paper_config": str(PAPER_CFG),
            "paper_config_sha256": cc.sha256_file(PAPER_CFG), "config": str(path),
            "config_sha256": cc.sha256_file(path), "config_diff": lines,
            "changes": {k: WHY[k] for k in keys}, "train_transforms": LISTS[ctx.recipe]}
    return path, name, cfg, meta


def dataset(cfg):
    from hydra.utils import instantiate
    return instantiate(cfg.trainer.data.train.dataset)


def same(a, b) -> bool:
    import numpy as np
    import torch
    ia, ib = a.images[0], b.images[0]
    img = (torch.equal(ia.data, ib.data) if isinstance(ia.data, torch.Tensor)
           else np.array_equal(np.asarray(ia.data), np.asarray(ib.data)))
    return img and len(ia.objects) == len(ib.objects) and all(
        torch.equal(x.segment, y.segment) and torch.equal(x.bbox.reshape(-1, 4), y.bbox.reshape(-1, 4))
        for x, y in zip(ia.objects, ib.objects))


def check_on_image(ctx, cfg) -> None:
    import numpy as np
    import torch
    from hydra.utils import instantiate
    from PIL import Image
    ds = dataset(cfg)
    raw = ds._load_datapoint(0)
    path = ds.coco.loadImagesFromDatapoint(int(ds.ids[0]))[0]["file_name"]
    if ctx.recipe == "noaug":
        a = sc.apply(ds._transforms, copy.deepcopy(raw))
        b = sc.apply(instantiate(cfg.odinw_train.val_transforms), copy.deepcopy(raw))
        (cc.ok if same(a, b) else cc.bad)(
            f"noaug training transform == val_transforms on {path}: image tensor {tuple(a.images[0].data.shape)}, "
            f"{len(a.images[0].objects)} vs {len(b.images[0].objects)} masks and boxes")
    if ctx.recipe == "commonaug":
        from sam3.train.transforms.basic_for_api import hflip
        ts = sc.compose_list(ds._transforms)
        k = [type(t).__name__ for t in ts].index("Sam3CommonAug")
        aug, base = ts[k], sc.apply(ts[:k], copy.deepcopy(raw))
        zero = np.zeros(3)
        mine = aug.apply(copy.deepcopy(base), {"hflip": True, "vflip": False, "gains": zero})
        (cc.ok if same(mine, hflip(copy.deepcopy(base), 0)) else cc.bad)(
            "Sam3CommonAug horizontal flip == sam3 basic_for_api.hflip (image, masks, boxes)")
        both = aug.apply(copy.deepcopy(base), {"hflip": True, "vflip": True, "gains": zero})
        rot = copy.deepcopy(base)
        w, h = rot.images[0].data.size
        rot.images[0].data = rot.images[0].data.transpose(Image.Transpose.ROTATE_180)
        for o in rot.images[0].objects:
            o.segment = torch.rot90(o.segment, 2)
            b = o.bbox.reshape(-1, 4)
            o.bbox = torch.stack([w - b[:, 2], h - b[:, 3], w - b[:, 0], h - b[:, 1]], 1).reshape(o.bbox.shape)
        (cc.ok if same(both, rot) else cc.bad)("Sam3CommonAug both flips == 180 degree rotation (image, masks, boxes)")


def dump(ctx, cfg) -> None:
    import random

    import numpy as np
    import torch
    random.seed(ctx.seed)
    np.random.seed(ctx.seed)
    torch.manual_seed(ctx.seed)
    ds = dataset(cfg)
    norm = [t for t in sc.compose_list(ds._transforms) if type(t).__name__ == "NormalizeAPI"][0]
    samples = []
    for i in range(4):
        img = ds[0].images[0]
        hh, ww = img.data.shape[-2:]
        boxes = []
        for o in img.objects:
            cx, cy, bw, bh = (o.bbox.reshape(-1, 4)[0] * torch.tensor([ww, hh, ww, hh])).tolist()
            boxes.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
        samples.append({"image": sc.unnormalize(img.data, norm.mean, norm.std), "boxes": boxes,
                        "masks": [o.segment.bool().numpy() for o in img.objects],
                        "note": f"{ctx.run_id} draw {i}: {len(img.objects)} objects"})
    cc.dump_samples(ctx, samples)


def train(ctx, name: str) -> None:
    ids = sc.gpus(ctx)
    log = ctx.dir / "logs" / "train.log"
    cc.step(f"train {ctx.run_id} on GPUs {','.join(ids)}; progress: grep -a 'Train Epoch' "
            f"{ctx.train_dir}/logs/*/log.txt | tail -1")
    rc = cc.run_cmd([sys.executable, "train.py", "-c", f"configs/{name}", "--num-gpus", str(len(ids))],
                    log=log, env=sc.train_env(), cwd=TRAIN_DIR)
    if rc:
        cc.stop(f"training failed with exit {rc}; see {log}")


def infer_cmd(ctx, model_id: str, ckpt: Path, ds: str, out: Path) -> list:
    return [sys.executable, SCRIPTS / "infer_sam3_is.py", "--model-id", model_id, "--base-weights", BASE,
            "--finetuned-checkpoint", ckpt, "--bpe-path", BPE, "--image-dir", ctx.image_dir(ds),
            "--coco-json", ctx.dataset_json(ds), "--out-json", out, "--device", "cuda:0",
            *sc.paper_args(PAPER_SYSTEM, ds, FLAGS)]


def epoch_of(p: Path) -> int:
    m = re.search(r"checkpoint_(\d+)\.pt$", p.name)
    return int(m.group(1)) if m else -1


def segm_ap(gt_file: Path, pred_file: Path) -> float:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = json.load(open(gt_file))
    gt["annotations"] = [a for a in gt["annotations"] if a.get("area", 0) > 0 and a.get("segmentation")]
    preds = json.load(open(pred_file))
    if not preds:
        return 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        g = COCO()
        g.dataset = gt
        g.createIndex()
        e = COCOeval(g, g.loadRes(preds), "segm")
        e.evaluate()
        e.accumulate()
        e.summarize()
    return float(e.stats[0])


def scored(out: Path, ckpt: Path) -> bool:
    meta = out.with_name(f"{out.stem}_meta.json")
    return (out.is_file() and meta.is_file()
            and Path(json.load(open(meta)).get("finetuned_checkpoint", "")).resolve() == ckpt.resolve())


def select(ctx) -> tuple[Path, dict]:
    ckpts = sorted((p for p in (ctx.train_dir / "checkpoints").glob("checkpoint_*.pt") if epoch_of(p) >= 0),
                   key=epoch_of)
    if not ckpts:
        cc.stop(f"no checkpoint_<epoch>.pt under {ctx.train_dir / 'checkpoints'}")
    sel = ctx.train_dir / "selection"
    sel.mkdir(parents=True, exist_ok=True)
    gt = ctx.dataset_json("IS-Valid")
    jobs = [("paper SAM3.pt", "SAM3", PAPER_CKPT, sel / "paper_SAM3.json")] + [
        (c.name, ctx.run_id, c, sel / f"epoch{epoch_of(c):03d}.json") for c in ckpts]
    lane = [(infer_cmd(ctx, mid, c, "IS-Valid", out) + ["--overwrite"], f"IS-Valid with {n}")
            for n, mid, c, out in jobs if not scored(out, c)]
    cc.step(f"score {len(lane)} of {len(jobs)} checkpoints (the paper SAM3.pt included) on IS-Valid, one at a time; "
            f"the rest were scored by an earlier job")
    failed = sc.run_lanes([lane], sc.gpus(ctx)[:1], ctx.dir / "logs")
    if failed:
        cc.stop("selection inference failed: " + "; ".join(failed))
    scores = {n: segm_ap(gt, out) for n, _, _, out in jobs}
    for n, s in scores.items():
        cc.info(f"{n}: IS-Valid segm AP {s:.4f}")
    best = max(ckpts, key=lambda c: (scores[c.name], -epoch_of(c)))
    cc.step(f"selected {best.name} (IS-Valid segm AP {scores[best.name]:.4f}; paper SAM3.pt "
            f"{scores['paper SAM3.pt']:.4f})")
    return best, scores


def finish(ctx, cfg_path: Path) -> None:
    last = ctx.train_dir / "checkpoints" / "checkpoint.pt"
    info = sc.checkpoint_info(last)
    epochs = 1 if ctx.mode == "smoke" else EPOCHS
    if info["epoch"] != epochs:
        cc.stop(f"{last} is from epoch {info['epoch']}, not {epochs}")
    if ctx.mode == "full" and (info["steps"] or {}).get("train") != TRAIN_STEPS:
        cc.stop(f"{last} took {info['steps']} steps, the paper {TRAIN_STEPS}: no DONE; TRAINED stays for you to decide")
    best, scores = select(ctx)
    cc.finish_training(ctx, best, SELECTION, extra_files=[cfg_path], last_checkpoint=info,
                       selected_epoch=epoch_of(best), valid_segm_ap=scores)


def predict(ctx) -> None:
    done = cc.done_info(ctx)
    ckpt, sha = Path(done["weights"]), done["weights_sha256"]
    ids = sc.gpus(ctx)
    (system,) = ctx.run["systems"]
    (ctx.pred_root / system).mkdir(parents=True, exist_ok=True)
    lane = [(infer_cmd(ctx, system, ckpt, ds, ctx.pred_json(system, ds)) + ["--overwrite"], f"{system}/{ds}")
            for ds in ctx.datasets if sc.pending(ctx, system, ds, SHA_KEY, sha)]
    cc.step(f"predict {len(lane)} files with {ckpt.name} {sha[:12]} on GPU {ids[0]}, one at a time")
    for f in sc.run_lanes([lane], ids[:1], ctx.dir / "logs"):
        cc.bad(f)
    n = cc.check_prediction_files(ctx, system, SHA_KEY, sha, sc.export_keys(ctx, EXPORT), PAPER_SYSTEM)
    cc.finish_inference(ctx, {system: n})


def check_files(ctx) -> None:
    for m in MODULES + ("decord", "pycocotools"):
        try:
            importlib.import_module(m)
        except Exception as e:
            cc.bad(f"cannot import {m}: {type(e).__name__}: {e}")
    import sam3
    (cc.ok if sc.same_dir(sam3.__file__, TRAIN_DIR.parent) else cc.bad)(
        f"sam3 imports from {Path(sam3.__file__).parent} (configs resolve in {CFG_DIR})")
    (cc.ok if os.access(CFG_DIR, os.W_OK) else cc.bad)(f"{CFG_DIR} writable")
    guard = "nan_to_num" in (TRAIN_DIR / "matcher.py").read_text()
    (cc.ok if guard else cc.bad)("matcher.py has the NaN guard the paper's SAM3.pt was trained with")
    lines = sc.with_header(PAPER_CFG.read_text(), HEADER).splitlines()
    try:
        check_paper_values(lines, PAPER)
        cc.ok(f"paper config values: {PAPER}")
    except ValueError as e:
        cc.bad(str(e))
    for key, want, sha in (("paths.pretrained_checkpoint", BASE, BASE_SHA256), ("paths.bpe_path", BPE, None)):
        got = Path(sc.value(lines, key))
        (cc.ok if got == want and got.is_file() else cc.bad)(f"{key} {got} (inference uses {want})")
        if sha and got.is_file():
            h = cc.sha256_file(got)
            (cc.ok if h == sha else cc.bad)(f"base weights sha256 {h[:12]} (expected {sha[:12]})")
    root = Path(sc.value(lines, "paths.odinw_data_root"))
    for split, want in (("train", TRAIN_IMAGES), ("val", VALID_IMAGES)):
        folder = root / sc.value(lines, f"odinw_train.supercategory_tuple.{split}.img_folder")
        coco = json.load(open(root / sc.value(lines, f"odinw_train.supercategory_tuple.{split}.json")))
        missing = [i["file_name"] for i in coco["images"] if not (folder / i["file_name"]).is_file()]
        (cc.ok if len(coco["images"]) == want and not missing else cc.bad)(
            f"{split}: {len(coco['images'])} images in the JSON (expected {want}), {len(missing)} files missing")
    for ds, want in (("IS-Train", TRAIN_IMAGES), ("IS-Valid", VALID_IMAGES)):
        got = len(json.load(open(ctx.dataset_json(ds)))["images"])
        (cc.ok if got == want else cc.bad)(f"{ds} ground truth has {got} images (expected {want})")
    missing = [ds for ds in DATASETS if not (ctx.dataset_json(ds).exists() and ctx.image_dir(ds).is_dir())]
    (cc.bad if missing else cc.ok)(f"{len(DATASETS) - len(missing)}/{len(DATASETS)} datasets present"
                                   + (f"; missing {missing}" if missing else ""))
    sha = cc.sha256_file(PAPER_CKPT) if PAPER_CKPT.is_file() else None
    (cc.ok if sha == PAPER_CKPT_SHA256 else cc.bad)(f"paper {PAPER_CKPT.name} sha256 {str(sha)[:12]} "
                                                    f"(the selection reference)")
    (cc.ok if (SCRIPTS / "infer_sam3_is.py").is_file() else cc.bad)(f"{SCRIPTS / 'infer_sam3_is.py'}")
    sc.check_paper_settings(PAPER_SYSTEM, FLAGS, DATASETS)
    ref = cc.paper_meta(PAPER_SYSTEM, "IS-Test").get("base_weights_sha256")
    (cc.ok if ref == BASE_SHA256 else cc.bad)(f"paper SAM3 predictions used base weights {str(ref)[:12]}")


def check(ctx) -> None:
    cc.step(f"--check {ctx.run_id}: {ctx.recipe}, seed {ctx.seed} -> {', '.join(ctx.run['systems'])}")
    cc.info(f"augmentation: {ctx.aug}")
    check_files(ctx)
    sc.check_state(ctx)
    _, _, cfg, _ = prepare(ctx)
    sc.check_train_import(TRAIN_DIR)
    if ctx.recipe != "paper":
        check_on_image(ctx, cfg)


def main() -> int:
    args = cc.parse_args("SAM 3 fine-tune (README.md)")
    ctx = cc.Ctx(args.run_id, args.mode, COMPONENT)
    if ctx.mode == "check":
        with sc.tee() as out:
            try:
                check(ctx)
            except Exception as e:
                traceback.print_exc()
                cc.bad(f"check aborted: {type(e).__name__}: {e}")
            code = cc.exit_code()
        cc.write_check_report(ctx.run_id, out.getvalue().splitlines())
        return code
    state = cc.start(ctx, modules=MODULES)
    if state == "train":
        path, name, cfg, meta = prepare(ctx)
        if cc.problems:
            cc.stop("the generated config fails its checks; nothing trained")
        cc.update_meta(ctx, framework=meta)
        if ctx.mode == "smoke":
            if ctx.recipe != "paper":
                check_on_image(ctx, cfg)
            dump(ctx, cfg)
        kept = sc.keep_config(ctx, path)
        train(ctx, name)
        sc.mark_trained(ctx, kept)
    if state in ("train", "select"):
        finish(ctx, sc.trained_config(ctx))
    predict(ctx)
    return cc.exit_code()


if __name__ == "__main__":
    raise SystemExit(main())
