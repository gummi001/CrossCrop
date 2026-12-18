from __future__ import annotations

import contextlib
import importlib
import inspect
import json
import math
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

import cr_aug
from cr_common import (PRED, ROOT, SCRIPTS, Ctx, bad, check_prediction_files, done_info, dump_samples, env_python,
                       exit_code, finish_inference, finish_training, free_gpu, info, mark_trained, ok, paper_meta,
                       parse_args, run_cmd,
                       sha256_file, start, step, stop, update_meta, versions, write_check_report)
from cr_registry import CHECKS_DIR, COMPONENTS, JOINT_DECODER, EARLIER_DECODERS, decoder_checkpoint, site_path

GDINO_SCRIPT = site_path("GDINO_SCRIPT")
DATA_ROOT = site_path("GDINO_DATA_ROOT")
PAPER_OUT = site_path("GDINO_PAPER_OUT")
SAM2_REPO = site_path("SAM2_REPO")
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
SAM2_CKPT = ROOT / "model_weights" / "SAM2.1" / "SAM2.1.pt"
PAPER_WEIGHTS = ROOT / "model_weights" / COMPONENTS["GDINO"]["paper_weights"]
PAPER_SYSTEM = COMPONENTS["GDINO"]["paper_system"]
INFER = SCRIPTS / "infer_sam21.py"
INFER_ENV = "sam21"
INFER_ENV_VARS = {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}
BASE_MODEL = "IDEA-Research/grounding-dino-base"

PINNED = {GDINO_SCRIPT: "1cec6ddec6ca84429b8c098de6e5cac2a96ccfd10be39ccedbd36cb534d3532b",
          INFER: "0e738f70f2e9dc2dbd765e41479624e8188235bb7841dfa125e47dc589fe8ed8",
          SCRIPTS / "common_is.py": "191c8062912073f03ec6809ee4512b9acbd6ad351f93db562545cc5639eb49cd"}
SAM2_SHA = "37e96688866353b0ae0204dc947683079f50d29e9ace98f70feed165170489b0"

EXPORT_FLAGS = {"sam2_config": "--sam2-config", "box_chunk": "--box-chunk", "max_det": "--max-det", "seed": "--seed",
                "processor_id": "--processor-id", "text_prompt": "--text-prompt", "box_threshold": "--box-threshold",
                "text_threshold": "--text-threshold", "nms_iou": "--nms-iou",
                "max_box_area_frac": "--max-box-area-frac", "min_box_area": "--min-box-area",
                "score_threshold": "--score-threshold"}
EXPORT_KEYS = ("box_source", "category_id", *EXPORT_FLAGS)
TRAIN_JSON = "train_annotations.coco_patched_bbox.json"
SMOKE_ARGS = ["--epochs", "1", "--eval-max-images", "2"]
CHANGEABLE = {"data_root", "output_dir", "seed"}
AUG_WORDS = re.compile(r"random|flip|transpose|jitter|augment|crop|rotat|affine|hsv", re.I)
FLIPS = ((False, False), (True, False), (False, True), (True, True))


class ProcessRng:
    def __init__(self):
        self.key = self.rng = None

    def get(self) -> np.random.Generator:
        import torch
        key = (os.getpid(), torch.initial_seed())
        if key != self.key:
            self.key, self.rng = key, np.random.default_rng(key[1])
        return self.rng


class CommonAugDataset:
    def __init__(self, base, p: dict):
        self.base, self.p, self._rng = base, p, ProcessRng()

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        return augment_example(self.base[idx], cr_aug.draw(self._rng.get(), self.p))

    def __repr__(self) -> str:
        return f"CommonAugDataset(cr_aug {self.p}, one draw per sample, on {type(self.base).__name__})"


def flip_xywh(boxes: list, w: float, h: float, hflip: bool, vflip: bool) -> list:
    return [[w - x - bw if hflip else x, h - y - bh if vflip else y, bw, bh] for x, y, bw, bh in boxes]


def augment_example(ex: dict, d: dict) -> dict:
    img = cr_aug.flip_array(cr_aug.hsv_rgb(np.asarray(ex["image"]), d["gains"]), d["hflip"], d["vflip"])
    boxes = flip_xywh(ex["boxes_xywh"], ex["width"], ex["height"], d["hflip"], d["vflip"])
    return {**ex, "image": Image.fromarray(img), "boxes_xywh": boxes}


def patch_dataset(mod) -> list:
    made, base = [], mod.GroundingDinoCocoDataset

    def build(*args, **kwargs):
        ds = base(*args, **kwargs)
        if Path(ds.coco_json).name == TRAIN_JSON:
            ds = CommonAugDataset(ds, cr_aug.params("commonaug"))
            made.append(ds)
        return ds

    mod.GroundingDinoCocoDataset = build
    return made


def load_script():
    sys.dont_write_bytecode = True
    sys.path.append(str(GDINO_SCRIPT.parent))
    mod = importlib.import_module(GDINO_SCRIPT.stem)
    if Path(mod.__file__).resolve() != GDINO_SCRIPT.resolve():
        stop(f"{GDINO_SCRIPT.stem} imports from {mod.__file__}, not {GDINO_SCRIPT}")
    return mod


def script_args(mod, argv: list):
    saved, sys.argv = sys.argv, [str(GDINO_SCRIPT), *argv]
    try:
        return mod.parse_args()
    finally:
        sys.argv = saved


def planned_argv(ctx) -> list:
    argv = ["--data-root", str(DATA_ROOT), "--output-dir", str(ctx.train_dir), "--seed", str(ctx.seed)]
    return argv + (SMOKE_ARGS if ctx.mode == "smoke" else [])


def recipe_changes(mod, ctx) -> dict:
    run = vars(script_args(mod, planned_argv(ctx)))
    default = vars(script_args(mod, ["--data-root", "", "--output-dir", ""]))
    return {k: (default[k], v) for k, v in run.items() if v != default[k]}


def recipe_problems(changes: dict, mode: str) -> list:
    allowed = CHANGEABLE | ({"epochs", "eval_max_images"} if mode == "smoke" else set())
    return [f"{k}: paper {a!r}, this run {b!r}" for k, (a, b) in changes.items() if k not in allowed]


def text_prompt(label: str) -> str:
    label = label.strip()
    return (label if label.endswith(".") else label + ".").lower()


def pin_problems(pinned: dict) -> list:
    got = {p: sha256_file(p) if p.is_file() else "missing" for p in pinned}
    return [f"{p}: sha256 {got[p][:12]}, pinned copy {want[:12]}" for p, want in pinned.items() if got[p] != want]


def require_recipe(mod, ctx) -> dict:
    changes = recipe_changes(mod, ctx)
    wrong = recipe_problems(changes, ctx.mode)
    summary = PAPER_OUT / "benchmark_summary.json"
    paper_root = json.load(open(summary)).get("data_root") if summary.is_file() else str(DATA_ROOT.resolve())
    if paper_root != str(DATA_ROOT.resolve()):
        wrong.append(f"data root {DATA_ROOT.resolve()}, the paper run used {paper_root}")
    if wrong:
        stop("this run would leave the paper recipe: " + "; ".join(wrong))
    return changes


def train(ctx, mod) -> None:
    made = patch_dataset(mod) if ctx.recipe == "commonaug" else None
    mod.train(script_args(mod, planned_argv(ctx)))
    free_gpu(ctx.run_id)
    if made is not None and len(made) != 1:
        stop(f"commonaug wrapped {len(made)} training datasets, expected exactly one")
    mark_trained(ctx, output_dir=str(ctx.train_dir), selected="gdino_corn_best")


def finish(ctx) -> None:
    out = Path(json.load(open(ctx.trained_path))["output_dir"])
    summary = json.load(open(out / "benchmark_summary.json"))
    weights = weight_file(out / "gdino_corn_best") or stop(f"no weight file in {out / 'gdino_corn_best'}")
    finish_training(ctx, out / "gdino_corn_best",
                    "gdino_corn_best: the epoch with the highest val bbox AP@[.50:.95] (paper script)",
                    gdino_sha256=sha256_file(weights), best_epoch=summary["best_epoch"],
                    best_val_bbox_ap=summary["best_val_ap"], test_bbox_metrics=summary["final_test_metrics"])


def detector_sha(done: dict) -> str:
    name = Path(done["weights"]).name
    for f in ("model.safetensors", "pytorch_model.bin"):
        if f"{name}/{f}" in done["files_sha256"]:
            return done["files_sha256"][f"{name}/{f}"]
    stop(f"no model.safetensors or pytorch_model.bin among the weights in {done['weights']}")


def export_args(meta: dict, flags: dict) -> list:
    missing = [k for k in flags if k not in meta]
    if missing:
        stop(f"paper meta {meta.get('out_json', '')} lacks {missing}")
    return [a for k, flag in flags.items() for a in (flag, str(meta[k]))]


def paper_export(ds: str) -> dict:
    meta = paper_meta(PAPER_SYSTEM, ds)
    if not meta:
        stop(f"{PRED / PAPER_SYSTEM / f'{ds}_meta.json'} missing: no paper export settings for {ds}")
    if meta.get("box_source") != "gdino" or meta.get("sam2_checkpoint_sha256") != SAM2_SHA:
        stop(f"{PAPER_SYSTEM}/{ds}_meta.json: box source {meta.get('box_source')}, SAM 2.1 "
             f"{str(meta.get('sam2_checkpoint_sha256'))[:12]}; expected gdino and the paper checkpoint")
    export_args(meta, EXPORT_FLAGS)
    return meta


def infer_cmd(ctx, system: str, ds: str, gdino_dir: Path, sam2_ckpt: Path, meta: dict) -> list:
    return [*env_python(INFER_ENV), str(INFER), "--model-id", system, "--box-source", "gdino", "--sam2-repo", str(SAM2_REPO),
            "--sam2-checkpoint", str(sam2_ckpt), "--gdino-dir", str(gdino_dir), "--image-dir", str(ctx.image_dir(ds)),
            "--coco-json", str(ctx.dataset_json(ds)), "--out-json", str(ctx.pred_json(system, ds)),
            "--device", "cuda:0", *export_args(meta, EXPORT_FLAGS)]


def existing_prediction(pred: Path, want: dict) -> bool:
    meta = pred.with_name(f"{pred.stem}_meta.json")
    if not pred.exists() and not meta.exists():
        return False
    if pred.exists() and meta.exists() and all(json.load(open(meta)).get(k) == v for k, v in want.items()):
        return True
    stop(f"{pred} exists but its {meta.name} does not carry this run's {want}; move it aside")


def decoders(ctx) -> dict:
    out = {ctx.run["systems"][0]: (SAM2_CKPT, SAM2_SHA)}
    for system in ctx.run["systems"][1:]:
        run = JOINT_DECODER[ctx.run_id]
        ckpt, record = decoder_checkpoint(run)
        key = "sha256" if run in EARLIER_DECODERS else "weights_sha256"
        out[system] = ckpt, json.load(open(record)).get(key) if record.is_file() else None
    return out


def predict_system(ctx, system: str, gdino_dir: Path, gdino_sha: str, sam2_ckpt: Path, sam2_sha: str) -> int:
    metas = {ds: paper_export(ds) for ds in ctx.datasets}
    want = {"gdino_sha256": gdino_sha, "sam2_checkpoint_sha256": sam2_sha}
    step(f"{system}: detector {gdino_sha[:12]} + SAM 2.1 {sam2_sha[:12]} on {len(ctx.datasets)} dataset(s)")
    for ds in ctx.datasets:
        if not existing_prediction(ctx.pred_json(system, ds), want) \
                and run_cmd(infer_cmd(ctx, system, ds, gdino_dir, sam2_ckpt, metas[ds]), env=INFER_ENV_VARS,
                            cwd=SCRIPTS) != 0:
            stop(f"{system} on {ds} failed")
    for ds in ctx.datasets:
        meta = ctx.pred_json(system, ds).with_name(f"{ds}_meta.json")
        got = json.load(open(meta)).get("sam2_checkpoint_sha256") if meta.exists() else None
        if got != sam2_sha:
            bad(f"{system}/{ds}: sam2_checkpoint_sha256 {str(got)[:12]} != decoder {sam2_sha[:12]}")
    return check_prediction_files(ctx, system, "gdino_sha256", gdino_sha, EXPORT_KEYS, paper_system=PAPER_SYSTEM)


def predict(ctx) -> None:
    done = done_info(ctx)
    gdino_dir, gdino_sha = Path(done["weights"]), done["gdino_sha256"]
    if gdino_sha != detector_sha(done):
        stop(f"DONE gdino_sha256 {gdino_sha[:12]} is not the copied weights' {detector_sha(done)[:12]}")
    counts = {}
    for system, (ckpt, want) in decoders(ctx).items():
        got = sha256_file(ckpt) if ckpt.is_file() else None
        if got is None and want is None and ctx.mode == "smoke":
            info(f"{system}: decoder {ckpt} not trained yet; the smoke skips this system")
        elif got is None or got != want:
            bad(f"{system}: SAM 2.1 decoder {ckpt} sha256 {str(got)[:12]}, its record {str(want)[:12]}; not predicted")
        else:
            counts[system] = predict_system(ctx, system, gdino_dir, gdino_sha, ckpt, got)
    finish_inference(ctx, counts)


def describe(d: dict) -> str:
    return f"hflip {int(d['hflip'])} vflip {int(d['vflip'])} S x{1 + d['gains'][1]:.2f} V x{1 + d['gains'][2]:.2f}"


def sample(ex: dict, note: str) -> dict:
    return {"image": np.asarray(ex["image"]), "boxes": [[x, y, x + w, y + h] for x, y, w, h in ex["boxes_xywh"]],
            "note": note}


def dump_train_samples(ctx, mod) -> None:
    args = script_args(mod, planned_argv(ctx))
    ds = mod.GroundingDinoCocoDataset(DATA_ROOT / args.train_split, ctx.train_dir / "prepared_coco" / TRAIN_JSON,
                                      args.category_name, verbose=False)
    rng = np.random.default_rng(ctx.seed)
    out = []
    for i in range(4):
        if isinstance(ds, CommonAugDataset):
            d = cr_aug.draw(rng, ds.p)
            out.append(sample(augment_example(ds.base[i], d), describe(d)))
        else:
            out.append(sample(ds[i], "paper recipe: no image augmentation"))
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


def check_files() -> None:
    import multiprocessing
    wrong = pin_problems(PINNED)
    for w in wrong:
        bad(w)
    if not wrong:
        ok(f"paper script, infer_sam21.py and common_is.py are the pinned copies ({GDINO_SCRIPT})")
    cfg = SAM2_REPO / "sam2" / SAM2_CONFIG
    (ok if cfg.is_file() else bad)(f"SAM 2.1 config {cfg}")
    info(f"DataLoader workers start by {multiprocessing.get_start_method()}")


def check_data(mod, ctx):
    args = script_args(mod, ["--data-root", str(DATA_ROOT), "--output-dir", ""])
    for split, want in ((args.train_split, 147), (args.val_split, 18)):
        n = len(json.load(open(DATA_ROOT / split / "_annotations.coco.json"))["images"])
        (ok if n == want else bad)(f"{DATA_ROOT / split}: {n} images (paper {want})")
    out = {}
    for split in (args.train_split, args.val_split):
        out[split] = mod.prepare_detection_coco(DATA_ROOT.resolve(), split, CHECKS_DIR / ctx.run_id,
                                                args.category_name, prefer_segmentation=not args.use_existing_bbox)
    (tj, troot, tstats), (vj, vroot, _) = out[args.train_split], out[args.val_split]
    (ok if tj.name == TRAIN_JSON else bad)(f"the training split is prepared as {tj.name} (commonaug keys on it)")
    return SimpleNamespace(train_json=tj, train_root=troot, valid_json=vj, valid_root=vroot,
                           n_train=tstats["images_used"])


def check_recipe(mod, ctx) -> None:
    info("script arguments: " + " ".join(planned_argv(ctx)))
    changes = recipe_changes(mod, ctx)
    wrong = recipe_problems(changes, ctx.mode)
    (ok if not wrong else bad)(f"only {sorted(changes)} differ from the paper defaults" if not wrong
                               else "differs from the paper defaults: " + "; ".join(wrong))


def check_base_model():
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor
    try:
        snap = Path(snapshot_download(BASE_MODEL, local_files_only=True))
    except Exception as e:
        bad(f"{BASE_MODEL} is not in this env's HF cache ({type(e).__name__}); compute nodes may be offline, so cache "
            f"it once on the login node in this env: python -c \"from transformers import AutoProcessor, "
            f"AutoModelForZeroShotObjectDetection as M; AutoProcessor.from_pretrained('{BASE_MODEL}'); "
            f"M.from_pretrained('{BASE_MODEL}')\"")
        return None
    files = [snap / f for f in ("model.safetensors", "pytorch_model.bin") if (snap / f).is_file()]
    (ok if files else bad)(f"{BASE_MODEL} in the local HF cache: {files[0] if files else snap}")
    processor = AutoProcessor.from_pretrained(BASE_MODEL, local_files_only=True)
    ok(f"{BASE_MODEL} processor loads offline ({type(processor).__name__}); full runs set HF_HUB_OFFLINE=1")
    return SimpleNamespace(processor=processor, weights=files[0] if files else None)


def check_infer_env() -> None:
    rc = run_cmd([*env_python(INFER_ENV), str(INFER), "--help"], log=CHECKS_DIR / "gdino_infer_env.log", cwd=SCRIPTS)
    (ok if rc == 0 else bad)(f"prediction env {INFER_ENV} imports {INFER.name}" + ("" if rc == 0 else f" (exit {rc})"))


def expected_lr(mod, args, n_train: int) -> list:
    import torch
    steps = math.ceil(math.ceil(n_train / args.batch_size) / max(1, args.grad_accum))
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=args.lr)
    sched = mod.build_scheduler(opt, total_steps=max(1, steps * args.epochs), warmup_ratio=args.warmup_ratio)
    out = []
    for epoch in range(1, args.epochs + 1):
        for _ in range(steps):
            opt.step()
            sched.step()
        out.append((epoch, epoch * steps, sched.get_last_lr()[0]))
    return out


def history_problems(history: list, expected: list) -> list:
    if [h.get("epoch") for h in history] != [e for e, _, _ in expected]:
        return [f"{len(history)} epochs recorded, the defaults give {len(expected)}"]
    return [f"epoch {e}: step {h.get('global_step')} lr {h.get('lr')!r}, defaults give step {s} lr {lr!r}"
            for h, (e, s, lr) in zip(history, expected)
            if h.get("global_step") != s or not math.isclose(h.get("lr", math.nan), lr, rel_tol=1e-9, abs_tol=1e-15)]


def weight_file(model_dir: Path) -> Path | None:
    return next((model_dir / f for f in ("model.safetensors", "pytorch_model.bin") if (model_dir / f).is_file()), None)


def text_backbone(paper: Path, base: Path) -> tuple:
    import torch
    from safetensors import safe_open
    with safe_open(str(paper), "pt") as a, safe_open(str(base), "pt") as b:
        common = sorted(set(a.keys()) & set(b.keys()))
        same = {k: torch.equal(a.get_tensor(k), b.get_tensor(k)) for k in common}
    text = [k for k in common if "text_backbone" in k]
    return len(text), sum(same[k] for k in text), sum(not same[k] for k in common if "text_backbone" not in k)


def check_paper_run(mod, data, base) -> None:
    args = script_args(mod, ["--data-root", str(DATA_ROOT), "--output-dir", ""])
    summary, history = PAPER_OUT / "benchmark_summary.json", PAPER_OUT / "history.json"
    if summary.is_file():
        s = json.load(open(summary))
        for key, want in (("data_root", str(DATA_ROOT.resolve())), ("model_id", args.model_id),
                          ("text_prompt", text_prompt(args.prompt_label)), ("category_name", args.category_name)):
            (ok if s.get(key) == want else bad)(f"paper run {key} {s.get(key)!r}, this run {want!r}")
        info(f"paper run: best epoch {s.get('best_epoch')}, val bbox AP {s.get('best_val_ap')}")
    else:
        info(f"{summary} not found: the paper run's data root and prompt are unverified")
    if history.is_file():
        wrong = history_problems(json.load(open(history)), expected_lr(mod, args, data.n_train))
        (ok if not wrong else bad)(
            f"paper history.json = the defaults: {args.epochs} epochs, batch {args.batch_size} x {args.grad_accum} "
            f"accumulation, lr {args.lr}, warmup {args.warmup_ratio}, cosine" if not wrong
            else "paper history.json differs from the defaults: " + "; ".join(wrong[:5]))
    else:
        info(f"{history} not found: the paper run's epochs and lr schedule are unverified")
    paper, best = weight_file(PAPER_WEIGHTS), weight_file(PAPER_OUT / "gdino_corn_best")
    sha = sha256_file(paper) if paper else "missing"
    meta = str(paper_meta(PAPER_SYSTEM, "IS-Test").get("gdino_sha256"))
    (ok if sha == meta else bad)(f"{PAPER_WEIGHTS}: sha256 {sha[:12]}, {PAPER_SYSTEM} predictions record {meta[:12]}")
    if best:
        sb = sha256_file(best)
        (ok if sb == sha else bad)(f"{best}: sha256 {sb[:12]} {'=' if sb == sha else '!='} {PAPER_WEIGHTS.name}")
    else:
        info(f"{PAPER_OUT / 'gdino_corn_best'} not found: {PAPER_WEIGHTS.name} not matched to the paper run")
    if paper and base.weights and paper.suffix == base.weights.suffix == ".safetensors":
        n, frozen, moved = text_backbone(paper, base.weights)
        if not n:
            info("no text-backbone tensors shared with the base model: the train mode is unverified")
        else:
            (ok if frozen == n and moved else bad)(f"paper detector: {frozen}/{n} text-backbone tensors equal the base "
                                                   f"model's, {moved} others trained (--train-mode {args.train_mode})")


def check_no_aug(mod, data, base) -> None:
    import torch
    args = script_args(mod, ["--data-root", str(DATA_ROOT), "--output-dir", ""])
    hits = {n: sorted({w.lower() for w in AUG_WORDS.findall(inspect.getsource(getattr(mod, n)))})
            for n in ("GroundingDinoCocoDataset", "GroundingDinoCollator", "train")}
    (ok if not any(hits.values()) else bad)(
        "the paper dataset, collator and train loop hold no random, flip, crop, jitter or colour code"
        + ("" if not any(hits.values()) else f": {hits}"))
    ip = base.processor.image_processor
    info(f"the paper's only image transform: {type(ip).__name__} "
         + ", ".join(f"{k}={getattr(ip, k, None)}" for k in ("do_resize", "size", "do_rescale", "do_normalize",
                                                              "do_pad")))
    ds = mod.GroundingDinoCocoDataset(data.train_root, data.train_json, args.category_name, verbose=False)
    collate = mod.GroundingDinoCollator(base.processor, text_prompt(args.prompt_label))
    a, b = collate([ds[0]]), collate([ds[0]])
    same = torch.equal(a["pixel_values"], b["pixel_values"]) and torch.equal(a["labels"][0]["boxes"],
                                                                            b["labels"][0]["boxes"])
    (ok if same else bad)(f"PAPER_IS_NOAUG: a training sample is identical on two reads ({ds[0]['file_name']}, "
                          f"pixel_values {tuple(a['pixel_values'].shape)})")


def pil_flip(img: Image.Image, hflip: bool, vflip: bool) -> Image.Image:
    if hflip:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return img.transpose(Image.Transpose.FLIP_TOP_BOTTOM) if vflip else img


def crop(img: np.ndarray, xywh) -> np.ndarray:
    x, y, w, h = xywh
    return img[math.floor(y):math.ceil(y + h), math.floor(x):math.ceil(x + w)]


def flip_problems(ex: dict, a: dict, hflip: bool, vflip: bool) -> list:
    src, dst = np.asarray(ex["image"]), np.asarray(a["image"])
    out = [] if np.array_equal(dst, np.asarray(pil_flip(ex["image"], hflip, vflip))) else ["image is not the PIL flip"]
    if len(a["boxes_xywh"]) != len(ex["boxes_xywh"]) or a["class_labels"] != ex["class_labels"]:
        return out + ["boxes or labels added, lost or relabelled"]
    moved = sum(not np.array_equal(crop(dst, b2), cr_aug.flip_array(crop(src, b1), hflip, vflip))
                for b1, b2 in zip(ex["boxes_xywh"], a["boxes_xywh"]))
    return out + ([f"{moved} of {len(a['boxes_xywh'])} boxes no longer cover their pixels"] if moved else [])


def mirrored_cxcywh(boxes: np.ndarray, hflip: bool, vflip: bool) -> np.ndarray:
    out = np.array(boxes, dtype=np.float64)
    if hflip:
        out[:, 0] = 1 - out[:, 0]
    if vflip:
        out[:, 1] = 1 - out[:, 1]
    return out


def check_commonaug(mod, data, base, ctx) -> None:
    args = script_args(mod, ["--data-root", str(DATA_ROOT), "--output-dir", ""])
    made = patch_dataset(mod)
    tr = mod.GroundingDinoCocoDataset(images_root=data.train_root, coco_json=data.train_json,
                                      category_name=args.category_name, verbose=False)
    va = mod.GroundingDinoCocoDataset(images_root=data.valid_root, coco_json=data.valid_json,
                                      category_name=args.category_name, verbose=False)
    (ok if made == [tr] and not isinstance(va, CommonAugDataset) else bad)(f"training pipeline {tr!r}; "
                                                                           f"validation untouched")
    ex, zero = tr.base[0], np.zeros(3)
    samples = []
    for hf, vf in FLIPS:
        a = augment_example(ex, {"hflip": hf, "vflip": vf, "gains": zero})
        wrong = flip_problems(ex, a, hf, vf)
        (ok if not wrong else bad)(f"hflip {hf}, vflip {vf}: the image is the PIL flip and all {len(a['boxes_xywh'])} "
                                   "boxes cover the same pixels" + (f": {wrong}" if wrong else ""))
        samples.append(sample(a, f"{ex['file_name'][:40]} forced hflip {int(hf)} vflip {int(vf)}"))
    collate = mod.GroundingDinoCollator(base.processor, text_prompt(args.prompt_label))
    before = collate([ex])["labels"][0]["boxes"].numpy()
    after = collate([augment_example(ex, {"hflip": True, "vflip": True, "gains": zero})])["labels"][0]["boxes"].numpy()
    err = float(np.abs(after - mirrored_cxcywh(before, True, True)).max())
    (ok if err < 1e-5 else bad)(f"the paper collator's normalized cxcywh labels mirror with the image "
                                f"(max error {err:.1e})")
    g = np.array([0.0, 0.5, -0.3])
    a = augment_example(ex, {"hflip": False, "vflip": False, "gains": g})
    (ok if np.array_equal(np.asarray(a["image"]), cr_aug.hsv_rgb(np.asarray(ex["image"]), g))
     and a["boxes_xywh"] == ex["boxes_xywh"] else bad)("HSV gains reach the image as cr_aug.hsv_rgb; boxes untouched")
    a = augment_example(ex, {"hflip": False, "vflip": False, "gains": zero})
    (ok if np.array_equal(np.asarray(a["image"]), np.asarray(ex["image"])) and a["boxes_xywh"] == ex["boxes_xywh"]
     else bad)("no flip and zero gains return the paper sample unchanged")
    dump_samples(ctx, samples, "check_flips", out_dir=CHECKS_DIR / ctx.run_id / "samples")


def check_outputs(ctx) -> None:
    info(f"run dir {ctx.dir} ({'exists' if ctx.dir.exists() else 'new'}); training writes only to {ctx.train_dir}")
    for s in ctx.run["systems"]:
        n = len(list((ctx.pred_root / s).glob("*.json")))
        (info if not n or ctx.done_path.exists() else bad)(f"predictions {ctx.pred_root / s}: {n} files")
    for system, (ckpt, want) in decoders(ctx).items():
        got = sha256_file(ckpt) if ckpt.is_file() else None
        later = system != ctx.run["systems"][0] and JOINT_DECODER[ctx.run_id] not in EARLIER_DECODERS
        if got is None and want is None and later:
            info(f"{system}: decoder {JOINT_DECODER[ctx.run_id]} not trained yet (it runs earlier in the chain)")
        else:
            (ok if got and got == want else bad)(f"{system}: SAM 2.1 decoder {ckpt}: sha256 {str(got)[:12]}, "
                                                 f"its record {str(want)[:12]}")
    for ds in ctx.datasets:
        meta = guarded(paper_export, ds)
        if meta is not None:
            ok(f"{ds}: export as {PAPER_SYSTEM}: " + " ".join(export_args(meta, EXPORT_FLAGS)))


def check(ctx) -> int:
    tee = Tee()
    with contextlib.redirect_stdout(tee):
        step(f"{ctx.run_id}: check ({ctx.recipe}, seed {ctx.seed})")
        for k, v in versions(("torch", "transformers")).items():
            info(f"{k} {v}")
        guarded(check_files)
        guarded(check_infer_env)
        mod = guarded(load_script)
        if mod is not None:
            guarded(check_recipe, mod, ctx)
            data = guarded(check_data, mod, ctx)
            base = guarded(check_base_model)
            if data is not None and base is not None:
                guarded(check_paper_run, mod, data, base)
                guarded(check_no_aug, mod, data, base)
                if ctx.recipe == "commonaug":
                    guarded(check_commonaug, mod, data, base, ctx)
        guarded(check_outputs, ctx)
        code = exit_code()
    write_check_report(ctx.run_id, "".join(tee.parts).splitlines())
    return code


def main() -> int:
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    args = parse_args("Grounding DINO detector: paper recipe or commonaug, predicted with the paper SAM 2.1 decoder")
    ctx = Ctx(args.run_id, args.mode, "GDINO")
    if ctx.recipe not in ("paper", "commonaug"):
        stop(f"{ctx.run_id}: G-DINO has no {ctx.recipe} run; the paper detector is its noaug run")
    if ctx.mode == "check":
        return check(ctx)
    wrong = pin_problems(PINNED)
    if wrong:
        stop("; ".join(wrong))
    state = start(ctx, modules=("torch", "transformers"))
    if state == "train":
        mod = load_script()
        changes = require_recipe(mod, ctx)
        update_meta(ctx, paper_script=str(GDINO_SCRIPT), paper_script_sha256=PINNED[GDINO_SCRIPT],
                    script_args=vars(script_args(mod, planned_argv(ctx))), changed_from_paper=changes)
        train(ctx, mod)
        if ctx.mode == "smoke":
            dump_train_samples(ctx, mod)
    if state in ("train", "select"):
        finish(ctx)
    predict(ctx)
    return exit_code()


if __name__ == "__main__":
    raise SystemExit(main())
