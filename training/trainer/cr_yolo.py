from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import cr_aug
from cr_common import (CHECKPOINT_SUFFIXES, DATASETS, GT_FILENAME, PRED, ROOT, SCRIPTS, Ctx, bad, check_frozen,
                       check_prediction_files, done_info, dump_samples, exit_code, finish_inference, finish_training,
                       info, mark_trained, ok, paper_meta, parse_args, problems, run_cmd, sha256_file, start, step,
                       stop, update_meta, write_check_report)
from cr_registry import FIELD_DATASETS, check_names, check_scratch, site_path

COMPONENT = PAPER_SYSTEM = "YOLO26-Seg"
TRAIN_ENV = os.environ.get("YOLO_TRAIN_ENV", "stomata_yolo")
PREDICT_ENV = os.environ.get("YOLO_PREDICT_ENV", "stomata_yolo")
PAPER_DIR = site_path("YOLO_PAPER_DIR")
PAPER_CKPT = ROOT / "model_weights" / "YOLO26-Seg" / "YOLO26-Seg.pt"
ALLOW_VERSION_MISMATCH = os.environ.get("YOLO_ALLOW_VERSION_MISMATCH") == "1"

PAPER_SHA256 = "52e11a56d2619513c3756452e252d9658d2ab5b613caf9ef86cbc3c1e9789336"
BASE_SHA256 = "92b3de0065766a17180d6219858717dc9d03cdce8a3ca9576c97fd75aabb64f3"
DATA_YAML_SHA256 = "753f82c3152e9b6aca6693af3f8ad6e6be937ed8399c4696720e210f263f3af0"
DATA_FINGERPRINT = "918cbe79a26be6e0938106096059f2491ad451597e8d029337851f769305f748"
REPRODUCED = {"8.4.46": "the earlier YOLO26-Seg-s0 retrain in 8.4.46 reproduced the paper run's "
                        "results.csv epoch for epoch"}

NOTEBOOK = {"model": str(PAPER_DIR / "yolo26x-seg.pt"), "data": str(PAPER_DIR / "stomata.yaml"), "epochs": 400,
            "patience": 50, "imgsz": 640, "batch": 14, "device": "0,1", "workers": 2, "optimizer": "AdamW",
            "lr0": 8.7e-6, "lrf": 0.01, "warmup_epochs": 3, "weight_decay": 1e-5, "amp": True, "save_period": 10,
            "seed": 0}
OUTPUT_KEYS = {"project", "name", "save_dir", "exist_ok", "mode", "resume"}
RUN_NAME = "ultralytics"
ULTRA_NOAUG = {k: 0.0 for k in ("hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective",
                                "flipud", "fliplr", "mosaic", "mixup", "cutmix", "copy_paste", "erasing", "bgr")}
AUG_KEYS = [*ULTRA_NOAUG, "close_mosaic", "copy_paste_mode", "auto_augment", "multi_scale"]
SMOKE = {"epochs": 2, "fraction": 0.1}
EXPECTED_RANDOM_OPS = {
    "paper": [("Mosaic", 1.0), ("RandomPerspective", 0.0, 0.1, 0.5, 0.0, 0.0), ("RandomHSV", 0.015, 0.7, 0.4),
              ("RandomFlip", "horizontal", 0.5)],
    "commonaug": [("RandomHSV", 0.0, 0.7, 0.4), ("RandomFlip", "vertical", 0.5), ("RandomFlip", "horizontal", 0.5)],
    "noaug": [],
}
SELECTION_RULE = ("Ultralytics best.pt: the epoch with the highest validation fitness on IS-Valid (EMA weights), "
                  "early stop after 50 epochs without improvement, as in the paper")

EXPORT = {"score_threshold": 0.001, "mask_threshold": 0.5, "nms_iou": 0.7, "imgsz": 640, "retina_masks": True,
          "category_id": 1, "seed": 42}
PAPER_MAX_DET, FIELD_MAX_DET = 300, 100
EXPORT_KEYS = (*EXPORT, "max_det", "image_dir")
PROBE = ("import json, sys, torch, ultralytics, tqdm, pycocotools; print(json.dumps({'python': sys.version.split()[0],"
         " 'torch': torch.__version__, 'cuda': torch.version.cuda, 'ultralytics': ultralytics.__version__}))")
MODE_FLAG = {"check": ["--check"], "smoke": ["--smoke"], "full": []}
ABSENT = "<absent>"


def same(a, b, key: str | None = None) -> bool:
    if key == "device":
        a, b = (str(x).replace(" ", "").strip("[]()") for x in (a, b))
    if isinstance(a, float) or isinstance(b, float):
        try:
            return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
        except (TypeError, ValueError):
            return False
    return a == b


def check_recipe(stored: dict) -> list[str]:
    return [f"{k} = {stored.get(k, ABSENT)!r}, notebook {v!r}" for k, v in NOTEBOOK.items()
            if not same(stored.get(k, ABSENT), v, k)]


def recipe_overrides(recipe: str) -> dict:
    if recipe == "paper":
        return {}
    p = cr_aug.params(recipe)
    return {**ULTRA_NOAUG, "hsv_h": p["hsv_h"], "hsv_s": p["hsv_s"], "hsv_v": p["hsv_v"], "fliplr": p["hflip_p"],
            "flipud": p["vflip_p"]}


def train_kwargs(stored: dict, recipe: str, seed: int, project: Path, smoke: bool = False) -> dict:
    kw = {k: v for k, v in stored.items() if k not in OUTPUT_KEYS}
    kw.update(recipe_overrides(recipe), seed=seed, project=str(project), name=RUN_NAME, exist_ok=False)
    return {**kw, **(SMOKE if smoke else {})}


def allowed_changes(recipe: str, smoke: bool = False) -> set:
    return {"seed", *recipe_overrides(recipe), *(SMOKE if smoke else ())}


def changed_args(a: dict, b: dict) -> dict:
    keys = sorted((set(a) | set(b)) - OUTPUT_KEYS)
    return {k: [a.get(k, ABSENT), b.get(k, ABSENT)] for k in keys if not same(a.get(k, ABSENT), b.get(k, ABSENT), k)}


def version_note(installed: str, paper: str) -> tuple[bool, str]:
    if installed == paper:
        return True, f"Ultralytics {installed} wrote the paper checkpoint"
    if installed in REPRODUCED:
        return True, f"Ultralytics {installed} (paper {paper}): {REPRODUCED[installed]}"
    if ALLOW_VERSION_MISMATCH:
        return True, f"Ultralytics {installed} (paper {paper}) accepted by YOLO_ALLOW_VERSION_MISMATCH=1: disclose it"
    return False, (f"Ultralytics {installed}, paper {paper}: set YOLO_TRAIN_ENV to an env with a reproducing version "
                   f"({', '.join([paper, *REPRODUCED])}) or YOLO_ALLOW_VERSION_MISMATCH=1 and disclose it")


def best_epochs(results_csv: Path, metrics: dict) -> tuple[list[int], int]:
    with open(results_csv, newline="") as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    keys = [k for k in metrics if rows and k in rows[0]]
    hits = [int(float(r["epoch"])) for r in rows
            if keys and all(math.isclose(float(r[k]), metrics[k], rel_tol=1e-5, abs_tol=1e-5) for k in keys)]
    return hits, len(rows)


def per_gpu_batch(kw: dict) -> int:
    return kw["batch"] // len(str(kw["device"]).split(","))


def data_fingerprint(pairs) -> str:
    rows = sorted([f"{Path(i).parent.parent.name}/{Path(i).name}", sha256_file(Path(i)),
                   sha256_file(Path(lb)) if Path(lb).is_file() else None] for i, lb in pairs)
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def mro_names(t) -> set:
    return {c.__name__ for c in type(t).__mro__}


def flatten(t) -> list:
    return [x for s in t.transforms for x in flatten(s)] if "Compose" in mro_names(t) else [t]


def op_key(t) -> tuple[tuple, bool]:
    names = mro_names(t)
    if "RandomFlip" in names:
        return ("RandomFlip", t.direction, t.p), t.p > 0
    for n in ("Mosaic", "MixUp", "CutMix", "CopyPaste"):
        if n in names:
            return (n, t.p), t.p > 0
    if "RandomPerspective" in names:
        k = ("RandomPerspective", t.degrees, t.translate, t.scale, t.shear, t.perspective)
        return k, any(k[1:])
    if "RandomHSV" in names:
        k = ("RandomHSV", t.hgain, t.sgain, t.vgain)
        return k, any(k[1:])
    if "Albumentations" in names:
        return ("Albumentations", t.transform is not None), t.transform is not None
    if "Format" in names:
        return ("Format", t.bgr), t.bgr > 0
    if "LetterBox" in names:
        return ("LetterBox", str(t.new_shape)), False
    return (type(t).__name__, "unknown"), True


def unpad(img, h: int, w: int):
    H, W = img.shape[-2:]
    top, left = int(round((H - h) / 2 - 0.1)), int(round((W - w) / 2 - 0.1))
    return img[..., top:top + h, left:left + w]


def export_settings(ds: str) -> dict:
    return {**EXPORT, "max_det": FIELD_MAX_DET if ds in FIELD_DATASETS else PAPER_MAX_DET}


def export_keys(mode: str) -> tuple:
    return EXPORT_KEYS if mode == "smoke" else (*EXPORT_KEYS, "num_images", "coco_json")


def infer_cmd(py: list, ctx: Ctx, system: str, ds: str, weights: Path) -> list:
    s = export_settings(ds)
    return [*py, SCRIPTS / "infer_yolo_seg.py", "--model-id", system, "--weights", weights,
            "--image-dir", ctx.image_dir(ds), "--coco-json", ctx.dataset_json(ds),
            "--out-json", ctx.pred_json(system, ds), "--score-threshold", s["score_threshold"],
            "--mask-threshold", s["mask_threshold"], "--nms-iou", s["nms_iou"], "--max-det", s["max_det"],
            "--imgsz", s["imgsz"], "--seed", s["seed"], "--device", "cuda:0"]


def env_python(env: str) -> list:
    if os.environ.get("CONDA_DEFAULT_ENV") == env:
        return [sys.executable]
    return [os.environ.get("CONDA_EXE", "conda"), "run", "--no-capture-output", "-n", env, "python"]


def paper_recipe() -> tuple[dict, str]:
    import torch
    import ultralytics
    from ultralytics.cfg import DEFAULT_CFG_DICT
    if not PAPER_CKPT.is_file() or sha256_file(PAPER_CKPT) != PAPER_SHA256:
        stop(f"{PAPER_CKPT} is missing or is not the paper checkpoint (sha256 {PAPER_SHA256[:12]})")
    ckpt = torch.load(PAPER_CKPT, map_location="cpu", weights_only=False)
    stored, version = dict(ckpt["train_args"]), ckpt.get("version")
    issues = check_recipe(stored)
    for p in issues:
        bad(f"paper checkpoint {p}")
    if not issues:
        ok(f"paper checkpoint {PAPER_SHA256[:12]}: {len(stored)} train_args, the notebook call "
           + ", ".join(f"{k}={stored[k]}" for k in NOTEBOOK if k not in ("model", "data")))
    odd = sorted(set(stored) ^ set(DEFAULT_CFG_DICT))
    (bad if odd else ok)(f"train_args keys vs this Ultralytics' settings: {odd or 'the same'}")
    good, note = version_note(ultralytics.__version__, version)
    (ok if good else bad)(note)
    for path, want in ((Path(stored["model"]), BASE_SHA256), (Path(stored["data"]), DATA_YAML_SHA256)):
        got = sha256_file(path) if path.is_file() else "missing"
        (ok if got == want else bad)(f"{path} sha256 {got[:12]}" + ("" if got == want else f", expected {want[:12]}"))
    return stored, version


def build_dataset(kw: dict, data: dict, img_path: str, mode: str, batch: int, rect: bool = False):
    from ultralytics.cfg import get_cfg
    from ultralytics.data import build_yolo_dataset
    return build_yolo_dataset(get_cfg(overrides=kw), img_path, batch, data, mode=mode, rect=rect, stride=32)


def report_kwargs(stored: dict, kw: dict, recipe: str) -> None:
    changed = changed_args(stored, kw)
    extra = sorted(set(changed) - allowed_changes(recipe))
    (bad if extra else ok)("model.train() gets every paper train_arg; changed: "
                           + (", ".join(f"{k} {a!r} -> {b!r}" for k, (a, b) in changed.items()) or "nothing")
                           + (f"; not allowed for {recipe}: {extra}" if extra else ""))
    info("augmentation args: " + ", ".join(f"{k}={kw.get(k, ABSENT)!r}" for k in AUG_KEYS))
    info(f"output: {kw['project']}/{kw['name']}")


def check_data(data: dict, train, val) -> None:
    info(f"{NOTEBOOK['data']}: train {data['train']}, val {data['val']}, names {data['names']}")
    (ok if data["nc"] == 1 and dict(data["names"]) == {0: "stomata"} else bad)(f"classes {data['names']}")
    for ds, name, want in ((train, "IS-Train", 147), (val, "IS-Valid", 18)):
        files = {Path(f).name for f in ds.im_files}
        labelled = sum(len(lb["cls"]) > 0 for lb in ds.labels)
        gt = {Path(im["file_name"]).name for im in json.load(open(ROOT / "datasets" / name / GT_FILENAME))["images"]}
        good = len(ds.im_files) == labelled == want and files == gt
        (ok if good else bad)(f"{name}: {len(ds.im_files)} YOLO images, {labelled} with labels, "
                              f"{len(files & gt)}/{len(gt)} named as in its {GT_FILENAME} (expected {want})")
    fp = data_fingerprint([*zip(train.im_files, train.label_files), *zip(val.im_files, val.label_files)])
    (ok if fp == DATA_FINGERPRINT else bad)(f"images and labels fingerprint {fp[:12]}" + (
        "" if fp == DATA_FINGERPRINT else f", the 2026-08-24 copy of the paper's folder has {DATA_FINGERPRINT[:12]}"))


def check_pipeline(train, recipe: str) -> None:
    ops = flatten(train.transforms)
    for t in ops:
        key, random_op = op_key(t)
        pre = getattr(t, "pre_transform", None) if key[0] == "RandomPerspective" else None
        info(f"  {'random' if random_op else 'fixed '} {key}" + (f" after {op_key(pre)[0]}" if pre is not None else ""))
    active = [op_key(t)[0] for t in ops if op_key(t)[1]]
    want = EXPECTED_RANDOM_OPS[recipe]
    (ok if active == want else bad)(f"random training transforms: {active or 'none'}"
                                    + ("" if active == want else f", expected {want}"))


def check_noaug_equivalence(kw: dict, data: dict, train) -> None:
    import torch
    batch, size = 2 * per_gpu_batch(kw), kw["imgsz"]
    square = build_dataset(kw, data, data["train"], "val", batch, rect=False)
    rect = build_dataset(kw, data, data["train"], "val", batch, rect=True)
    pos = {f: j for j, f in enumerate(rect.im_files)}
    n = len(train)
    img_bad, rect_bad, label_bad, dropped, box_err = [], [], [], 0, 0.0
    for i in range(n):
        a, b = train[i], square[i]
        name = Path(a["im_file"]).name
        if a["im_file"] != b["im_file"]:
            bad(f"train and val datasets list images in different orders at {i}: {name}")
            return
        j = pos[a["im_file"]]
        c, (h, w) = rect[j], rect.load_image(j)[2]
        if not torch.equal(a["img"], b["img"]):
            img_bad.append(name)
        if not torch.equal(unpad(a["img"], h, w), unpad(c["img"], h, w)):
            rect_bad.append(name)
        small = int(((b["bboxes"][:, 2:] * size) <= 2).any(1).sum())
        if len(a["cls"]) == len(b["cls"]) and torch.equal(a["masks"], b["masks"]) and torch.equal(a["cls"], b["cls"]):
            if len(a["cls"]):
                box_err = max(box_err, float((a["bboxes"] - b["bboxes"]).abs().max()) * size)
        elif len(b["cls"]) - len(a["cls"]) == small > 0:
            dropped += small
        else:
            label_bad.append(name)
    shape = tuple(rect[0]["img"].shape[-2:])
    (bad if img_bad else ok)(f"noaug: {n - len(img_bad)}/{n} IS-Train training tensors equal the validation "
                             f"transform's at {size}x{size} pixel for pixel"
                             + (f"; not {img_bad[:3]}" if img_bad else ""))
    (bad if rect_bad else ok)(f"the trainer's own val loader letterboxes to rect batches {shape} (pad 0.5): only the "
                              f"padding differs, the {h}x{w} image pixels are equal on {n - len(rect_bad)}/{n}")
    (bad if label_bad else ok)(f"masks and classes equal on {n - len(label_bad)}/{n} images" + (
        f"; {dropped} instance(s) with a box side <= 2 px only in the validation transform (training drops them in "
        f"RandomPerspective.box_candidates)" if dropped else "") + (f"; not {label_bad[:3]}" if label_bad else ""))
    info(f"boxes differ by up to {box_err:.2f} px: training recomputes each box from the resampled polygon")


def check_hsv(img_path: Path) -> None:
    import inspect

    import cv2
    import numpy as np
    from ultralytics.data.augment import RandomHSV
    info("installed RandomHSV:\n" + "\n".join(f"        {line}" for line in inspect.getsource(RandomHSV).splitlines()))
    p = cr_aug.params("commonaug")
    hsv = RandomHSV(hgain=p["hsv_h"], sgain=p["hsv_s"], vgain=p["hsv_v"])
    img = cv2.imread(str(img_path))
    differ = 0
    for seed in range(20):
        np.random.seed(seed)
        theirs = hsv({"img": img.copy()})["img"]
        np.random.seed(seed)
        differ += not np.array_equal(theirs, cr_aug.hsv_bgr(img, cr_aug.draw_gains(None, p)))
    (bad if differ else ok)(f"cr_aug.hsv_bgr vs RandomHSV({p['hsv_h']}, {p['hsv_s']}, {p['hsv_v']}) on "
                            f"{img_path.name}: {20 - differ}/20 seeded draws bit-identical")


def check_seed_formula(seed: int) -> None:
    import inspect

    from ultralytics.data import build
    from ultralytics.engine import trainer
    calls = [(n, line.strip()) for n, line in enumerate(inspect.getsource(trainer).splitlines(), 1)
             if "init_seeds(" in line and "import" not in line]
    for n, line in calls:
        info(f"ultralytics/engine/trainer.py:{n}: {line}")
    good = len(calls) == 1 and calls[0][1].replace(" ", "").startswith("init_seeds(self.args.seed+1+RANK")
    (ok if good else bad)(f"DDP ranks 0, 1 are seeded {seed + 1}, {seed + 2} (seed + 1 + RANK)" if good
                          else "the trainer does not seed ranks with seed + 1 + RANK: recheck the seed choice")
    src = inspect.getsource(build.build_dataloader)
    for line in src.splitlines():
        if any(k in line for k in ("manual_seed", "DistributedSampler(", "initial_seed")):
            info(f"build_dataloader: {line.strip()}")
    flat = src.replace(" ", "")
    if "initial_seed" in flat:
        info("the DistributedSampler order and the dataloader-worker seeds follow args.seed in this version")
    elif "manual_seed(6148914691236517205+RANK)" in flat:
        info("in this version the DistributedSampler order (its default seed 0) and the dataloader-worker seeds "
             "(fixed per rank) do not use args.seed: runs that differ only in seed see the same image order and "
             "augmentation draws, and the seed changes each rank's main-process RNG (the new class head's init)")
    else:
        info("dataloader seeding is neither known form; read the lines above")


def check_classification_only() -> None:
    import ultralytics
    pkg = Path(ultralytics.__file__).parent
    pat = re.compile(r"\.(erasing|auto_augment)\b")
    seg_reads = 0
    for d in ("data", "engine", "models/yolo/detect", "models/yolo/segment"):
        for f in sorted((pkg / d).rglob("*.py")):
            owner = "module"
            for n, line in enumerate(f.read_text().splitlines(), 1):
                if line.startswith(("class ", "def ")):
                    owner = re.split(r"[(:]", line.split()[1])[0]
                if pat.search(line) and not line.lstrip().startswith("#"):
                    classif = "classif" in owner.lower()
                    seg_reads += not classif
                    (info if classif else bad)(f"{f.relative_to(pkg)}:{n} [{owner}] {line.strip()[:90]}")
    if not seg_reads:
        ok("erasing and auto_augment are read only by classification code: they never reach segmentation training")


def stage_check(ctx: Ctx) -> int:
    import importlib.util

    import cv2
    import numpy as np
    import torch
    import ultralytics
    from ultralytics.data.utils import check_det_dataset
    step(f"{ctx.run_id}: train-env checks in {os.environ.get('CONDA_DEFAULT_ENV')}")
    info(f"python {platform.python_version()}, torch {torch.__version__} (CUDA {torch.version.cuda}), ultralytics "
         f"{ultralytics.__version__}, numpy {np.__version__}, opencv {cv2.__version__}, albumentations "
         f"{'installed' if importlib.util.find_spec('albumentations') else 'not installed'}")
    stored, _ = paper_recipe()
    kw = train_kwargs(stored, ctx.recipe, ctx.seed, ctx.train_dir)
    report_kwargs(stored, kw, ctx.recipe)
    data = check_det_dataset(kw["data"])
    batch = per_gpu_batch(kw)
    train = build_dataset(kw, data, data["train"], "train", batch)
    check_data(data, train, build_dataset(kw, data, data["val"], "val", 2 * batch, rect=True))
    check_pipeline(train, ctx.recipe)
    if ctx.recipe == "noaug":
        check_noaug_equivalence(kw, data, train)
    check_hsv(Path(train.im_files[0]))
    check_seed_formula(ctx.seed)
    check_classification_only()
    return exit_code()


def stage_train(ctx: Ctx) -> int:
    import torch
    import ultralytics
    from ultralytics import YOLO, settings
    smoke = ctx.mode == "smoke"
    stored, paper_version = paper_recipe()
    if problems:
        stop("the paper recipe checks failed; nothing was trained")
    kw = train_kwargs(stored, ctx.recipe, ctx.seed, ctx.train_dir, smoke)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not same(visible, kw["device"], "device"):
        stop(f"CUDA_VISIBLE_DEVICES={visible or 'unset'}: Ultralytics resets it to device {kw['device']}, which would "
             f"not be this job's GPUs; run inside the 2-GPU Slurm job (or export CUDA_VISIBLE_DEVICES={kw['device']})")
    versions = {"torch": torch.__version__, "cuda": torch.version.cuda, "ultralytics": ultralytics.__version__}
    update_meta(ctx, train_env=TRAIN_ENV, train_versions=versions, train_kwargs=kw)
    settings.update({"wandb": False})
    t0 = time.time()
    model = YOLO(kw["model"])
    model.train(**kw)
    mark_trained(ctx, save_dir=str(Path(model.trainer.save_dir).resolve()), train_kwargs=kw,
                 changed_vs_paper=changed_args(stored, kw), train_hours=round((time.time() - t0) / 3600, 3),
                 train_env=TRAIN_ENV, paper_ultralytics=paper_version, **versions)
    return exit_code()


def stage_select(ctx: Ctx) -> int:
    import torch
    rec = json.load(open(ctx.trained_path))
    save_dir, kw = Path(rec["save_dir"]), rec["train_kwargs"]
    best = save_dir / "weights" / "best.pt"
    if not best.is_file():
        stop(f"no {best}")
    ck = torch.load(best, map_location="cpu", weights_only=False)
    if changed_args(kw, dict(ck["train_args"])):
        stop(f"best.pt records other train_args than were passed: {changed_args(kw, dict(ck['train_args']))}")
    metrics = {k: float(v) for k, v in (ck.get("train_metrics") or {}).items()}
    epochs, n_run = best_epochs(save_dir / "results.csv", metrics)
    finish_training(ctx, best, SELECTION_RULE, extra_files=[save_dir / "args.yaml"],
                    **{k: v for k, v in rec.items() if k not in ("finished", "job_id", "train_kwargs")},
                    best_epoch=epochs[0] if epochs else None, best_epoch_rows=epochs, epochs_run=n_run,
                    best_fitness=metrics.get("fitness"), train_metrics=metrics)
    return exit_code()


def dump_view(sample: dict, overlap: bool, note: str) -> dict:
    import numpy as np
    img = sample["img"].permute(1, 2, 0).numpy()
    h, w = img.shape[:2]
    xywh = sample["bboxes"].numpy() * [w, h, w, h]
    boxes = np.concatenate([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], 1)
    m = sample["masks"].numpy()
    r = h // m.shape[-2]
    m = m.repeat(r, axis=-2).repeat(r, axis=-1)
    masks = [m[0] == k + 1 for k in range(len(boxes))] if overlap else list(m > 0)
    return {"image": img, "boxes": boxes, "masks": masks, "note": note}


def stage_samples(ctx: Ctx) -> int:
    import random

    import numpy as np
    from ultralytics.data.utils import check_det_dataset
    stored, _ = paper_recipe()
    kw = train_kwargs(stored, ctx.recipe, ctx.seed, ctx.train_dir)
    data = check_det_dataset(kw["data"])
    train = build_dataset(kw, data, data["train"], "train", per_gpu_batch(kw))
    random.seed(ctx.seed)
    np.random.seed(ctx.seed)
    note = f"{ctx.run_id} draw {{}} of {Path(train.im_files[0]).stem}"
    dump_samples(ctx, [dump_view(train[0], kw["overlap_mask"], note.format(i)) for i in range(4)])
    return exit_code()


STAGES = {"check": stage_check, "train": stage_train, "select": stage_select, "samples": stage_samples}


def stage_cmd(ctx: Ctx, stage: str) -> list:
    return [*env_python(TRAIN_ENV), Path(__file__).resolve(), "--run-id", ctx.run_id, *MODE_FLAG[ctx.mode],
            "--stage", stage]


def stream(cmd: list) -> int:
    info(" ".join(str(c) for c in cmd))
    with subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          env={**os.environ, "PYTHONUNBUFFERED": "1"}) as p:
        for line in p.stdout:
            print(line, end="", flush=True)
    return p.returncode


def env_versions(env: str) -> dict | None:
    r = subprocess.run([*env_python(env), "-c", PROBE], capture_output=True, text=True)
    lines = r.stdout.strip().splitlines()
    return json.loads(lines[-1]) if r.returncode == 0 and lines else None


def tail(path: Path, n: int = 25) -> None:
    for line in (path.read_text(errors="replace").splitlines() if path.exists() else [])[-n:]:
        print(f"    {line[-200:]}", flush=True)


def check_inputs() -> None:
    infer = SCRIPTS / "infer_yolo_seg.py"
    for p in (infer, SCRIPTS / "common_is.py", PAPER_CKPT):
        (ok if p.is_file() else bad)(f"{p}" if p.is_file() else f"missing {p}")
    src = infer.read_text() if infer.is_file() else ""
    for k in ("--imgsz", "--nms-iou", "retina_masks=True", '"weights_sha256"'):
        (ok if k in src else bad)(f"infer_yolo_seg.py {'has' if k in src else 'lacks'} {k}")


def check_exports() -> None:
    for ds in DATASETS:
        gt, img_dir = ROOT / "datasets" / ds / GT_FILENAME, ROOT / "datasets" / ds / "images"
        if not (gt.is_file() and img_dir.is_dir()):
            bad(f"{ds}: missing {gt} or {img_dir}")
            continue
        names = [Path(im["file_name"]).name for im in json.load(open(gt))["images"]]
        missing = sum(not (img_dir / n).is_file() for n in names)
        ref = paper_meta(PAPER_SYSTEM, ds)
        want = {**export_settings(ds), "num_images": len(names), "coco_json": str(gt), "image_dir": str(img_dir),
                "weights_sha256": PAPER_SHA256}
        diff = [f"{k} {ref.get(k)!r} vs {v!r}" for k, v in want.items() if not same(ref.get(k), v)]
        if missing or not ref or diff:
            bad(f"{ds}: {missing} image file(s) missing" if missing else
                f"{ds}: no {PRED / PAPER_SYSTEM / (ds + '_meta.json')}" if not ref else
                f"{ds}: paper export differs from this trainer's: {'; '.join(diff)}")
        else:
            ok(f"{ds}: {len(names)} images; paper export settings as passed here (max_det {want['max_det']})")


def check_state(ctx: Ctx) -> None:
    for p in check_names():
        bad(p)
    own = (*(f"{PRED / s} " for s in ctx.run["systems"]), f"{ROOT / 'replicates' / ctx.run_id} ")
    for p in check_scratch():
        if p.startswith(own):
            bad(p)
    if ctx.done_path.exists():
        info(f"{ctx.run_id} is trained (DONE); a job predicts only what is missing")
    elif ctx.trained_path.exists():
        info(f"{ctx.run_id} finished training (TRAINED); a job only selects best.pt and predicts")
    elif ctx.train_dir.exists() and any(f.suffix in CHECKPOINT_SUFFIXES for f in ctx.train_dir.rglob("*")):
        bad(f"{ctx.train_dir} holds checkpoints of an unfinished run: move {ctx.dir} to {ctx.dir.name}.failed_<job id>")
    elif ctx.train_dir.exists() and any(ctx.train_dir.iterdir()):
        info(f"{ctx.train_dir} holds no checkpoint (a job failed before saving one); the next job moves it aside")
    else:
        ok(f"{ctx.dir}: no earlier run")


class Tee:
    def __init__(self, stream):
        self.stream, self.parts = stream, []

    def write(self, s):
        self.parts.append(s)
        return self.stream.write(s)

    def flush(self):
        self.stream.flush()


def check(ctx: Ctx) -> int:
    tee = sys.stdout = Tee(sys.stdout)
    step(f"{ctx.run_id} --check: {ctx.recipe}, seed {ctx.seed}; train env {TRAIN_ENV}, predict env {PREDICT_ENV}")
    check_frozen(strict=False)
    check_inputs()
    check_exports()
    check_state(ctx)
    if stream(stage_cmd(ctx, "check")):
        bad(f"the train-env checks failed in {TRAIN_ENV}")
    v = env_versions(PREDICT_ENV)
    if v is None:
        bad(f"{PREDICT_ENV} cannot import torch, ultralytics, tqdm and pycocotools")
    else:
        paper_torch = paper_meta(PAPER_SYSTEM, "IS-Test").get("torch_version")
        (ok if v["torch"] == paper_torch else info)(f"predict env {PREDICT_ENV}: " + ", ".join(
            f"{k} {x}" for k, x in v.items()) + f"; the paper predictions used torch {paper_torch}")
    code = exit_code()
    sys.stdout = tee.stream
    write_check_report(ctx.run_id, ["".join(tee.parts).rstrip("\n")])
    return code


def train(ctx: Ctx) -> None:
    log = ctx.dir / "train.log"
    step(f"training {ctx.run_id} in {TRAIN_ENV}; Ultralytics output in {log}")
    rc = run_cmd(stage_cmd(ctx, "train"), log=log)
    if not ctx.trained_path.exists():
        tail(log)
        stop(f"{ctx.run_id}: training failed (exit {rc}), see {log}", 3)
    if rc:
        info(f"the train stage exited {rc} after {ctx.trained_path.name} was written; training is kept")


def select(ctx: Ctx) -> None:
    if stream(stage_cmd(ctx, "select")) or not ctx.done_path.exists():
        stop(f"{ctx.run_id}: selecting best.pt failed; training is kept ({ctx.trained_path.name}), resubmit to retry "
             f"only the selection", 3)
    d = done_info(ctx)
    step(f"{ctx.run_id}: best epoch {d['best_epoch']} of {d['epochs_run']}, fitness {d['best_fitness']}, "
         f"{d['train_hours']} h")


def kept(ctx: Ctx, system: str, ds: str, sha: str) -> bool:
    out = ctx.pred_json(system, ds)
    meta = out.with_name(f"{ds}_meta.json")
    if not (out.exists() or meta.exists()):
        return False
    made_by = json.load(open(meta)).get("weights_sha256") if meta.exists() else None
    if out.exists() and made_by == sha:
        info(f"{system}/{ds}: kept (made by these weights)")
        return True
    stop(f"{out} or its _meta.json was not written by these weights ({str(made_by)[:12]}, run {sha[:12]}): move both "
         f"aside and rerun with --infer-only", 3)


def predict(ctx: Ctx) -> None:
    if ctx.infer_done_path.exists():
        step(f"{ctx.run_id}: already predicted and checked ({ctx.infer_done_path.name})")
        return
    done = done_info(ctx)
    weights, sha = Path(done["weights"]), done["weights_sha256"]
    if sha256_file(weights) != sha:
        stop(f"{weights} changed since {ctx.done_path.name} recorded sha256 {sha[:12]}")
    for ds in ctx.datasets:
        if not paper_meta(PAPER_SYSTEM, ds):
            stop(f"no {PRED / PAPER_SYSTEM / (ds + '_meta.json')} to check the {ds} export against")
    versions = env_versions(PREDICT_ENV)
    if versions is None:
        stop(f"{PREDICT_ENV} cannot import torch, ultralytics, tqdm and pycocotools")
    update_meta(ctx, predict_env=PREDICT_ENV, predict_versions=versions)
    py, log = env_python(PREDICT_ENV), ctx.dir / "infer.log"
    counts = {}
    for system in ctx.run["systems"]:
        step(f"predicting {len(ctx.datasets)} dataset(s) into {ctx.pred_root / system} in {PREDICT_ENV}; log {log}")
        for ds in ctx.datasets:
            if not kept(ctx, system, ds, sha):
                rc = run_cmd(infer_cmd(py, ctx, system, ds, weights), log=log)
                (bad if rc else ok)(f"{system}/{ds}: " + (f"infer_yolo_seg.py exit {rc}" if rc else "predicted"))
        counts[system] = check_prediction_files(ctx, system, "weights_sha256", sha, export_keys(ctx.mode),
                                                paper_system=PAPER_SYSTEM)
    finish_inference(ctx, counts)


def run(ctx: Ctx) -> int:
    state = start(ctx, modules=("torch", "ultralytics"))
    if state == "train":
        if stream(stage_cmd(ctx, "check")):
            stop(f"{ctx.run_id}: the train-env checks failed; nothing was trained")
        if ctx.mode == "smoke" and stream(stage_cmd(ctx, "samples")):
            bad("the augmented sample dump failed")
        train(ctx)
    if state in ("train", "select"):
        select(ctx)
    predict(ctx)
    return exit_code()


def main() -> int:
    args = parse_args("YOLO26x-Seg trainer (README.md)",
                      extra=lambda ap: ap.add_argument("--stage", choices=sorted(STAGES), help=argparse.SUPPRESS))
    ctx = Ctx(args.run_id, args.mode, COMPONENT)
    if args.stage:
        return STAGES[args.stage](ctx)
    return check(ctx) if ctx.mode == "check" else run(ctx)


if __name__ == "__main__":
    raise SystemExit(main())
