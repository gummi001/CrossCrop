from __future__ import annotations

import json
import os
import sys
from functools import reduce
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

import cr_aug
import cr_common as cc
from cr_registry import CHECKS_DIR, COMPONENTS, GT_FILENAME, ROOT, SCRIPTS, SMOKE_DIR, get_run

WORKERS = int(os.environ.get("D2_WORKERS", 4))
CACHE_DIRS = [os.environ.get("FVCORE_CACHE", ""), "~/.torch/iopath_cache", "~/.torch/fvcore_cache"]
INFER_SCRIPT = SCRIPTS / "infer_detectron2_seg.py"
D2_PREFIX, D2_URL = "detectron2://", "https://dl.fbaipublicfiles.com/detectron2/"
CATALOG_PREFIX = "catalog://"

SPLITS = {"IS-Train": (147, 5531), "IS-Valid": (18, 695)}
EARLY_STOP_PATIENCE = 1500
SMOKE = {"SOLVER.MAX_ITER": 20, "TEST.EVAL_PERIOD": 10}
LABEL_TOL_PX = 8.0

SHARED = {"SOLVER.BASE_LR": 0.02, "SOLVER.MAX_ITER": 6000, "SOLVER.STEPS": (4000, 5500), "SOLVER.WARMUP_ITERS": 300,
          "TEST.EVAL_PERIOD": 500, "INPUT.MIN_SIZE_TEST": 800, "INPUT.MAX_SIZE_TEST": 1333,
          "INPUT.RANDOM_FLIP": "horizontal", "INPUT.FORMAT": "BGR", "INPUT.MASK_FORMAT": "polygon",
          "MODEL.MASK_ON": True, "MODEL.ROI_HEADS.NUM_CLASSES": 1, "MODEL.RESNETS.NUM_GROUPS": 32,
          "MODEL.RESNETS.WIDTH_PER_GROUP": 8}
EXPECTED = {
    "M-R-CNN": {**SHARED, "MODEL.WEIGHTS": "detectron2://COCO-InstanceSegmentation/mask_rcnn_X_101_32x8d_FPN_3x/"
                                          "139653917/model_final_2d9806.pkl",
                "MODEL.RESNETS.DEPTH": 101, "MODEL.ROI_HEADS.NAME": "StandardROIHeads",
                "SOLVER.IMS_PER_BATCH": 32, "SOLVER.AMP.ENABLED": True,
                "INPUT.MIN_SIZE_TRAIN": (640, 672, 704, 736, 768, 800), "INPUT.MIN_SIZE_TRAIN_SAMPLING": "choice",
                "INPUT.MAX_SIZE_TRAIN": 1333, "INPUT.CROP.ENABLED": False},
    "C-M-R-CNN": {**SHARED, "MODEL.WEIGHTS": "catalog://ImageNetPretrained/FAIR/X-152-32x8d-IN5k",
                  "MODEL.RESNETS.DEPTH": 152, "MODEL.RESNETS.DEFORM_ON_PER_STAGE": (False, True, True, True),
                  "MODEL.ROI_HEADS.NAME": "CascadeROIHeads", "MODEL.ROI_BOX_HEAD.NORM": "GN",
                  "MODEL.ROI_MASK_HEAD.NORM": "GN", "SOLVER.IMS_PER_BATCH": 16,
                  "SOLVER.AMP.ENABLED": False,
                  "INPUT.MIN_SIZE_TRAIN": (640, 864), "INPUT.MIN_SIZE_TRAIN_SAMPLING": "range",
                  "INPUT.MAX_SIZE_TRAIN": 1440, "INPUT.CROP.ENABLED": True, "INPUT.CROP.TYPE": "relative_range",
                  "INPUT.CROP.SIZE": (0.9, 0.9)},
}
RUN_KEYS = {"SEED", "OUTPUT_DIR", "DATALOADER.NUM_WORKERS"}
FIXED_SIZE_KEYS = {"INPUT.MIN_SIZE_TRAIN", "INPUT.MIN_SIZE_TRAIN_SAMPLING", "INPUT.MAX_SIZE_TRAIN",
                   "INPUT.RANDOM_FLIP", "INPUT.CROP.ENABLED"}

EXPORT_ARGS = {"score_threshold": "--score-threshold", "mask_threshold": "--mask-threshold",
               "max_det": "--max-det", "seed": "--seed"}
CHECKED_KEYS = (*EXPORT_ARGS, "category_id")
DATASET_KEYS = ("coco_json", "image_dir", "num_images")


class EarlyStop(BaseException):
    pass


class Tee:
    def __init__(self, stream):
        self.stream, self.text = stream, []

    def write(self, s):
        self.text.append(s)
        return self.stream.write(s)

    def __getattr__(self, name):
        return getattr(self.stream, name)


def freeze(v):
    return tuple(freeze(x) for x in v) if isinstance(v, (list, tuple)) else v


def get_key(cfg, key: str):
    try:
        return freeze(reduce(getattr, key.split("."), cfg))
    except AttributeError:
        return "<missing>"


def flatten(node, prefix: str = "") -> dict:
    out = {}
    for k, v in node.items():
        out.update(flatten(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": freeze(v)})
    return out


def config_changes(paper, cfg) -> dict:
    a, b = flatten(paper), flatten(cfg)
    return {k: (a.get(k), b.get(k)) for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)}


def recipe_problems(cfg, expected: dict) -> list[str]:
    out = [f"{k} = {get_key(cfg, k)!r}, the paper recipe has {freeze(v)!r}"
           for k, v in expected.items() if get_key(cfg, k) != freeze(v)]
    if len(cfg.DATASETS.TRAIN) != 1 or len(cfg.DATASETS.TEST) != 1:
        out.append(f"expected one train and one test dataset, got {cfg.DATASETS.TRAIN} / {cfg.DATASETS.TEST}")
    return out


def apply_run(cfg, recipe: str, seed: int, out_dir, smoke: bool) -> None:
    cfg.SEED, cfg.OUTPUT_DIR, cfg.DATALOADER.NUM_WORKERS = seed, str(out_dir), WORKERS
    if recipe != "paper":
        cfg.INPUT.MIN_SIZE_TRAIN = (cfg.INPUT.MIN_SIZE_TEST,)
        cfg.INPUT.MIN_SIZE_TRAIN_SAMPLING = "choice"
        cfg.INPUT.MAX_SIZE_TRAIN = cfg.INPUT.MAX_SIZE_TEST
        cfg.INPUT.RANDOM_FLIP = "none"
        cfg.INPUT.CROP.ENABLED = False
    if smoke:
        cfg.SOLVER.MAX_ITER, cfg.TEST.EVAL_PERIOD = SMOKE["SOLVER.MAX_ITER"], SMOKE["TEST.EVAL_PERIOD"]


def allowed_changes(recipe: str, smoke: bool) -> set:
    return RUN_KEYS | (FIXED_SIZE_KEYS if recipe != "paper" else set()) | (set(SMOKE) if smoke else set())


def config_problems(paper, cfg, component: str, recipe: str, smoke: bool) -> list[str]:
    extra = [k for k in config_changes(paper, cfg) if k not in allowed_changes(recipe, smoke)]
    return recipe_problems(paper, EXPECTED[component]) + [f"unplanned config change: {k}" for k in extra]


def paper_config(ctx) -> Path:
    return Path(ctx.run["paper_weights"]) / "config.yaml"


def load_cfgs(ctx, out_dir: Path):
    from detectron2.config import get_cfg
    paper = get_cfg()
    paper.merge_from_file(str(paper_config(ctx)))
    cfg = paper.clone()
    apply_run(cfg, ctx.recipe, ctx.seed, out_dir, ctx.mode == "smoke")
    return paper, cfg


def hsv_augmentation(T):
    class RandomHSV(T.Augmentation):
        def __init__(self, hgain: float, sgain: float, vgain: float):
            super().__init__()
            self.hgain, self.sgain, self.vgain = hgain, sgain, vgain

        def get_transform(self, image):
            r = cr_aug.draw_gains(None, {"hsv_h": self.hgain, "hsv_s": self.sgain, "hsv_v": self.vgain})
            return T.ColorTransform(lambda img: cr_aug.hsv_bgr(np.ascontiguousarray(img), r))

    return RandomHSV


def recipe_augs(T, base: list, recipe: str) -> list:
    if recipe == "noaug":
        return list(base)
    p = cr_aug.params(recipe)
    return [*base, T.RandomFlip(prob=p["hflip_p"], horizontal=True, vertical=False),
            T.RandomFlip(prob=p["vflip_p"], horizontal=False, vertical=True),
            hsv_augmentation(T)(p["hsv_h"], p["hsv_s"], p["hsv_v"])]


def build_mapper(cfg, recipe: str):
    from detectron2.data import DatasetMapper
    from detectron2.data import detection_utils as utils
    from detectron2.data import transforms as T
    if recipe == "paper":
        return DatasetMapper(cfg, is_train=True)
    return DatasetMapper(cfg, is_train=True, augmentations=recipe_augs(T, utils.build_augmentation(cfg, True), recipe))


def aug_repr(a) -> str:
    return f"{type(a).__name__}({', '.join(f'{k}={v!r}' for k, v in vars(a).items() if not k.startswith('_'))})"


def describe_mapper(mapper) -> list[str]:
    return [aug_repr(a) for a in mapper.augmentations.augs] + [
        f"recompute_boxes={mapper.recompute_boxes}, image_format={mapper.image_format}, "
        f"mask_format={mapper.instance_mask_format}"]


def label_mismatch(boxes, masks, tol: float = LABEL_TOL_PX) -> int:
    n = 0
    for b, m in zip(np.asarray(boxes, dtype=float), masks):
        ys, xs = np.nonzero(m)
        if len(xs) and np.abs(np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]) - b).max() > tol:
            n += 1
    return n


def same_polygons(p, q) -> bool:
    return len(p) == len(q) and all(len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))
                                    for a, b in zip(p, q))


def view(d: dict) -> dict:
    from detectron2.structures import polygons_to_bitmask
    img = np.ascontiguousarray(d["image"].permute(1, 2, 0).numpy()[..., ::-1])
    inst = d["instances"]
    return {"image": img, "boxes": inst.gt_boxes.tensor.numpy(),
            "masks": [polygons_to_bitmask(p, *img.shape[:2]) for p in inst.gt_masks.polygons]}


def record_mismatch(record: dict) -> int:
    from detectron2.structures import BoxMode, polygons_to_bitmask
    anns = [a for a in record["annotations"] if not a.get("iscrowd", 0)]
    boxes = [BoxMode.convert(a["bbox"], a["bbox_mode"], BoxMode.XYXY_ABS) for a in anns]
    masks = [polygons_to_bitmask([np.asarray(p, dtype=float) for p in a["segmentation"]],
                                 record["height"], record["width"]) for a in anns]
    return label_mismatch(boxes, masks)


def noaug_problems(cfg, mapper, record: dict, first: dict) -> list[str]:
    import cv2
    import torch
    from detectron2.data import DatasetMapper
    from detectron2.data import detection_utils as utils
    from detectron2.data import transforms as T
    np.random.seed(cfg.SEED + 1)
    train = mapper(record)
    test = DatasetMapper(cfg, is_train=True, augmentations=utils.build_augmentation(cfg, is_train=False))(record)
    evaluation = DatasetMapper(cfg, is_train=False)(record)
    bgr = cv2.imread(record["file_name"])
    predictor = T.ResizeShortestEdge([cfg.INPUT.MIN_SIZE_TEST] * 2, cfg.INPUT.MAX_SIZE_TEST)
    pred = torch.as_tensor(np.ascontiguousarray(predictor.get_transform(bgr).apply_image(bgr).transpose(2, 0, 1)))
    a, b, f = train["instances"], test["instances"], first["instances"]
    same = {
        "input under another RNG state": torch.equal(train["image"], first["image"])
        and torch.equal(a.gt_boxes.tensor, f.gt_boxes.tensor),
        "image vs the evaluation mapper": torch.equal(train["image"], evaluation["image"]),
        "image vs DefaultPredictor's input (cv2.imread, test resize)": torch.equal(train["image"], pred),
        "image vs the test-resize mapper": torch.equal(train["image"], test["image"]),
        "boxes vs the test-resize mapper": torch.equal(a.gt_boxes.tensor, b.gt_boxes.tensor),
        "classes vs the test-resize mapper": torch.equal(a.gt_classes, b.gt_classes),
        "polygons vs the test-resize mapper": same_polygons(a.gt_masks.polygons, b.gt_masks.polygons),
    }
    cc.info(f"noaug input {record['width']}x{record['height']} -> {train['image'].shape[2]}x{train['image'].shape[1]}, "
            f"{len(a)} instances")
    return [f"noaug {k} differ" for k, ok in same.items() if not ok]


def mapper_checks(cfg, recipe: str, record: dict, n: int = 4):
    mapper = build_mapper(cfg, recipe)
    np.random.seed(cfg.SEED)
    outputs = [mapper(record) for _ in range(n)]
    views = [view(o) for o in outputs]
    floor = record_mismatch(record)
    if floor:
        cc.info(f"{Path(record['file_name']).name}: {floor} GT boxes already differ from their polygons "
                f"by > {LABEL_TOL_PX:g} px")
    problems = [f"augmented sample {i}: {k} of {len(v['boxes'])} masks off their boxes (GT itself: {floor})"
                for i, v in enumerate(views) if (k := label_mismatch(v["boxes"], v["masks"])) > floor]
    problems += [f"augmented sample {i} has no instances" for i, v in enumerate(views) if not len(v["boxes"])]
    if recipe == "noaug":
        problems += noaug_problems(cfg, mapper, record, outputs[0])
    return mapper, views, problems


def valid_annotation(a: dict) -> bool:
    b, seg = a.get("bbox"), a.get("segmentation")
    has_mask = (isinstance(seg, list) and any(isinstance(p, list) and len(p) >= 6 for p in seg)
                or isinstance(seg, dict) and "counts" in seg)
    return isinstance(b, list) and len(b) == 4 and b[2] > 0 and b[3] > 0 and has_mask


def load_split(split: str) -> tuple[dict, dict]:
    src = ROOT / "datasets" / split
    coco = json.load(open(src / GT_FILENAME))
    missing = [im["file_name"] for im in coco["images"]
               if not (src / "images" / Path(im["file_name"]).name).is_file()]
    for im in coco["images"]:
        im["file_name"] = Path(im["file_name"]).name
    total = len(coco["annotations"])
    coco["categories"] = [{"id": 1, "name": "stomata", "supercategory": "stomata"}]
    coco["annotations"] = [{**a, "category_id": 1, "iscrowd": a.get("iscrowd", 0)}
                           for a in coco["annotations"] if valid_annotation(a)]
    return coco, {"images": len(coco["images"]), "annotations": total, "kept": len(coco["annotations"]),
                  "missing": missing}


def split_problems(loaded: dict) -> list[str]:
    out = []
    for split, (_, s) in loaded.items():
        if (s["images"], s["annotations"]) != SPLITS[split]:
            out.append(f"{split}: {s['images']} images / {s['annotations']} annotations, "
                       f"expected {SPLITS[split][0]} / {SPLITS[split][1]}")
        if s["missing"]:
            out.append(f"{split}: {len(s['missing'])} images missing, e.g. {s['missing'][:3]}")
    return out


def register_splits(cfg, loaded: dict, workdir: Path) -> None:
    from detectron2.data.datasets import register_coco_instances
    workdir.mkdir(parents=True, exist_ok=True)
    for name, split in ((cfg.DATASETS.TRAIN[0], "IS-Train"), (cfg.DATASETS.TEST[0], "IS-Valid")):
        coco, s = loaded[split]
        dst = workdir / f"{split}.json"
        dst.write_text(json.dumps(coco))
        register_coco_instances(name, {}, str(dst), str(ROOT / "datasets" / split / "images"))
        cc.info(f"{split} -> {name}: {s['images']} images, {s['kept']} of {s['annotations']} annotations kept")


def first_record(cfg) -> dict:
    from detectron2.data import DatasetCatalog
    return DatasetCatalog.get(cfg.DATASETS.TRAIN[0])[0]


def init_url(weights: str) -> str:
    if weights.startswith(CATALOG_PREFIX):
        from detectron2.checkpoint.catalog import ModelCatalog
        return ModelCatalog.get(weights[len(CATALOG_PREFIX):])
    if weights.startswith(D2_PREFIX):
        return D2_URL + weights[len(D2_PREFIX):]
    return weights


def cache_path(url: str, cache_dir: str) -> Path:
    return Path(cache_dir).expanduser() / urlparse(url).path.lstrip("/")


def cached_init(weights: str) -> tuple[str, Path | None]:
    url = init_url(weights)
    hits = [cache_path(url, d) for d in CACHE_DIRS if d and cache_path(url, d).is_file()]
    return url, hits[0] if hits else None


def init_missing(url: str) -> str:
    dst = cache_path(url, next(d for d in CACHE_DIRS if d))
    return f"init weights not cached (compute nodes may have no internet); on a login node: " \
           f"mkdir -p {dst.parent} && wget -O {dst} {url}"


def make_trainer(cfg, recipe: str):
    from detectron2.data import build_detection_train_loader
    from detectron2.engine import DefaultTrainer, hooks
    from detectron2.evaluation import COCOEvaluator

    class EarlyStopping(hooks.HookBase):
        def __init__(self, period: int, patience: int):
            self.period, self.patience = period, patience
            self.best, self.best_iter, self.stopped_at = -float("inf"), 0, None

        def after_step(self):
            it = self.trainer.iter + 1
            if it % self.period:
                return
            latest = self.trainer.storage.latest()
            ap = latest.get("segm/AP", latest.get("bbox/AP", (None,)))[0]
            if ap is None:
                return
            if ap > self.best:
                self.best, self.best_iter = ap, it
                print(f"[EarlyStop] iter {it}: new best segm/AP = {ap:.4f}", flush=True)
            elif it - self.best_iter >= self.patience:
                self.stopped_at = it
                print(f"[EarlyStop] stopping at iter {it}; best {self.best:.4f} @ {self.best_iter}", flush=True)
                raise EarlyStop

    class Trainer(DefaultTrainer):
        @classmethod
        def build_evaluator(cls, cfg, dataset_name, output_folder=None):
            out = output_folder or os.path.join(cfg.OUTPUT_DIR, f"eval_{dataset_name}")
            os.makedirs(out, exist_ok=True)
            return COCOEvaluator(dataset_name, output_dir=out)

        @classmethod
        def build_train_loader(cls, cfg):
            return build_detection_train_loader(cfg, mapper=build_mapper(cfg, recipe))

        def build_hooks(self):
            period = self.cfg.TEST.EVAL_PERIOD
            self.best_hook = hooks.BestCheckpointer(period, self.checkpointer, "segm/AP", "max",
                                                    file_prefix="model_best")
            self.stop_hook = EarlyStopping(period, EARLY_STOP_PATIENCE)
            return super().build_hooks() + [self.best_hook, self.stop_hook]

    return Trainer(cfg)


def train(ctx) -> None:
    from detectron2.utils.env import seed_all_rng
    from detectron2.utils.logger import setup_logger

    paper, cfg = load_cfgs(ctx, ctx.train_dir)
    url, init = cached_init(cfg.MODEL.WEIGHTS)
    loaded = {split: load_split(split) for split in SPLITS}
    problems = (config_problems(paper, cfg, ctx.run["component"], ctx.recipe, ctx.mode == "smoke")
                + ([] if init else [init_missing(url)]) + split_problems(loaded))
    if problems:
        cc.stop("; ".join(problems))
    register_splits(cfg, loaded, ctx.train_dir)
    mapper, views, problems = mapper_checks(cfg, ctx.recipe, first_record(cfg))
    if problems:
        cc.stop("; ".join(problems))
    if ctx.mode == "smoke":
        cc.dump_samples(ctx, [{**v, "note": f"{ctx.run_id} sample {i}"} for i, v in enumerate(views)])

    for name in ("detectron2", "fvcore"):
        setup_logger(output=str(ctx.train_dir), name=name)
    cfg_path = ctx.train_dir / "config.yaml"
    cfg_path.write_text(cfg.dump())
    cc.update_meta(ctx, d2={
        "paper_config": str(paper_config(ctx)), "paper_config_sha256": cc.sha256_file(paper_config(ctx)),
        "config_changes": config_changes(paper, cfg), "train_mapper": describe_mapper(mapper),
        "init_weights": cfg.MODEL.WEIGHTS, "init_file": str(init), "init_sha256": cc.sha256_file(init),
        "workers": WORKERS, "early_stop_patience": EARLY_STOP_PATIENCE,
        "aug_rng": "global NumPy RNG, seeded from cfg.SEED by seed_all_rng and Detectron2's per-worker reseeding"})

    seed_all_rng(cfg.SEED)
    trainer = make_trainer(cfg, ctx.recipe)
    trainer.checkpointer.load(str(init), checkpointables=[])
    cc.step(f"{ctx.run_id}: training up to {cfg.SOLVER.MAX_ITER} iterations, batch {cfg.SOLVER.IMS_PER_BATCH}")
    try:
        trainer.train()
    except EarlyStop:
        pass
    stopped = trainer.stop_hook.stopped_at
    cc.mark_trained(ctx, config=str(cfg_path), eval_period=cfg.TEST.EVAL_PERIOD,
                    early_stop_patience=EARLY_STOP_PATIENCE, best_segm_ap=trainer.best_hook.best_metric,
                    best_checkpoint_iteration=trainer.best_hook.best_iter,
                    iterations_run=stopped or cfg.SOLVER.MAX_ITER, early_stopped=stopped is not None)
    del trainer
    cc.free_gpu(ctx.run_id)


def select(ctx) -> None:
    rec = json.load(open(ctx.trained_path))
    best = ctx.train_dir / "model_best.pth"
    if best.exists():
        weights, rule = best, (f"model_best.pth: highest IS-Valid segm/AP, evaluated every {rec['eval_period']} "
                               f"iterations; stop after {rec['early_stop_patience']} iterations without a new best")
    else:
        weights, rule = ctx.train_dir / "model_final.pth", "model_final.pth: no finite IS-Valid segm/AP, no model_best"
    config = Path(rec["config"])
    ctx.weights_dir.mkdir(parents=True, exist_ok=True)
    cc.finish_training(ctx, weights, rule, extra_files=[config], config=str(ctx.weights_dir / config.name),
                       **{k: rec[k] for k in ("best_segm_ap", "best_checkpoint_iteration", "iterations_run",
                                              "early_stopped")})


def paper_system(ctx) -> str:
    return COMPONENTS[ctx.run["component"]]["paper_system"]


def export_settings(ctx, ds: str) -> dict:
    ref = cc.paper_meta(paper_system(ctx), ds)
    return {k: ref[k] for k in EXPORT_ARGS}


def export_problems(ctx) -> list[str]:
    out = []
    for ds in ctx.datasets:
        ref = cc.paper_meta(paper_system(ctx), ds)
        lacking = [k for k in EXPORT_ARGS if k not in ref]
        if lacking:
            out.append(f"{paper_system(ctx)}/{ds}_meta.json " + ("missing" if not ref else f"lacks {lacking}"))
        elif ctx.mode != "smoke":
            here = {"coco_json": str(ctx.dataset_json(ds)), "image_dir": str(ctx.image_dir(ds))}
            out += [f"{ds}: {k} {v} vs paper {ref.get(k)}" for k, v in here.items() if ref.get(k) != v]
    return out


def predict(ctx, system: str, ds: str, weights: Path, config: Path, sha: str) -> None:
    out = ctx.pred_json(system, ds)
    meta = out.with_name(f"{ds}_meta.json")
    if meta.exists():
        got = json.load(open(meta)).get("weights_sha256")
        if got != sha:
            cc.stop(f"{meta} carries weights {str(got)[:12]}, not this run's {sha[:12]}", 4)
        cc.info(f"{system}/{ds}: already predicted with these weights")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    settings = [a for k, v in export_settings(ctx, ds).items() for a in (EXPORT_ARGS[k], v)]
    cmd = [sys.executable, INFER_SCRIPT, "--model-id", system, "--config", config, "--weights", weights,
           "--image-dir", ctx.image_dir(ds), "--coco-json", ctx.dataset_json(ds), "--out-json", out,
           *settings, "--device", "cuda:0", "--overwrite"]
    if cc.run_cmd(cmd):
        cc.bad(f"{system}/{ds}: inference failed")


def infer(ctx) -> None:
    done = cc.done_info(ctx)
    weights, config, sha = Path(done["weights"]), Path(done["config"]), done["weights_sha256"]
    problems = export_problems(ctx)
    if problems:
        cc.stop("paper export settings unusable: " + "; ".join(problems))
    keys = CHECKED_KEYS + (() if ctx.mode == "smoke" else DATASET_KEYS)
    counts = {}
    for system in ctx.run["systems"]:
        cc.step(f"{ctx.run_id}: predicting {len(ctx.datasets)} dataset(s) into {ctx.pred_root / system}")
        for ds in ctx.datasets:
            predict(ctx, system, ds, weights, config, sha)
        counts[system] = cc.check_prediction_files(ctx, system, "weights_sha256", sha, keys, paper_system(ctx))
    cc.finish_inference(ctx, counts)


def report(problems: list[str], good: str) -> None:
    for p in problems:
        cc.bad(p)
    if not problems:
        cc.ok(good)


def check_config(ctx):
    path = paper_config(ctx)
    if not path.is_file():
        cc.bad(f"paper config {path} missing")
        return None
    paper, cfg = load_cfgs(ctx, ctx.train_dir)
    problems = config_problems(paper, cfg, ctx.run["component"], ctx.recipe, smoke=False)
    report(problems, f"{path} holds the {ctx.run['component']} paper recipe")
    for k, (a, b) in config_changes(paper, cfg).items():
        cc.info(f"config {k}: {a!r} -> {b!r}")
    url, init = cached_init(cfg.MODEL.WEIGHTS)
    if init:
        cc.ok(f"init weights {cfg.MODEL.WEIGHTS} cached at {init} ({init.stat().st_size / 2**20:.0f} MiB)")
    else:
        cc.bad(init_missing(url))
    return None if problems else cfg


def check_data(ctx):
    loaded = {split: load_split(split) for split in SPLITS}
    problems = split_problems(loaded)
    report(problems, ", ".join(f"{s} {n[0]} images / {n[1]} annotations" for s, n in SPLITS.items()))
    for ds in ctx.datasets:
        gt, images = ctx.dataset_json(ds), ctx.image_dir(ds)
        n = len(json.load(open(gt))["images"]) if gt.is_file() else 0
        found = sum(1 for _ in images.iterdir()) if images.is_dir() else 0
        (cc.ok if n and found >= n else cc.bad)(f"{ds}: {n} images in {gt.name}, {found} files in images/")
    return None if problems else loaded


def check_mapper(ctx, cfg, loaded: dict) -> None:
    register_splits(cfg, loaded, CHECKS_DIR / ctx.run_id)
    mapper, _, problems = mapper_checks(cfg, ctx.recipe, first_record(cfg))
    for line in describe_mapper(mapper):
        cc.info(f"train mapper: {line}")
    cc.info(f"augmentation spec: {ctx.aug}")
    report(problems, "labels follow the image in 4 augmented samples"
           + ("; noaug input equals the test-time input" if ctx.recipe == "noaug" else ""))


def check_export(ctx) -> None:
    for f in (INFER_SCRIPT, SCRIPTS / "common_is.py"):
        (cc.ok if f.is_file() else cc.bad)(f"inference code {f}")
    problems = export_problems(ctx)
    report(problems, f"{paper_system(ctx)} _meta.json for all {len(ctx.datasets)} datasets, same GT and images")
    if not problems:
        for ds in ctx.datasets:
            cc.info(f"export {ds}: " + ", ".join(f"{k} {v}" for k, v in export_settings(ctx, ds).items()))


def check_outputs(ctx) -> None:
    cc.info(f"run dir {ctx.dir} (train/, weights/, run_meta.json, TRAINED, DONE, INFER_DONE)")
    cc.info(f"smoke dir {SMOKE_DIR / ctx.run_id}; this report {CHECKS_DIR / ctx.run_id}.txt")
    for s in ctx.run["systems"]:
        cc.info(f"predictions {ctx.pred_root / s}/<dataset>.json, {len(ctx.datasets)} datasets")
    if ctx.done_path.exists():
        cc.info(f"{ctx.done_path} exists: a job only predicts what is missing")
        return
    problems = [f"{ctx.pred_root / s} has files but {ctx.run_id} has no DONE" for s in ctx.run["systems"]
                if (ctx.pred_root / s).is_dir() and any((ctx.pred_root / s).iterdir())]
    if ctx.trained_path.exists():
        cc.info(f"{ctx.trained_path} exists: a job only selects, copies and predicts")
    elif ctx.train_dir.is_dir() and any(f.suffix in cc.CHECKPOINT_SUFFIXES for f in ctx.train_dir.rglob("*")):
        problems.append(f"{ctx.train_dir} holds checkpoints of an unfinished run: move {ctx.dir} aside")
    if (ROOT / "replicates" / ctx.run_id).exists():
        problems.append(f"{ROOT / 'replicates' / ctx.run_id} exists from an earlier round")
    report(problems, "no collision with existing runs or predictions")


def run_checks(ctx) -> None:
    cc.step(f"{ctx.run_id}: --check ({ctx.run['component']}, {ctx.recipe}, seed {ctx.seed})")
    v = cc.versions(("torch", "detectron2", "numpy", "cv2"))
    cc.info(", ".join(f"{k} {x}" for k, x in v.items()))
    if str(v["detectron2"]).startswith("unavailable"):
        cc.bad("detectron2 does not import: activate stomata_d2")
        return
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    cc.info(f"{cpus} CPU(s) for this process; {WORKERS} data-loader workers (D2_WORKERS)")
    cc.check_frozen(strict=False)
    cfg = check_config(ctx)
    loaded = check_data(ctx)
    if cfg is not None and loaded is not None:
        check_mapper(ctx, cfg, loaded)
    check_export(ctx)
    check_outputs(ctx)


def check(ctx) -> int:
    tee = Tee(sys.stdout)
    sys.stdout = tee
    try:
        run_checks(ctx)
        return cc.exit_code()
    finally:
        sys.stdout = tee.stream
        cc.write_check_report(ctx.run_id, "".join(tee.text).splitlines())


def require_gpu() -> None:
    import torch
    if not torch.cuda.is_available():
        cc.stop("no CUDA device: training and inference need a GPU job")


def main() -> int:
    args = cc.parse_args("Mask R-CNN and Cascade Mask R-CNN runs (Detectron2)")
    component = get_run(args.run_id)["component"]
    if component not in EXPECTED:
        cc.stop(f"{args.run_id} is a {component} run; cr_d2.py trains {' and '.join(EXPECTED)}")
    ctx = cc.Ctx(args.run_id, args.mode, component)
    if ctx.mode == "check":
        return check(ctx)
    require_gpu()
    state = cc.start(ctx, modules=("torch", "detectron2"))
    if state == "train":
        train(ctx)
    if state in ("train", "select"):
        select(ctx)
    infer(ctx)
    return cc.exit_code()


if __name__ == "__main__":
    raise SystemExit(main())
