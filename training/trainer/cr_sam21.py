from __future__ import annotations

import copy
import importlib
import json
import os
import re
import sys
import traceback
from pathlib import Path

import cr_aug
import cr_common as cc
import cr_sam_common as sc
from cr_registry import BY_ID, DATASETS, EXISTING_RUNS, ROOT, RUNS, RUNS_DIR, SCRIPTS, SMOKE_DIR, site_path

COMPONENT = "SAM2.1"
REPO = site_path("SAM2_REPO")
CFG_DIR = REPO / "sam2" / "configs" / "sam2.1_training"
PAPER_CFG = CFG_DIR / "sam2.1_hiera_l_corn_sa1b_finetune.yaml"
PAPER_CFG_SHA256 = "8596e4550ee21151410794335126b1b4cfc037929a6130180a583011ed48e5ff"
PAPER_CKPT = ROOT / "model_weights" / "SAM2.1" / "SAM2.1.pt"
PAPER_CKPT_SHA256 = "37e96688866353b0ae0204dc947683079f50d29e9ace98f70feed165170489b0"
PAPER_GDINO = ROOT / "model_weights" / "GDINO-SB"
SHA_KEY = "sam2_checkpoint_sha256"
MODULES = ("torch", "torchvision", "numpy", "cv2", "hydra", "omegaconf")

PAPER = {"trainer.seed_value": 123, "trainer.checkpoint.save_freq": 1, "trainer.mode": "train_only",
         "scratch.num_epochs": 60, "scratch.train_batch_size": 1, "scratch.resolution": 1024,
         "dataset.multiplier": 2, "launcher.gpus_per_node": 2}
EPOCHS, TRAIN_STEPS, RESOLUTION, TRAIN_IMAGES, VALID_IMAGES, SMOKE_IMAGES = 60, 8820, 1024, 147, 18, 4
KEYS = ("trainer.seed_value", "launcher.experiment_log_dir", "trainer.checkpoint.save_freq")
SMOKE_KEYS = ("scratch.num_epochs", "dataset.file_list_txt")
LIST_KEY = "vos.train_transforms"
AUGMENTATION = {"RandomHorizontalFlip", "RandomAffine", "ColorJitter", "RandomGrayscale"}
LISTS = {
    "paper": ["RandomHorizontalFlip", "RandomAffine", "RandomResizeAPI", "ColorJitter", "RandomGrayscale",
              "ColorJitter", "ToTensorAPI", "NormalizeAPI"],
    "noaug": ["RandomResizeAPI", "ToTensorAPI", "NormalizeAPI"],
    "commonaug": ["RandomResizeAPI", "Sam2CommonAug", "ToTensorAPI", "NormalizeAPI"],
}
WHY = {
    "trainer.seed_value": "the run's seed; rank r is seeded with (seed + r) x 60, so seeds on two GPUs differ by >= 2",
    "launcher.experiment_log_dir": "this run's train/ folder",
    "trainer.checkpoint.save_freq": "1 -> 0: save_freq 1 kept 60 per-epoch copies of 2.6 GB; checkpoint.pt, rewritten "
                                    "every epoch, is the final epoch-60 model the paper used and is kept (as in the "
                                    "earlier runs)",
    "vos.train_transforms": "noaug: RandomHorizontalFlip, RandomAffine, both ColorJitter and RandomGrayscale removed; "
                            "commonaug: as noaug plus cr_sam_transforms.Sam2CommonAug after the fixed 1024 x 1024 "
                            "RandomResizeAPI and before ToTensorAPI (uint8 PIL image; Ultralytics also applies HSV "
                            "and flips after its resize)",
    "scratch.num_epochs": "smoke only: 1 epoch",
    "dataset.file_list_txt": f"smoke only: the first {SMOKE_IMAGES} training images",
}
SELECTION = "final checkpoint.pt after the last epoch (train_only, no validation), as the paper's SAM2.1.pt"

_SHARED = {"score_threshold": "--score-threshold", "max_det": "--max-det", "box_chunk": "--box-chunk",
           "sam2_config": "--sam2-config", "seed": "--seed"}
FLAGS = {"gdino": {**_SHARED, "processor_id": "--processor-id", "text_prompt": "--text-prompt",
                   "box_threshold": "--box-threshold", "text_threshold": "--text-threshold", "nms_iou": "--nms-iou",
                   "max_box_area_frac": "--max-box-area-frac", "min_box_area": "--min-box-area"},
         "gt": {**_SHARED, "score_source": "--score-source"}}
PAPER_SYSTEM = {"gdino": "GDINO-SAM2.1", "gt": "GTbox-SAM2.1"}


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
    keep = [it for it in items if sc.short(it[0]) not in AUGMENTATION]
    if recipe == "commonaug":
        i = [sc.short(t) for t, _ in keep].index("ToTensorAPI")
        keep.insert(i, sc.aug_item("cr_sam_transforms.Sam2CommonAug", cr_aug.params("commonaug"), keep[i - 1][1]))
    if [sc.short(t) for t, _ in keep] != LISTS[recipe]:
        raise ValueError(f"{recipe} list came out as {[sc.short(t) for t, _ in keep]}")
    return lines[:lo] + [line for _, item in keep for line in item] + lines[hi:]


def make_config(paper: str, recipe: str, seed: int, log_dir, smoke_list=None) -> str:
    lines = paper.splitlines(keepends=True)
    check_paper_values(lines, PAPER)
    sc.set_value(lines, "trainer.seed_value", seed)
    sc.set_value(lines, "launcher.experiment_log_dir", log_dir)
    sc.set_value(lines, "trainer.checkpoint.save_freq", 0)
    if smoke_list:
        sc.set_value(lines, "scratch.num_epochs", 1)
        sc.set_value(lines, "dataset.file_list_txt", smoke_list)
    return "".join(edit_transforms(lines, recipe))


def config_name(ctx) -> str:
    return f"cr_{ctx.run_id}{'_smoke' if ctx.mode == 'smoke' else ''}.yaml"


def smoke_list(ctx) -> Path:
    src = Path(sc.value(PAPER_CFG.read_text().splitlines(), "dataset.file_list_txt"))
    names = [l.strip() for l in src.read_text().splitlines() if l.strip()][:SMOKE_IMAGES]
    out = ctx.dir / "smoke_train.txt"
    out.write_text("".join(f"{n}\n" for n in names))
    return out


def prepare(ctx):
    from training.utils.train_utils import register_omegaconf_resolvers
    paper = PAPER_CFG.read_text()
    sha = cc.sha256_file(PAPER_CFG)
    (cc.ok if sha == PAPER_CFG_SHA256 else cc.bad)(f"paper config {PAPER_CFG} sha256 {sha[:12]} "
                                                   f"(expected {PAPER_CFG_SHA256[:12]})")
    smoke = smoke_list(ctx) if ctx.mode == "smoke" else None
    text = make_config(paper, ctx.recipe, ctx.seed, ctx.train_dir, smoke)
    scalars = KEYS + (SMOKE_KEYS if smoke else ())
    list_key = LIST_KEY if ctx.recipe != "paper" else None
    keys = scalars + ((list_key,) if list_key else ())
    allowed, span = sc.allowed_lines(paper.splitlines(), scalars, list_key)
    name = config_name(ctx)
    lines, outside = sc.diff(paper, text, allowed, span)
    cc.info(f"{name} vs {PAPER_CFG.name}, line by line (- paper line, + generated line):")
    for line in lines:
        print(line, flush=True)
    for o in outside:
        cc.bad(o)
    path = CFG_DIR / name
    sc.write_if_changed(path, text)
    cc.ok(f"wrote {path}")
    sc.resolvers(register_omegaconf_resolvers)
    cfg = sc.compose("sam2", f"configs/sam2.1_training/{name}")
    ts = sc.check_config(cfg, PAPER_CFG, keys, LIST_KEY)
    rs = [t for t in sc.compose_list(ts) if type(t).__name__ == "RandomResizeAPI"]
    det = len(rs) == 1 and rs[0].sizes == [RESOLUTION] and rs[0].square
    (cc.ok if det else cc.bad)(f"RandomResizeAPI is one fixed {RESOLUTION} x {RESOLUTION} square (deterministic)")
    meta = {"repo": str(REPO), "paper_config": str(PAPER_CFG), "paper_config_sha256": sha, "config": str(path),
            "config_sha256": cc.sha256_file(path), "config_diff": lines,
            "changes": {k: WHY[k] for k in keys}, "train_transforms": LISTS[ctx.recipe]}
    return path, name, cfg, meta


def dataset(cfg):
    from hydra.utils import instantiate
    return instantiate(cfg.trainer.data.train.datasets[0].dataset.datasets[0])


def raw_datapoint(ds):
    video, loader = ds.video_dataset.get_video(0)
    return ds.construct(video, ds.sampler.sample(video, loader, epoch=0), loader), video.frames[0].image_path


def same(a, b) -> bool:
    import numpy as np
    import torch
    fa, fb = a.frames[0], b.frames[0]
    img = (torch.equal(fa.data, fb.data) if isinstance(fa.data, torch.Tensor)
           else np.array_equal(np.asarray(fa.data), np.asarray(fb.data)))
    return img and len(fa.objects) == len(fb.objects) and all(
        torch.equal(x.segment, y.segment) for x, y in zip(fa.objects, fb.objects))


def check_on_image(ctx, cfg) -> None:
    import numpy as np
    import torch
    from PIL import Image
    ds = dataset(cfg)
    raw, path = raw_datapoint(ds)
    ts = sc.compose_list(ds._transforms)
    if ctx.recipe == "noaug":
        from sam2.utils.transforms import SAM2Transforms
        a, b = sc.apply(ts, copy.deepcopy(raw)), sc.apply(ts, copy.deepcopy(raw))
        (cc.ok if same(a, b) else cc.bad)(f"noaug training transform is deterministic on {path} (image tensor and "
                                          f"{len(a.frames[0].objects)} masks identical on two passes)")
        ev = SAM2Transforms(resolution=RESOLUTION, mask_threshold=0.0)(np.asarray(raw.frames[0].data))
        t = a.frames[0].data
        if ev.shape != t.shape:
            cc.bad(f"noaug image {tuple(t.shape)} vs predictor {tuple(ev.shape)}")
            return
        d = (t - ev).abs()
        cc.info(f"noaug vs SAM2Transforms (infer_sam21.py's input) on {path}: both {tuple(t.shape)}, max |diff| "
                f"{d.max():.4f}, mean {d.mean():.5f} (normalised units). Not bit-identical by construction: training "
                f"resizes the uint8 PIL image (PIL bilinear), the predictor the float tensor (torch bilinear); same "
                f"square resize, no crop or pad, same mean/std. The predictor has no mask path: training masks are "
                f"the ground truth through the same RandomResizeAPI")
    if ctx.recipe == "commonaug":
        from training.dataset.transforms import hflip
        k = [type(t).__name__ for t in ts].index("Sam2CommonAug")
        aug, base = ts[k], sc.apply(ts[:k], copy.deepcopy(raw))
        zero = np.zeros(3)
        mine = aug.apply(copy.deepcopy(base), {"hflip": True, "vflip": False, "gains": zero})
        (cc.ok if same(mine, hflip(copy.deepcopy(base), 0)) else cc.bad)(
            "Sam2CommonAug horizontal flip == training.dataset.transforms.hflip (image and masks)")
        both = aug.apply(copy.deepcopy(base), {"hflip": True, "vflip": True, "gains": zero})
        rot = copy.deepcopy(base)
        rot.frames[0].data = rot.frames[0].data.transpose(Image.Transpose.ROTATE_180)
        for o in rot.frames[0].objects:
            o.segment = torch.rot90(o.segment, 2)
        (cc.ok if same(both, rot) else cc.bad)("Sam2CommonAug both flips == 180 degree rotation (image and masks)")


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
        f = ds[0].frames[0]
        samples.append({"image": sc.unnormalize(f.data, norm.mean, norm.std),
                        "masks": [o.segment.bool().numpy() for o in f.objects],
                        "note": f"{ctx.run_id} draw {i}: {len(f.objects)} sampled objects"})
    cc.dump_samples(ctx, samples)


def train(ctx, name: str) -> None:
    ids = sc.gpus(ctx)
    log = ctx.dir / "logs" / "train.log"
    cc.step(f"train {ctx.run_id} on GPUs {','.join(ids)}; progress: grep -a 'Train Epoch' "
            f"{ctx.train_dir}/logs/log.txt | tail -1")
    rc = cc.run_cmd([sys.executable, "training/train.py", "-c", f"configs/sam2.1_training/{name}",
                     "--use-cluster", "0", "--num-gpus", str(len(ids))], log=log, env=sc.train_env(), cwd=REPO)
    if rc:
        cc.stop(f"training failed with exit {rc}; see {log}")


def finish(ctx, cfg_path: Path) -> None:
    ckpt = ctx.train_dir / "checkpoints" / "checkpoint.pt"
    info = sc.checkpoint_info(ckpt)
    epochs = 1 if ctx.mode == "smoke" else EPOCHS
    if info["epoch"] != epochs:
        cc.stop(f"{ckpt} is from epoch {info['epoch']}, not {epochs}")
    if ctx.mode == "full" and (info["steps"] or {}).get("train") != TRAIN_STEPS:
        cc.stop(f"{ckpt} took {info['steps']} steps, the paper {TRAIN_STEPS}: no DONE; TRAINED stays for you to decide")
    cc.finish_training(ctx, ckpt, SELECTION, extra_files=[cfg_path], checkpoint=info)


def box_source(run_id: str, system: str) -> tuple[str, str | None]:
    if system == f"GTbox-{run_id}":
        return "gt", None
    if system == f"GDINO-{run_id}":
        return "gdino", None
    gid = system[: -len(run_id) - 1] if system.endswith(f"-{run_id}") else ""
    if BY_ID.get(gid, {}).get("component") != "GDINO":
        raise ValueError(f"cannot route {system} for {run_id}")
    return "gdino", gid


def gdino_dir(ctx, gid: str | None) -> Path | None:
    if gid is None:
        return PAPER_GDINO
    done = (SMOKE_DIR if ctx.mode == "smoke" else RUNS_DIR) / gid / "DONE"
    return Path(json.load(open(done))["weights"]) if done.exists() else None


def gdino_sha(d: Path) -> str | None:
    for n in ("model.safetensors", "pytorch_model.bin"):
        if (d / n).exists():
            return cc.sha256_file(d / n)
    return None


def infer_cmd(ctx, system: str, src: str, gdir: Path | None, ckpt: Path, ds: str) -> list:
    cmd = [sys.executable, SCRIPTS / "infer_sam21.py", "--model-id", system, "--box-source", src,
           "--sam2-repo", REPO, "--sam2-checkpoint", ckpt, "--image-dir", ctx.image_dir(ds),
           "--coco-json", ctx.dataset_json(ds), "--out-json", ctx.pred_json(system, ds), "--device", "cuda:0",
           "--overwrite", *sc.paper_args(PAPER_SYSTEM[src], ds, FLAGS[src])]
    return cmd + (["--gdino-dir", gdir] if src == "gdino" else [])


def predict(ctx) -> None:
    done = cc.done_info(ctx)
    ckpt, sha = Path(done["weights"]), done["weights_sha256"]
    ids = sc.gpus(ctx)
    routes = {}
    for s in ctx.run["systems"]:
        src, gid = box_source(ctx.run_id, s)
        gdir = gdino_dir(ctx, gid) if src == "gdino" else None
        if src == "gdino" and gdir is None:
            cc.bad(f"{s}: {gid} has no DONE, so {s} is not predicted (it never falls back to the paper detector)")
            continue
        routes[s] = (src, gid, gdir)
        (ctx.pred_root / s).mkdir(parents=True, exist_ok=True)
    lanes = [[(infer_cmd(ctx, s, src, gdir, ckpt, ds), f"{s}/{ds}") for ds in lane
              for s, (src, _, gdir) in routes.items() if sc.pending(ctx, s, ds, SHA_KEY, sha)]
             for lane in sc.split(ctx.datasets)]
    cc.step(f"predict {sum(map(len, lanes))} files with {ckpt.name} {sha[:12]} on GPUs {','.join(ids)}")
    for f in sc.run_lanes(lanes, ids, ctx.dir / "logs"):
        cc.bad(f)
    counts = {s: 0 for s in ctx.run["systems"]}
    for s, (src, gid, gdir) in routes.items():
        keys = tuple(FLAGS[src]) + sc.CHECKED_TOO + (("gdino_sha256",) if src == "gdino" and gid is None else ())
        counts[s] = cc.check_prediction_files(ctx, s, SHA_KEY, sha, sc.export_keys(ctx, keys), PAPER_SYSTEM[src])
        if gid:
            check_detector(ctx, s, gdir)
    cc.finish_inference(ctx, counts)


def check_detector(ctx, system: str, gdir: Path) -> None:
    want = gdino_sha(gdir)
    if want is None:
        cc.bad(f"{system}: no model.safetensors or pytorch_model.bin in {gdir}")
        return
    for ds in ctx.datasets:
        mj = ctx.pred_json(system, ds).with_name(f"{ds}_meta.json")
        got = json.load(open(mj)).get("gdino_sha256") if mj.exists() else None
        if got != want:
            cc.bad(f"{system}/{ds}: gdino_sha256 {str(got)[:12]} is not the G-DINO run's {want[:12]}")


def check_files(ctx) -> None:
    for m in MODULES + ("iopath", "fvcore", "tensordict", "pycocotools"):
        try:
            importlib.import_module(m)
        except Exception as e:
            cc.bad(f"cannot import {m}: {type(e).__name__}: {e}")
    for m, want in (("sam2", REPO / "sam2"), ("training", REPO / "training")):
        mod = importlib.import_module(m)
        (cc.ok if sc.same_dir(mod.__file__, want) else cc.bad)(f"{m} imports from {Path(mod.__file__).parent}")
    lines = PAPER_CFG.read_text().splitlines()
    data = {k: Path(sc.value(lines, f"dataset.{k}")) for k in ("img_folder", "gt_folder", "file_list_txt")}
    n = (len(list(data["img_folder"].glob("*.jpg"))), len(list(data["gt_folder"].glob("*.json"))),
         len([l for l in data["file_list_txt"].read_text().splitlines() if l.strip()]))
    (cc.ok if n == (TRAIN_IMAGES,) * 3 else cc.bad)(f"training images / annotations / list entries: {n}")
    for ds, want in (("IS-Train", TRAIN_IMAGES), ("IS-Valid", VALID_IMAGES)):
        got = len(json.load(open(ctx.dataset_json(ds)))["images"])
        (cc.ok if got == want else cc.bad)(f"{ds} ground truth has {got} images (expected {want})")
    missing = [ds for ds in DATASETS if not (ctx.dataset_json(ds).exists() and ctx.image_dir(ds).is_dir())]
    (cc.bad if missing else cc.ok)(f"{len(DATASETS) - len(missing)}/{len(DATASETS)} datasets present"
                                   + (f"; missing {missing}" if missing else ""))
    base = Path(sc.value(lines, "trainer.checkpoint.model_weight_initializer.state_dict.checkpoint_path"))
    (cc.ok if base.is_file() else cc.bad)(f"base checkpoint {base}"
                                          + (f" sha256 {cc.sha256_file(base)[:12]}" if base.is_file() else " missing"))
    sha = cc.sha256_file(PAPER_CKPT) if PAPER_CKPT.is_file() else None
    (cc.ok if sha == PAPER_CKPT_SHA256 else cc.bad)(f"paper {PAPER_CKPT.name} sha256 {str(sha)[:12]}")
    if sha:
        info = sc.checkpoint_info(PAPER_CKPT)
        (cc.ok if info["epoch"] == EPOCHS and (info["steps"] or {}).get("train") == TRAIN_STEPS else cc.bad)(
            f"paper {PAPER_CKPT.name}: epoch {info['epoch']}, steps {info['steps']}, {info['time_elapsed_h']} h")
    ref = cc.paper_meta("GDINO-SAM2.1", "IS-Test").get("gdino_sha256")
    got = gdino_sha(PAPER_GDINO)
    (cc.ok if got and got == ref else cc.bad)(f"paper detector {PAPER_GDINO} sha256 {str(got)[:12]} "
                                              f"(paper predictions: {str(ref)[:12]})")
    for src, system in PAPER_SYSTEM.items():
        sc.check_paper_settings(system, FLAGS[src], DATASETS)
    model_cfg = cc.paper_meta(PAPER_SYSTEM["gt"], "IS-Test").get("sam2_config", "<no paper meta>")
    for p in (SCRIPTS / "infer_sam21.py", REPO / "sam2" / model_cfg):
        (cc.ok if p.is_file() else cc.bad)(f"{p}")
    for s in ctx.run["systems"]:
        src, gid = box_source(ctx.run_id, s)
        if gid:
            d = gdino_dir(ctx, gid)
            cc.info(f"{s}: detector {d}" if d else f"{s}: {gid} has no DONE yet; the job will refuse this system "
                                                   f"until it has (no fallback to the paper detector)")
    if ctx.recipe == "paper":
        others = {PAPER["trainer.seed_value"]} | {r["seed"] for r in RUNS if r["component"] == COMPONENT
                                                   and r["recipe"] == "paper"}
        others |= {int(m.group(1)) for r in EXISTING_RUNS if (m := re.fullmatch(rf"{re.escape(COMPONENT)}-s(\d+)", r))}
        (cc.bad if sc.seed_overlap(ctx.seed, others, EPOCHS, PAPER["launcher.gpus_per_node"]) else cc.ok)(
            f"seed {ctx.seed} shares no random stream with seeds {sorted(others - {ctx.seed})}")


def check(ctx) -> None:
    cc.step(f"--check {ctx.run_id}: {ctx.recipe}, seed {ctx.seed} -> {', '.join(ctx.run['systems'])}")
    cc.info(f"augmentation: {ctx.aug}")
    check_files(ctx)
    sc.check_state(ctx)
    _, _, cfg, _ = prepare(ctx)
    sc.check_train_import(REPO)
    if ctx.recipe != "paper":
        check_on_image(ctx, cfg)


def main() -> int:
    args = cc.parse_args("SAM 2.1 fine-tune (README.md)")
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
