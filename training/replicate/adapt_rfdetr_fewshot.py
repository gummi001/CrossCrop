from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
INFER = SCRIPTS / "infer_rfdetr_seg.py"
SPLITS = HERE / "rfdetr_adapt_splits.json"
MODEL_CLASS, PAPER_CLASS, RESOLUTION = "RFDETRSegXLarge", "RFDETRSegPreview", 1008
BASE_ID = "RF-DETR-Seg-xl"
ARMS = {"dec": True, "full": False}


def model_id(arm, dataset, k, draw):
    return f"RF-DETR-Seg-adapt-{arm}-{dataset}-k{k}-r{draw}"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rfdetr_info():
    from importlib import metadata
    import rfdetr
    import torch
    path = Path(rfdetr.__file__).resolve().parent
    try:
        version = metadata.version("rfdetr")
    except metadata.PackageNotFoundError:
        version = None
    try:
        commit = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        commit = None
    return {"rfdetr_version": version, "rfdetr_path": str(path),
            "rfdetr_commit": commit or None, "torch_version": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def build(checkpoint, cls=MODEL_CLASS, **kwargs):
    import rfdetr
    return getattr(rfdetr, cls)(pretrain_weights=str(checkpoint), resolution=RESOLUTION, **kwargs)


def key_audit(model, checkpoint):
    import torch
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    weights = ckpt.get("model") or {k[6:]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
    state = model.model.model.state_dict()
    missing = sorted(set(state) - set(weights))
    unused = sorted(set(weights) - set(state))
    reshaped = sorted(k for k in set(state) & set(weights) if tuple(state[k].shape) != tuple(weights[k].shape))
    return missing, unused, reshaped


def manifest():
    return json.load(open(SPLITS))["targets"]


def stage(coco, names, image_dir, split_dir):
    keep = {im["id"] for im in coco["images"] if Path(im["file_name"]).name in names}
    if len(keep) != len(names):
        raise SystemExit(f"{len(names) - len(keep)} manifest images not in the annotations, e.g. "
                         f"{sorted(names - {Path(im['file_name']).name for im in coco['images']})[:3]}")
    shutil.rmtree(split_dir, ignore_errors=True)
    split_dir.mkdir(parents=True)
    images = []
    for im in coco["images"]:
        if im["id"] in keep:
            name = Path(im["file_name"]).name
            if not (image_dir / name).exists():
                raise SystemExit(f"missing image {image_dir / name}")
            (split_dir / name).symlink_to(image_dir / name)
            images.append({**im, "file_name": name})
    anns = [a for a in coco["annotations"] if a["image_id"] in keep and a.get("area", 0) > 0 and a.get("segmentation")]
    cats =[{"id": c["id"], "name": c["name"], "supercategory": "none"} for c in coco["categories"]]
    json.dump({"images": images, "annotations": anns, "categories": cats}, open(split_dir / "_annotations.coco.json", "w"))
    return images, anns


def infer(args, checkpoint, dataset, out, mid):
    ds_dir = Path(args.root) / "datasets" / dataset
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(INFER), "--model-id", mid, "--checkpoint", str(checkpoint),
                    "--model-class", MODEL_CLASS, "--resolution", str(RESOLUTION),
                    "--image-dir", str(ds_dir / "images"), "--coco-json", str(ds_dir / args.gt_filename),
                    "--out-json", str(out), "--score-threshold", str(args.score_threshold),
                    "--max-det", str(args.max_det), "--device", args.device], check=True, stdin=subprocess.DEVNULL)


def train(args, data_dir, out_dir):
    import torch
    shutil.rmtree(out_dir, ignore_errors=True)
    model = build(args.init_weights, num_classes=1, freeze_encoder=ARMS[args.arm])
    start = time.time()
    model.train(dataset_dir=str(data_dir), output_dir=str(out_dir), device="cuda",
                epochs=args.epochs, lr_drop=args.lr_drop, batch_size=args.batch,
                grad_accum_steps=args.grad_accum, lr=args.lr, lr_encoder=args.lr_encoder,
                eval_interval=args.epochs, checkpoint_interval=args.epochs,
                seed=args.seed + args.draw, num_workers=args.workers, tensorboard=False, run_test=False)
    elapsed = time.time() - start
    del model
    gc.collect(); torch.cuda.empty_cache()
    for name in ("checkpoint_best_total.pth", "checkpoint_best_regular.pth", "checkpoint_best_ema.pth"):
        if (out_dir / name).exists():
            return out_dir / name, elapsed
    raise SystemExit(f"rfdetr wrote no best checkpoint in {out_dir}")


def run(args) -> int:
    root = Path(args.root)
    ds_dir = root / "datasets" / args.dataset
    draw = manifest()[args.dataset]["k"][str(args.k)]["draws"][args.draw]
    mid = model_id(args.arm, args.dataset, args.k, args.draw)
    out = root / "predictions" / mid / f"{args.dataset}.json"
    if out.exists() and out.stat().st_size > 0:
        print(f"skip {mid}: {out} exists")
        return 0
    work = root / "rfdetr_adapt" / args.dataset / f"k{args.k}-r{args.draw}-{args.arm}"
    coco = json.load(open(ds_dir / args.gt_filename))
    names = set(draw["train"])
    images, anns = stage(coco, names, ds_dir / "images", work / "data" / "train")
    stage(coco, names, ds_dir / "images", work / "data" / "valid")
    ids_match = sorted(im["id"] for im in images) == sorted(draw["train_ids"])
    effective = args.batch * args.grad_accum
    per_epoch = effective * 5 if len(images) < effective * 5 else math.ceil(len(images) / effective) * effective
    steps = args.epochs * per_epoch // effective
    print(f"{mid}: {len(images)} images, {len(anns)} stomata (manifest {draw['train_instances']}), "
          f"held-out repeat {draw['heldout_repeat']}, ids match manifest: {ids_match}; "
          f"{args.epochs} epochs x {per_epoch} samples = {steps} optimizer steps", flush=True)
    if args.dry_run:
        return 0

    checkpoint, t_train = train(args, work / "data", work / "train")
    start = time.time()
    infer(args, checkpoint, args.dataset, out, mid)
    t_infer = time.time() - start
    meta = {"model_id": mid, "dataset": args.dataset, "k": args.k, "draw": args.draw,
            "heldout_repeat": draw["heldout_repeat"], "arm": args.arm, "freeze_encoder": ARMS[args.arm],
            "train_images": sorted(names), "n_train_images": len(images), "n_train_instances": len(anns),
            "ids_match_manifest": ids_match, "model_class": MODEL_CLASS, "resolution": RESOLUTION,
            "epochs": args.epochs, "lr_drop": args.lr_drop, "batch": args.batch, "grad_accum": args.grad_accum,
            "samples_per_epoch": per_epoch, "optimizer_steps": steps, "lr": args.lr, "lr_encoder": args.lr_encoder,
            "seed": args.seed + args.draw, "init_weights": args.init_weights, "init_sha256": sha256(args.init_weights),
            "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
            "train_seconds": t_train, "infer_seconds": t_infer, **rfdetr_info()}
    json.dump(meta, open(out.with_name(f"{args.dataset}_adapt_meta.json"), "w"), indent=2)
    if not args.keep_checkpoints:
        for f in (work / "train").glob("*"):
            if f.suffix == ".ckpt" or (f.name.startswith("checkpoint_best") and f != checkpoint):
                f.unlink()
    print(f"{mid}: train {t_train / 60:.1f} min, infer {t_infer / 60:.1f} min -> {out}", flush=True)
    return 0


def baseline(args) -> int:
    for dataset in args.baseline:
        out = Path(args.root) / "predictions" / BASE_ID / f"{dataset}.json"
        if out.exists() and out.stat().st_size > 0:
            print(f"skip {BASE_ID}/{dataset}: exists")
            continue
        infer(args, args.init_weights, dataset, out, BASE_ID)
    return 0


def check(args) -> int:
    import torch
    bad = 0

    def say(good, text):
        nonlocal bad
        bad += not good
        print(f"  {'ok  ' if good else 'FAIL'}  {text}", flush=True)

    print("== environment")
    info = rfdetr_info()
    for key, value in info.items():
        print(f"  info  {key}: {value}")
    say(torch.cuda.is_available(), f"CUDA available ({torch.cuda.device_count()} GPU(s))")
    try:
        import pytorch_lightning
        say(True, "pytorch_lightning importable (rfdetr[train])")
    except ImportError:
        say(False, "pytorch_lightning missing: pip install 'rfdetr[train]'")
    say(INFER.exists(), f"archive inference script {INFER}")
    say(Path(args.init_weights).exists(), f"paper checkpoint {args.init_weights}")

    print("== checkpoint against architecture")
    missing, unused, reshaped = key_audit(build(args.init_weights, num_classes=1), args.init_weights)
    say(not (missing or unused or reshaped),
        f"{MODEL_CLASS}: {len(missing)} missing, {len(unused)} unused, {len(reshaped)} reshaped keys")
    missing, unused, reshaped = key_audit(build(args.init_weights, cls=PAPER_CLASS), args.init_weights)
    print(f"  info  {PAPER_CLASS} (paper inference): {len(missing)} missing, {len(unused)} unused "
          f"(e.g. {unused[:2]}), {len(reshaped)} reshaped keys")

    print("== manifest and datasets")
    for dataset, entry in manifest().items():
        ds_dir = Path(args.root) / "datasets" / dataset
        gt = ds_dir / args.gt_filename
        if not gt.exists():
            say(False, f"{dataset}: {gt} missing")
            continue
        coco = json.load(open(gt))
        names = {Path(im["file_name"]).name: im["id"] for im in coco["images"]}
        on_disk = sum((ds_dir / "images" / n).exists() for n in names)
        say(on_disk == len(names), f"{dataset}: {on_disk}/{len(names)} images on disk")
        for k, block in entry["k"].items():
            draws = block["draws"]
            found = all(n in names for d in draws for n in d["train"])
            same = all(names.get(n) == i for d in draws for n, i in zip(d["train"], d["train_ids"]))
            say(found and same, f"{dataset} k={k}: {len(draws)} draws, names found {found}, ids match {same}")
    print("CHECK OK" if not bad else f"CHECK FAILED ({bad})")
    return 1 if bad else 0


def main() -> int:
    root = os.environ.get("CROSSCROP_ROOT", "<CLUSTER>/CrossCrop")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset")
    ap.add_argument("--k", type=int)
    ap.add_argument("--draw", type=int)
    ap.add_argument("--arm", choices=sorted(ARMS))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--baseline", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--root", default=root)
    ap.add_argument("--gt-filename", default=os.environ.get("CROSSCROP_GT_FILENAME", "_annotations.coco.checked.json"))
    ap.add_argument("--init-weights", default=f"{root}/model_weights/RF-DETR-Seg/RF-DETR-Seg.pth")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr-drop", type=int, default=45)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-encoder", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--score-threshold", type=float, default=0.001)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--keep-checkpoints", action="store_true")
    args = ap.parse_args()
    if args.check:
        return check(args)
    if args.baseline:
        return baseline(args)
    if None in (args.dataset, args.k, args.draw, args.arm):
        ap.error("--dataset, --k, --draw and --arm are required for an adaptation run")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
