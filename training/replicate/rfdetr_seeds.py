from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adapt_rfdetr_fewshot as adapt

ROOT = Path(os.environ.get("CROSSCROP_ROOT", "<CLUSTER>/CrossCrop"))
OUTPUTS = Path("<CLUSTER>/rfdetr_outputs")
PAPER_OUT = OUTPUTS / "rfdetr_seg_xlarge_corn_1008_150ep"
PAPER_PTH = ROOT / "model_weights" / "RF-DETR-Seg" / "RF-DETR-Seg.pth"
CONFIG = HERE / "training_config_rfdetr_seg_xlarge_corn_1008_150ep.json"
PLAN = HERE / "rfdetr_seed_plan.json"
DATASETS = ["IS-Train", "IS-Valid", "IS-Test", "T-ICSHB", "T-ICLSB", "T-DCSTW", "T-DFDW400", "T-ICSHP", "T-DSSB400",
            "T-DFDW200"]
CHANGED = {"seed", "output_dir", "resume"}
CANDIDATES = ["checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth", "checkpoint.pth",
              "last.ckpt"]


def paper_config():
    c = json.load(open(CONFIG))
    return c["train_config"], c["model_config"]


def weights(path):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck.get("model") or {k[6:]: v for k, v in ck["state_dict"].items() if k.startswith("model.")}


def same_weights(a, b):
    import torch
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def paper_dirs():
    found = [PAPER_OUT] if PAPER_OUT.is_dir() else []
    for root in (Path("<CLUSTER>"), Path("<CLUSTER>")):
        for dirpath, dirnames, _ in os.walk(root):
            depth = len(Path(dirpath).relative_to(root).parts)
            if depth >= 3 or "CrossCrop" in Path(dirpath).parts:
                dirnames[:] = []
                continue
            for d in dirnames:
                p = Path(dirpath) / d
                if PAPER_OUT.name in d and not d.endswith(("_s1", "_s2")) and p != PAPER_OUT:
                    found.append(p)
    return found


def seed_all(seed):
    import numpy as np
    import torch
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build(model_cfg, **kw):
    import rfdetr
    return rfdetr.RFDETRSegXLarge(pretrain_weights=model_cfg["pretrain_weights"], resolution=model_cfg["resolution"],
                                  num_classes=model_cfg["num_classes"], **kw)


def check(chosen: str | None) -> int:
    bad = 0

    def say(good, text):
        nonlocal bad
        bad += not good
        print(f"  {'ok  ' if good else 'FAIL'}  {text}", flush=True)

    import torch
    train_cfg, model_cfg = paper_config()
    print("== environment")
    for k, v in adapt.rfdetr_info().items():
        print(f"  info  {k}: {v}")
    print(f"  info  the paper run used PyTorch 2.11.0+cu126; here {torch.__version__}")
    pre = Path(model_cfg["pretrain_weights"])
    say(pre.is_file(), f"original pretrained weights {pre}" + (f" sha256 {adapt.sha256(pre)[:12]}" if pre.is_file() else ""))
    data = Path(train_cfg["dataset_dir"])
    for split, n in (("train", 147), ("valid", 18)):
        gt = data / split / "_annotations.coco.json"
        got = len(json.load(open(gt))["images"]) if gt.is_file() else None
        say(got == n, f"{gt}: {got} images (paper {n})")

    print("== the paper's own run")
    ck = torch.load(PAPER_PTH, map_location="cpu", weights_only=False)
    print(f"  info  {PAPER_PTH} sha256 {adapt.sha256(PAPER_PTH)[:12]}, keys {sorted(ck)}")
    for k in sorted(ck):
        if k not in ("model", "state_dict", "optimizer", "lr_scheduler", "ema", "args"):
            print(f"  info    {k}: {str(ck[k])[:160]}")
    a = ck.get("args")
    a = vars(a) if hasattr(a, "__dict__") else (a if isinstance(a, dict) else {})
    print("  info    args: " + ", ".join(f"{k}={a[k]}" for k in ("output_dir", "epochs", "start_epoch", "use_ema", "seed",
                                                                  "resume", "eval_interval") if k in a))
    target = weights(PAPER_PTH)
    kept, where = [], None
    for d in paper_dirs():
        files = sorted(d.glob("*"))
        print(f"  info  {d}: {len(files)} files")
        for f in files:
            print(f"  info    {f.name:40s} {f.stat().st_size / 2**20:9.1f} MB  "
                  f"{time.strftime('%F %T', time.localtime(f.stat().st_mtime))}")
        kept = [n for n in CANDIDATES if (d / n).is_file() and same_weights(weights(d / n), target)]
        if kept:
            where = d
            break
    import rfdetr
    src = Path(rfdetr.__file__).resolve().parent
    hits = [f"{p.relative_to(src)}:{i}: {line.strip()}" for p in sorted(src.rglob("*.py"))
            for i, line in enumerate(open(p, errors="ignore"), 1) if "best_total" in line]
    print("  info  where this rfdetr writes best_total:\n" + "\n".join(f"  info    {h[:150]}" for h in hits[:10]))
    old = json.load(open(PLAN)).get("selected") if PLAN.is_file() else None
    if kept:
        selection, verified = kept[0], True
        say(True, f"{PAPER_PTH.name} holds the weights of {where}/{kept} (selection rule)")
    elif chosen or old:
        selection, verified = chosen or old, False
        print(f"  WARN  paper output not found; selection {selection} chosen by hand, not verified against the weights")
    else:
        selection, verified = None, False
        say(False, "paper output not found and no --selection given")

    print("== recipe as this rfdetr reads it")
    seed_all(0)
    model = build(model_cfg, device="cuda" if torch.cuda.is_available() else "cpu")
    got = model.model_config.model_dump() if hasattr(model, "model_config") else {}
    diff = {k: (v, got.get(k)) for k, v in model_cfg.items()
            if k not in ("pretrain_weights", "device", "model_name") and got.get(k) != v}
    say(not diff, f"model config equals the paper's (patch {got.get('patch_size')}, resolution {got.get('resolution')})"
        + (f"; differs: {diff}" if diff else ""))
    kwargs = {k: v for k, v in train_cfg.items() if k not in CHANGED}
    if hasattr(model, "get_train_config"):
        cfg = model.get_train_config(output_dir="/tmp/rfdetr_check", seed=1, **kwargs).model_dump()
        ignored = sorted(set(kwargs) - set(cfg))
        changed = {k: (v, cfg[k]) for k, v in kwargs.items() if k in cfg and cfg[k] != v}
        say(not ignored and not changed, f"train config: {len(kwargs)} paper keys, ignored {ignored}, altered {changed}")
    else:
        say(False, "this rfdetr has no get_train_config; cannot confirm the recipe")
    missing, unused, reshaped = adapt.key_audit(model, PAPER_PTH)
    say(not (missing or unused or reshaped), f"paper checkpoint on this architecture: {len(missing)} missing, "
        f"{len(unused)} unused, {len(reshaped)} reshaped keys")
    if not bad:
        json.dump({"selected": selection, "selection_verified": verified, "paper_dir": str(where) if where else None,
                   **adapt.rfdetr_info()}, open(PLAN, "w"), indent=1)
        print(f"wrote {PLAN}")
    print("CHECK OK" if not bad else f"CHECK FAILED ({bad})")
    return 1 if bad else 0


def run(seed: int) -> int:
    import torch
    plan = json.load(open(PLAN))
    train_cfg, model_cfg = paper_config()
    out_dir = OUTPUTS / f"{PAPER_OUT.name}_s{seed}"
    mid = f"RF-DETR-Seg-xl-s{seed}"
    own = out_dir / "last.ckpt"
    resumed = own.is_file()
    kwargs = {k: v for k, v in train_cfg.items() if k not in CHANGED}
    kwargs.update(output_dir=str(out_dir), seed=seed, **({"resume": str(own)} if resumed else {}))
    print(f"{mid}: {'resuming its own ' + str(own) if resumed else 'fresh run'}; selection {plan['selected']}", flush=True)
    seed_all(seed)
    model = build(model_cfg)
    start = time.time()
    model.train(**kwargs)
    train_s = time.time() - start
    del model
    torch.cuda.empty_cache()

    ckpt = out_dir / plan["selected"]
    if not ckpt.is_file():
        raise SystemExit(f"{ckpt} missing: the paper's selection rule has no file in this run")
    kept_w = weights(ckpt)
    best = {n: adapt.sha256(out_dir / n) for n in CANDIDATES if (out_dir / n).is_file()}
    winner = [n for n in ("checkpoint_best_ema.pth", "checkpoint_best_regular.pth")
              if (out_dir / n).is_file() and same_weights(weights(out_dir / n), kept_w)]
    step = torch.load(ckpt, map_location="cpu", weights_only=False).get("global_step")
    dst = ROOT / "model_weights" / mid / "RF-DETR-Seg.pth"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ckpt, dst)
    missing, unused, reshaped = adapt.key_audit(adapt.build(dst, num_classes=1), dst)
    if missing or unused or reshaped:
        raise SystemExit(f"{dst}: {len(missing)} missing, {len(unused)} unused, {len(reshaped)} reshaped keys")

    ns = argparse.Namespace(root=str(ROOT), gt_filename=os.environ.get("CROSSCROP_GT_FILENAME", "_annotations.coco.checked.json"),
                            score_threshold=0.001, max_det=300, device="cuda:0")
    start = time.time()
    for ds in DATASETS:
        adapt.infer(ns, dst, ds, ROOT / "predictions" / mid / f"{ds}.json", mid)
    meta = {"model_id": mid, "seed": seed, "resumed_own_last_ckpt": resumed, "train_seconds": train_s,
            "infer_seconds": time.time() - start, "selected": plan["selected"],
            "selection_verified": plan.get("selection_verified"), "kept_global_step": step,
            "kept_equals": winner, "best_files_sha256": best, "checkpoint": str(dst),
            "checkpoint_sha256": adapt.sha256(dst), "pretrain_weights": model_cfg["pretrain_weights"],
            "pretrain_sha256": adapt.sha256(model_cfg["pretrain_weights"]), "output_dir": str(out_dir),
            "paper_config": str(CONFIG), "changed_from_paper": sorted(CHANGED), "model_class": adapt.MODEL_CLASS,
            "resolution": adapt.RESOLUTION, **adapt.rfdetr_info()}
    json.dump(meta, open(ROOT / "predictions" / mid / "seed_run_meta.json", "w"), indent=2)
    print(f"{mid}: train {train_s / 3600:.2f} h, ten datasets predicted", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--seed", type=int, choices=[1, 2])
    ap.add_argument("--selection", choices=CANDIDATES, help="with --check, when the paper's output dir is gone")
    a = ap.parse_args()
    if a.check:
        return check(a.selection)
    if a.seed is None:
        ap.error("--check or --seed")
    return run(a.seed)


if __name__ == "__main__":
    raise SystemExit(main())
