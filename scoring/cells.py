"""Score one (system, dataset) cell: COCO AP, box coverage, deployment area R2, MdAPE and bias, precision and the IS-Valid threshold."""
from __future__ import annotations

import contextlib
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from sources import config

import matching
import coco_ap as s1
import coverage as s2
import deployment as s3
import precision as s5
import deployment_iou70 as s6
import tau as tau_rule


HYBRID = re.compile(r"Zea_mays_([^_]+)")
PLANT = re.compile(r"_plant(\d+)_")
UNIT_LEVELS = ("plant", "hybrid")
UNIT_R2 = {config.FIELD_SPLIT: ("plant", "hybrid")}
REPLICATES = config.BOOTSTRAP_REPLICATES

LIB = Path(config.__file__).resolve().parent
REUSED = [LIB / f for f in ("config.py", "matching.py", "coco_ap.py", "coverage.py", "deployment.py",
                            "precision.py", "deployment_iou70.py", "tau.py")] + [Path(__file__)]
CODE = hashlib.sha256(b"".join(p.read_bytes() for p in REUSED)).hexdigest()
_PAPER_GT = config.gt_path


def gt_file(dataset: str) -> Path:
    return _PAPER_GT(dataset)


def max_det(dataset: str) -> int:
    return config.maxdets(dataset)


@contextlib.contextmanager
def bound(system: str, dataset: str, pred_file: Path, gt: Path):
    saved = config.pred_path, config.gt_path, matching.prepare_split
    memo = {}

    def pred_path(m, s):
        if (m, s) != (system, dataset):
            raise RuntimeError(f"unbound prediction request {m}/{s}")
        return Path(pred_file)

    def gt_path(s):
        if s != dataset:
            raise RuntimeError(f"unbound reference request {s}")
        return Path(gt)

    def prepare(m, s, iou_kind="mask", min_score=0.0):
        key = (m, s, iou_kind, float(min_score))
        if key not in memo:
            memo[key] = saved[2](m, s, iou_kind=iou_kind, min_score=min_score)
        return memo[key]

    config.pred_path, config.gt_path, matching.prepare_split = pred_path, gt_path, prepare
    try:
        yield
    finally:
        config.pred_path, config.gt_path, matching.prepare_split = saved


def select_tau(is_valid_pred: Path) -> tuple[float, float]:
    if config.gt_path is not _PAPER_GT:
        raise RuntimeError("select_tau called inside bound()")
    return tau_rule.select_tau(Path(is_valid_pred))


def check_inputs(gt: Path, pred_file: Path) -> int:
    g = json.load(open(gt))
    cats = {a["category_id"] for a in g["annotations"] if a.get("area", 0) > 0 and a.get("segmentation")}
    images = {im["id"] for im in g["images"]}
    preds = json.load(open(pred_file))
    other_cat = sum(p.get("category_id") not in cats for p in preds)
    unknown = sum(p["image_id"] not in images for p in preds)
    if len(cats) != 1 or other_cat or unknown:
        raise ValueError(f"{pred_file} vs {gt}: reference categories {sorted(cats)}, {other_cat} predictions in "
                         f"another category, {unknown} on images the reference does not have")
    return len(preds)


def boot_deployment(p: np.ndarray, r: np.ndarray, replicates: int):
    if p.size < 2:
        return np.nan, np.nan
    sample = np.full(replicates, np.nan)
    rng = np.random.default_rng(config.BOOTSTRAP_SEED)
    for b, draw in enumerate(rng.integers(0, p.size, size=(replicates, p.size))):
        sample[b] = s3.metrics(p[draw], r[draw])["mdape"]
    lo, hi = np.nanpercentile(sample, [2.5, 97.5])
    return float(lo), float(hi)


def boot_deployment_iou70(p: np.ndarray, r: np.ndarray, replicates: int):
    if p.size < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(config.BOOTSTRAP_SEED)
    draws = rng.integers(0, p.size, size=(replicates, p.size))
    boot = np.array([100 * np.median(np.abs((p[d] - r[d]) / r[d])) for d in draws])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def field_summary(dataset: str, pairs: list[dict], mean: str = "image-mean") -> tuple[dict, list, list]:
    pairs = [dict(x) for x in pairs]
    for x in pairs:
        h = HYBRID.search(x["file_name"]).group(1)
        x["hybrid"], x["plant"] = h, f"{h}/plant{PLANT.search(x['file_name']).group(1)}"
    measured = [x for x in pairs if x["pred"] is not None]
    row, units, within = {}, [], []
    for level in UNIT_LEVELS:
        g = defaultdict(list)
        for x in measured:
            g[x[level]].append(x)
        if mean == "image-mean":
            ref = np.array([np.mean([x["ref"] for x in v]) for v in g.values()])
            pred = np.array([np.mean([x["pred"] for x in v]) for v in g.values()])
        elif mean == "pooled":
            ref = np.array([sum(x["ref"] * x["n_ref"] for x in v) / sum(x["n_ref"] for x in v) for v in g.values()])
            pred = np.array([sum(x["pred"] * x["n_pred"] for x in v) / sum(x["n_pred"] for x in v)
                             for v in g.values()])
        else:
            raise ValueError(f"unit mean {mean!r}")
        total = len({x[level] for x in pairs})
        row[f"r2_{level}"] = s3.metrics(pred, ref)["r2"] if level in UNIT_R2.get(dataset, ()) else np.nan
        row.update({f"n_{level}s": len(g), f"n_{level}s_total": total, f"n_{level}s_dropped": total - len(g)})
        units += [{"level": level, "unit": k, "n_images": len(v), "ref": float(a), "pred": float(b), "mean": mean}
                  for (k, v), a, b in zip(g.items(), ref, pred)]
    by = defaultdict(list)
    for x in measured:
        by[x["hybrid"]].append(x)
    for h in sorted(by):
        v = by[h]
        within.append({"hybrid": h, "n_measured": len(v),
                       "r2": s3.metrics(np.array([x["pred"] for x in v]), np.array([x["ref"] for x in v]))["r2"]})
    return row, units, within


def score(system: str, dataset: str, pred_file: Path, gt: Path, tau, replicates: int = REPLICATES) -> dict:
    n_pred = check_inputs(gt, pred_file)
    row = {"system": system, "dataset": dataset, "tau": tau, "n_predictions_file": n_pred}
    out = {"row": row, "pairs": []}
    with bound(system, dataset, pred_file, gt):
        coco = s1.load_gt(dataset)
        md = max_det(dataset)
        (ap_m, ap50, ap75, ar_m), n_det = s1.evaluate(coco, system, dataset, "segm", md)
        (ap_b, _, _, _), _ = s1.evaluate(coco, system, dataset, "bbox", md)
        row.update(max_det=md, n_images=len(coco.getImgIds()), n_reference=len(coco.getAnnIds()),
                   n_detections=n_det, AP_m=100 * ap_m, AP50_m=100 * ap50, AP75_m=100 * ap75,
                   AP_b=100 * ap_b, AR_m=100 * ar_m)
        if tau is None or not np.isfinite(tau):
            return out
        prof = s2.profile(system, dataset, tau)
        row.update(G=prof["G"], P=prof["P"], TP_box50=prof["TP"], FP_box50=prof["FP"], FN_box50=prof["FN"],
                   coverage=prof["coverage"], precision_box50=prof["precision"])
        per = s5.counts(system, dataset, tau)
        for t in s5.IOUS:
            tp, fp, fn = per[t]
            tag = int(t * 100)
            row.update({f"TP{tag}": tp, f"FP{tag}": fp, f"FN{tag}": fn,
                        f"Prec{tag}": tp / (tp + fp) if tp + fp else np.nan,
                        f"Rec{tag}": tp / (tp + fn) if tp + fn else np.nan})
        pred, ref, blank = s3.image_means(system, dataset, tau)
        own = sorted(pred)
        p, r = np.array([pred[i] for i in own]), np.array([ref[i] for i in own])
        lo, hi = boot_deployment(p, r, replicates)
        row.update(n_measured=len(own), blanks=blank, **s3.metrics(p, r), mdape_lo=lo, mdape_hi=hi)
        pred70, ref70, blank70 = s6.image_means(system, dataset, tau)
        ids = sorted(pred70)
        p7, r7 = np.array([pred70[i] for i in ids]), np.array([ref70[i] for i in ids])
        lo7, hi7 = boot_deployment_iou70(p7, r7, replicates)
        m7 = s6.metrics(p7, r7)
        row.update(iou70_n_measured=len(ids), iou70_blanks=blank70, iou70_r2=m7["r2"], iou70_mdape=m7["mdape"],
                   iou70_mdape_lo=lo7, iou70_mdape_hi=hi7, iou70_bias=m7["bias"])
        names = {i: coco.imgs[i]["file_name"] for i in coco.getImgIds()}
        counts = {e["image_id"]: (int(e["gt_areas"].size), int((e["scores"] >= tau).sum()))
                  for e in matching.prepare_split(system, dataset, iou_kind="box", min_score=tau)}
    out["pairs"] = [{"image_id": i, "file_name": names[i], "ref": ref[i], "pred": pred.get(i),
                     "n_ref": counts[i][0], "n_pred": counts[i][1]} for i in sorted(ref)]
    return out


def cell_key(pred_sha: str, gt_sha: str, tau, replicates: int) -> str:
    return hashlib.sha256(json.dumps([CODE, pred_sha, gt_sha, tau, replicates]).encode()).hexdigest()


def _cached(task: dict, compute) -> dict:
    cache = Path(task["cache"])
    if cache.is_file():
        hit = json.load(open(cache))
        if hit.get("key") == task["key"]:
            return hit
    out = compute()
    out.update(key=task["key"], system=task["system"], pred=task["pred"], pred_sha256=task["pred_sha"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    json.dump(out, open(tmp, "w"))
    tmp.replace(cache)
    return out


def run(task: dict) -> dict:
    return _cached(task, lambda: dict(score(task["system"], task["dataset"], Path(task["pred"]), Path(task["gt"]),
                                            task["tau"], task["replicates"]), gt=task["gt"], gt_sha256=task["gt_sha"]))


def run_tau(task: dict) -> dict:
    return _cached(task, lambda: dict(zip(("tau", "f1"), select_tau(Path(task["pred"])))))
