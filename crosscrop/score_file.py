"""COCO AP and deployment metrics for one prediction file against one reference file."""
from __future__ import annotations

import json
from collections import defaultdict


import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

import matching

BOX_IOU = 0.50
GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)


def coco_ap(gt_path, pred_path, max_det):
    raw = json.load(open(gt_path))
    frames = {im["id"]: (im["width"], im["height"]) for im in raw["images"]}
    raw["annotations"] = [a for a in raw["annotations"] if a.get("area", 0) > 0 and a.get("segmentation")]
    for a in raw["annotations"]:
        w, h = frames[a["image_id"]]
        x, y, bw, bh = a["bbox"]
        a["bbox"] = [max(0, x), max(0, y), min(bw, w - max(0, x)), min(bh, h - max(0, y))]
        a.setdefault("iscrowd", 0)
    if not raw.get("categories"):
        raw["categories"] = [{"id": 1, "name": "stomata", "supercategory": "none"}]
    gt = COCO(); gt.dataset = raw; gt.createIndex()
    cat = sorted({a["category_id"] for a in raw["annotations"]})
    preds = [p for p in json.load(open(pred_path)) if p["image_id"] in frames]
    for p in preds:
        p["category_id"] = cat[0]
    out = {}
    for kind in ("segm", "bbox"):
        if not preds:
            out[kind] = (float("nan"), float("nan"))
            continue
        ev = COCOeval(gt, gt.loadRes(preds), kind)
        ev.params.maxDets = [1, 10, max_det]
        ev.params.catIds = cat
        ev.evaluate(); ev.accumulate()
        prec, rec = ev.eval["precision"], ev.eval["recall"]
        d = ev.params.maxDets.index(max_det)
        mean = lambda v: float(v[v > -1].mean()) if (v > -1).any() else float("nan")
        out[kind] = (100 * mean(prec[:, :, :, 0, d]), 100 * mean(rec[:, :, 0, d]))
    return out


def load_entries(gt_path, pred_path):
    gt = json.load(open(gt_path)); preds = json.load(open(pred_path))
    frames = {im["id"]: (im["height"], im["width"]) for im in gt["images"]}
    g_by, p_by = defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        if a.get("segmentation") and a.get("area", 0) > 0:
            g_by[a["image_id"]].append(a)
    for p in preds:
        if p.get("segmentation"):
            p_by[p["image_id"]].append(p)
    entries = []
    for iid, (h, w) in frames.items():
        gts, dts = g_by.get(iid, []), sorted(p_by.get(iid, []), key=lambda p: -p["score"])
        g_rle = [matching.to_rle(a["segmentation"], h, w) for a in gts]
        d_rle = [matching.to_rle(p["segmentation"], h, w) for p in dts]
        entries.append({
            "n_gt": len(gts),
            "scores": np.array([p["score"] for p in dts], float),
            "iou": matching.box_iou_matrix([p["bbox"] for p in dts], [a["bbox"] for a in gts]),
            "gt_areas": np.array([mask_utils.area(r) for r in g_rle], float),
            "pred_areas": np.array([mask_utils.area(r) for r in d_rle], float),
        })
    return entries


def score_at(entries, tau):
    tp = fp = fn = 0; pm, rm = [], []; blanks = 0
    for e in entries:
        if e["n_gt"] == 0:
            continue
        keep = np.flatnonzero(e["scores"] >= tau)
        if keep.size == 0:
            fn += e["n_gt"]; blanks += 1
            continue
        pairs = matching.hungarian_match(e["iou"][keep], BOX_IOU)
        tp += len(pairs); fp += keep.size - len(pairs); fn += e["n_gt"] - len(pairs)
        pm.append(e["pred_areas"][keep].mean()); rm.append(e["gt_areas"].mean())
    pm, rm = np.array(pm), np.array(rm)
    cov = tp / max(tp + fn, 1); prec = tp / max(tp + fp, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    if pm.size < 2:
        return dict(tau=tau, coverage=cov, precision=prec, f1=f1, n=int(pm.size), blanks=blanks,
                    r2=np.nan, mdape=np.nan, bias=np.nan)
    return dict(tau=tau, coverage=cov, precision=prec, f1=f1, n=int(pm.size), blanks=blanks,
                r2=1 - ((pm - rm) ** 2).sum() / ((rm - rm.mean()) ** 2).sum(),
                mdape=100 * np.median(np.abs(pm - rm) / rm),
                bias=100 * (np.exp(np.median(np.log(pm / rm))) - 1))
