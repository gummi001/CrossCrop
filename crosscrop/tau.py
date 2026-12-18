"""The IS-Valid threshold rule: best mask F1 (greedy matching at mask IoU 0.50) on a 0.01-0.99 grid, ties to the lower threshold."""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

import config
import matching

GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)


def mask_entries(gt_file, pred_file):
    gt, preds = json.load(open(gt_file)), json.load(open(pred_file))
    frames = {im["id"]: (im["height"], im["width"]) for im in gt["images"]}
    g_by, p_by = defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        if a["image_id"] in frames and a.get("area", 0) > 0 and a.get("segmentation"):
            g_by[a["image_id"]].append(a)
    for p in preds:
        if p["image_id"] in frames and p.get("segmentation"):
            p_by[p["image_id"]].append(p)
    out = []
    for iid, (h, w) in frames.items():
        dts = sorted(p_by.get(iid, []), key=lambda p: -p["score"])
        out.append({"n_gt": len(g_by.get(iid, [])),
                    "scores": np.asarray([p["score"] for p in dts], float),
                    "iou": matching.mask_iou_matrix([matching.to_rle(p["segmentation"], h, w) for p in dts],
                                                    [matching.to_rle(a["segmentation"], h, w) for a in g_by.get(iid, [])])})
    return out


def select_tau(pred_file):
    entries = mask_entries(config.gt_path("IS-Valid"), pred_file)
    best, best_f1 = None, -1.0
    for tau in GRID:
        tp, fp, fn = matching.counts_at_threshold(entries, tau, 0.50)
        f1 = matching.precision_recall_f1(tp, fp, fn)[2]
        if f1 > best_f1 + 1e-12:
            best, best_f1 = float(tau), f1
    return best, best_f1
