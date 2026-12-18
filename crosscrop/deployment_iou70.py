"""Deployment area agreement when only masks that match a reference at IoU 0.70 or more are kept."""
from __future__ import annotations


import numpy as np
from sklearn.metrics import r2_score

import config
import matching

MATCH_IOU = 0.70


def frozen_thresholds() -> dict:
    return dict(config.thresholds())


def image_means(model: str, split: str, tau: float):
    entries = matching.prepare_split(model, split, iou_kind="mask", min_score=tau)
    predicted, reference, blank = {}, {}, 0
    for entry in entries:
        if entry["gt_areas"].size == 0:
            continue
        reference[entry["image_id"]] = float(entry["gt_areas"].mean())
        keep = np.flatnonzero(entry["scores"] >= tau)
        pairs = (matching.hungarian_match(entry["iou"][keep], MATCH_IOU)
                 if keep.size else {})
        if not pairs:
            blank += 1
            continue
        areas = [entry["pred_areas"][keep[i]] for i in pairs]
        predicted[entry["image_id"]] = float(np.mean(areas))
    return predicted, reference, blank


def metrics(pred, ref):
    if pred.size < 2:
        return {k: np.nan for k in ("r2", "mdape", "bias")}
    return {
        "r2": float(r2_score(ref, pred)),
        "mdape": 100 * float(np.median(np.abs((pred - ref) / ref))),
        "bias": 100 * float(np.exp(np.median(np.log(pred / ref))) - 1),
    }
