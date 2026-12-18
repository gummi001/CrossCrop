"""Precision at mask IoU 0.30, 0.50 and 0.70 with Hungarian matching."""
from __future__ import annotations


import numpy as np

import config
import matching

IOUS = [0.30, 0.50, 0.70]


def frozen_thresholds() -> dict:
    return dict(config.thresholds())


def counts(model: str, split: str, tau: float) -> dict:
    entries = matching.prepare_split(model, split, iou_kind="mask", min_score=tau)
    out = {t: [0, 0, 0] for t in IOUS}
    for entry in entries:
        keep = np.flatnonzero(entry["scores"] >= tau)
        n_gt = entry["n_gt"]
        for t in IOUS:
            if keep.size == 0:
                out[t][2] += n_gt
                continue
            tp = len(matching.hungarian_match(entry["iou"][keep], t))
            out[t][0] += tp
            out[t][1] += keep.size - tp
            out[t][2] += n_gt - tp
    return out
