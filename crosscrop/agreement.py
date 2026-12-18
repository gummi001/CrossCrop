"""Per-image predicted and reference mean stomatal area for every system and dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
import matching

def frozen_thresholds() -> dict:
    return dict(config.thresholds())


def collect() -> pd.DataFrame:
    taus = frozen_thresholds()
    rows = []
    for split in config.ANALYSIS_SPLITS:
        for model in config.ALL_MODELS:
            tau = taus[model]
            for entry in matching.prepare_split(model, split, iou_kind="box",
                                                min_score=tau):
                if entry["gt_areas"].size == 0:
                    continue
                keep = np.flatnonzero(entry["scores"] >= tau)
                rows.append({
                    "split": split, "model": model, "image_id": entry["image_id"],
                    "reference": float(entry["gt_areas"].mean()),
                    "predicted": (float(entry["pred_areas"][keep].mean())
                                  if keep.size else np.nan),
                    "n_returned": int(keep.size), "n_reference": entry["n_gt"],
                })
        print(f"{split} done")
    return pd.DataFrame(rows)
