"""Box coverage: one-to-one Hungarian matching at box IoU 0.50, with TP, FP and FN per system and dataset."""
from __future__ import annotations


import numpy as np
import pandas as pd

import config
import matching


def frozen_thresholds() -> dict:
    return dict(config.thresholds())


def profile(model: str, split: str, tau: float) -> dict:
    entries = matching.prepare_split(model, split, iou_kind="box", min_score=tau)
    g = tp = p = 0
    for entry in entries:
        keep = np.flatnonzero(entry["scores"] >= tau)
        g += entry["n_gt"]
        p += int(keep.size)
        if keep.size:
            tp += len(matching.hungarian_match(entry["iou"][keep],
                                               config.PROTOCOL_B_BOX_IOU))
    return {
        "split": split, "model": model, "tau": tau,
        "n_images": len(entries),
        "G": g, "P": p, "TP": tp, "FP": p - tp, "FN": g - tp,
        "coverage": tp / g if g else np.nan,
        "precision": tp / p if p else np.nan,
        "pred_per_reference": p / g if g else np.nan,
        "deployment": ("human-in-the-loop"
                       if model in config.HUMAN_IN_LOOP_MODELS else "end-to-end"),
    }


def main() -> int:
    taus = frozen_thresholds()
    rows = []
    for split in config.ANALYSIS_SPLITS:
        for model in config.ALL_MODELS:
            row = profile(model, split, taus[model])
            rows.append(row)
            print(f"{split:<12}{model:<15}G={row['G']:>6} P={row['P']:>7} "
                  f"TP={row['TP']:>6} FP={row['FP']:>7} FN={row['FN']:>6} "
                  f"C={row['coverage']:.3f} Pur={row['precision']:.3f}")

    frame = pd.DataFrame(rows)
    frame["split"] = pd.Categorical(frame["split"], config.DISPLAY_ORDER, ordered=True)
    frame["model"] = pd.Categorical(frame["model"], config.ALL_MODELS, ordered=True)
    frame = frame.sort_values(["split", "model"])
    config.CSV_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(config.CSV_DIR / "coverage.csv", index=False)

    bad = frame[(frame.TP + frame.FP != frame.P) | (frame.TP + frame.FN != frame.G)]
    print(f"\nidentity check P=TP+FP and G=TP+FN: "
          f"{'PASS' if bad.empty else f'FAIL on {len(bad)} rows'}")
    print(f"wrote {config.CSV_DIR / 'coverage.csv'} ({len(frame)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
