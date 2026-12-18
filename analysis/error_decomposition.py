"""Split each system's per-image area error into false-positive, delineation and selection terms."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crosscrop"))
import config
HERE = config.OUT / "analysis"
HERE.mkdir(parents=True, exist_ok=True)
import matching

BOX_IOU = 0.50
TARGETS = config.TARGET_SPLITS


def r2(p, a):
    return 1 - ((p - a) ** 2).sum() / ((a - a.mean()) ** 2).sum()


def bias(p, a):
    return 100 * (np.exp(np.median(np.log(p / a))) - 1)


def taus():
    return dict(config.thresholds())


def decompose(model, split, tau):
    entries = matching.prepare_split(model, split, iou_kind="box", min_score=tau)
    rows = []
    for e in entries:
        if e["n_gt"] == 0 or e["scores"].size == 0:
            continue
        pairs = matching.hungarian_match(e["iou"], BOX_IOU)
        pa, ga = e["pred_areas"], e["gt_areas"]
        tp_p = np.array([pa[r] for r in pairs], float)
        tp_g = np.array([ga[c] for c in pairs.values()], float)
        rows.append({
            "image_id": e["image_id"],
            "ref_mean": ga.mean(),
            "pred_mean": pa.mean(),
            "n_pred": pa.size, "n_tp": tp_p.size, "n_gt": ga.size,
            "pred_noFP": tp_p.mean() if tp_p.size else np.nan,
            "pred_noFP_refdel": tp_g.mean() if tp_g.size else np.nan,
            "tp_ratio": np.median(tp_p / tp_g) if tp_p.size else np.nan,
        })
    return pd.DataFrame(rows)


def main() -> int:
    t = taus()
    out, inst = [], []
    for split in TARGETS:
        for model in config.ALL_MODELS:
            d = decompose(model, split, t[model])
            n = len(d)
            if n < 2:
                continue
            a = d.ref_mean.values
            full = d.pred_mean.values
            keep = d.pred_noFP.notna().values
            row = {"split": split, "model": model, "n_images": n,
                   "coverage": d.n_tp.sum() / d.n_gt.sum(),
                   "fp_share": 1 - d.n_tp.sum() / d.n_pred.sum(),
                   "r2_table5": r2(full, a), "bias_table5": bias(full, a)}
            if keep.sum() >= 2:
                a_k = a[keep]
                nofp = d.pred_noFP.values[keep]
                sel = d.pred_noFP_refdel.values[keep]
                row.update({
                    "n_images_tp": int(keep.sum()),
                    "r2_table5_same": r2(full[keep], a_k),
                    "r2_noFP": r2(nofp, a_k), "bias_noFP": bias(nofp, a_k),
                    "r2_selection_only": r2(sel, a_k), "bias_selection_only": bias(sel, a_k),
                    "bias_fp_term": bias(full[keep], nofp),
                    "bias_delineation_term": bias(nofp, sel),
                    "tp_area_ratio_median": float(np.nanmedian(d.tp_ratio)),
                })
            out.append(row)
            print(f"{split:10s} {model:13s} n={n:3d} cov={row['coverage']:.2f} "
                  f"R2 {row['r2_table5']:7.2f} -> noFP {row.get('r2_noFP', np.nan):7.2f} "
                  f"-> selection-only {row.get('r2_selection_only', np.nan):6.2f} | "
                  f"bias FP {row.get('bias_fp_term', np.nan):+6.1f} del {row.get('bias_delineation_term', np.nan):+6.1f} "
                  f"sel {row.get('bias_selection_only', np.nan):+6.1f}", flush=True)
    df = pd.DataFrame(out)
    df.to_csv(HERE / "error_decomposition.csv", index=False)
    e2e = df[df.model.isin(config.END_TO_END_MODELS)]
    print("\nnegative R2 cells (end-to-end):",
          f"table5 {(e2e.r2_table5 < 0).sum()}/{e2e.r2_table5.notna().sum()}",
          f"table5 on the same images {(e2e.r2_table5_same < 0).sum()}/{e2e.r2_table5_same.notna().sum()}",
          f"noFP {(e2e.r2_noFP < 0).sum()}/{e2e.r2_noFP.notna().sum()}",
          f"selection-only {(e2e.r2_selection_only < 0).sum()}/{e2e.r2_selection_only.notna().sum()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
