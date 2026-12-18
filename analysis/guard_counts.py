"""Counts quoted in the paper from the threshold calibration and scale correction, with R2 only where at least 10 held-out images are measured."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crosscrop"))
import config

A = config.OUT / "analysis"
G = 10


def frac(v):
    v = pd.Series(v).dropna()
    return f"{int((v < 0).sum())}/{len(v)}"


def threshold_calibration(rows):
    s = pd.read_csv(A / "heldout_threshold_splits.csv")
    o = s.groupby(["policy", "repeat"], sort=False)[["blanks", "n_test"]].sum().reset_index()
    o["blank_pct"] = 100 * o.blanks / o.n_test
    o.to_csv(A / "heldout_threshold_overall_by_repeat.csv", index=False)
    x = s.groupby(["split", "model", "policy"], sort=False).agg(
        area_r2_median=("area_r2", lambda v: np.nanmedian(v) if v.notna().any() else np.nan),
        n_measured_median=("n_measured", "median"), count_r2_median=("count_r2", "median"),
        n_test_median=("n_test", "median")).reset_index()
    x["area_r2_g_cell"] = x.area_r2_median.where(x.n_measured_median >= G)
    x.to_csv(A / "cell_medians_guard10.csv", index=False)
    for pol in ("frozen", "calibrated"):
        rows.append(("threshold calibration", "pooled blank %, median over repeats", pol,
                     f"{o[o.policy == pol].blank_pct.median():.2f}"))
    for pol in ("frozen", "calibrated", "test_oracle"):
        d = x[x.policy == pol]
        rows.append(("threshold calibration", "negative median area R2", pol, frac(d.area_r2_median)))
        rows.append(("threshold calibration", f"negative median area R2, n >= {G}", pol, frac(d.area_r2_g_cell)))


def scale_correction(rows):
    f = pd.read_csv(A / "e2e_calibration.csv").merge(pd.read_csv(A / "heldout_n.csv"), on=["split", "model"],
                                                      how="left")
    e = f[f.model.isin(config.END_TO_END_MODELS)]
    g = e[e.n_heldout_median >= G]
    rows.append(("scale correction", "negative target area R2, raw -> corrected", "all",
                 f"{frac(e.r2_raw)} -> {frac(e.r2_cor)}"))
    rows.append(("scale correction", f"negative target area R2, raw -> corrected, n >= {G}", "all",
                 f"{frac(g.r2_raw)} -> {frac(g.r2_cor)}"))
    rows.append(("scale correction", f"T-DFDW200 negative corrected R2, n >= {G}", "all",
                 frac(g[g.split == "T-DFDW200"].r2_cor)))
    for split in ("T-DSSS400", "T-DFDW200"):
        v = f[(f.split == split) & (f.model == "GTbox-SAM2.1")].iloc[0]
        rows.append(("scale correction", f"GTbox-SAM2.1 {split} corrected R2", f"n {v.n_heldout_median:g}",
                     f"{v.r2_cor:.2f}"))


def main() -> int:
    rows = []
    threshold_calibration(rows)
    scale_correction(rows)
    out = pd.DataFrame(rows, columns=["analysis", "metric", "policy", "value"])
    out.to_csv(A / "guard_counts.csv", index=False)
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
