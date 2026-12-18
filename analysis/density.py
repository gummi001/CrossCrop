"""Stomatal area fraction per image (density times mean stomatal area) against the reference."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crosscrop"))
import config
HERE = config.OUT / "analysis"
HERE.mkdir(parents=True, exist_ok=True)


def r2(p, a):
    return 1 - ((p - a) ** 2).sum() / ((a - a.mean()) ** 2).sum()


def fov(split):
    return {im["id"]: im["width"] * im["height"] for im in json.load(open(config.gt_path(split)))["images"]}


def main() -> int:
    pairs = pd.read_csv(config.CSV_DIR / "agreement_pairs.csv")
    rows = []
    for split in ["IS-Test-2024"] + list(config.TARGET_SPLITS):
        px = fov(split)
        for m in config.ALL_MODELS:
            g = pairs[(pairs.split == split) & (pairs.model == m)].copy()
            g["fov"] = g.image_id.map(px)
            g["predicted"] = g.predicted.fillna(0)
            f_ref = g.reference * g.n_reference / g.fov
            f_pred = g.predicted * g.n_returned / g.fov
            dens_ref, dens_pred = g.n_reference / g.fov, g.n_returned / g.fov
            meas = g.n_returned > 0
            c = np.log(g.n_returned[meas] / g.n_reference[meas])
            s = np.log(g.predicted[meas] / g.reference[meas])
            rows.append({
                "split": split, "model": m, "n_images": len(g), "blank": int((~meas).sum()),
                "r2_fraction": r2(f_pred, f_ref),
                "r2_density": r2(dens_pred, dens_ref),
                "r2_mean_area": r2(g.predicted[meas], g.reference[meas]) if meas.sum() > 1 else np.nan,
                "mdape_fraction": float(np.median(np.abs(f_pred / f_ref - 1)) * 100),
                "bias_fraction": float(np.median(f_pred / f_ref - 1) * 100),
                "count_term": float(100 * (np.exp(np.median(c)) - 1)) if len(c) else np.nan,
                "size_term": float(100 * (np.exp(np.median(s)) - 1)) if len(s) else np.nan,
                "var_count": float(c.var()) if len(c) > 1 else np.nan,
                "var_size": float(s.var()) if len(s) > 1 else np.nan,
                "cov2": float(2 * np.cov(c, s)[0, 1]) if len(c) > 1 else np.nan,
                "opposite_sign": float((np.sign(c) * np.sign(s) < 0).mean()) if len(c) else np.nan,
            })
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "area_fraction.csv", index=False)

    pd.set_option("display.width", 220)
    show = ["split", "model", "blank", "r2_mean_area", "r2_density", "r2_fraction", "mdape_fraction",
            "bias_fraction", "count_term", "size_term"]
    print(df[show].round(2).to_string(index=False))

    tgt = df[df.split.isin(config.TARGET_SPLITS)]
    for label, sub in [("end-to-end", tgt[tgt.model.isin(config.END_TO_END_MODELS)]), ("all", tgt)]:
        print(f"\n{label}: {len(sub)} target cells")
        for col in ["r2_mean_area", "r2_density", "r2_fraction"]:
            v = sub[col].dropna()
            print(f"  {col:13s} negative {int((v < 0).sum())}/{len(v)}, median {v.median():.2f}")
        both = sub.dropna(subset=["r2_mean_area"])
        print(f"  area negative but fraction positive: {int(((both.r2_mean_area < 0) & (both.r2_fraction >= 0)).sum())}"
              f"; area positive but fraction negative: {int(((both.r2_mean_area >= 0) & (both.r2_fraction < 0)).sum())}")
        pos = lambda col: both[col] >= 0
        print(f"  fraction positive while density and area both negative: {int((pos('r2_fraction') & ~pos('r2_density') & ~pos('r2_mean_area')).sum())}"
              f"; fraction negative while both positive: {int((~pos('r2_fraction') & pos('r2_density') & pos('r2_mean_area')).sum())}")
        print(f"  |count term| > |size term|: {int((both.count_term.abs() > both.size_term.abs()).sum())}/{len(both)}")
        v = sub.dropna(subset=["var_count"])
        share = v.var_count / (v.var_count + v.var_size)
        print(f"  count-term share of log-error variance: median {share.median():.2f};"
              f" cells where count dominates {int((share > 0.5).sum())}/{len(v)};"
              f" opposite-sign images median {v.opposite_sign.median():.2f}; cov<0 in {int((v.cov2 < 0).sum())}/{len(v)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
