"""Correct each system's areas by one ratio estimated from 25 labelled test-set stomata, scored on held-out micrographs."""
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
CAL_N = 25
REPEATS = 200
SEED = 42


SIZES: dict = {}
KEY: list = [None]


def r2(p, a):
    if KEY[0] is not None:
        SIZES.setdefault(KEY[0], []).append(len(a))
    return 1 - ((p - a) ** 2).sum() / ((a - a.mean()) ** 2).sum()


def mdape(p, a):
    return 100 * np.median(np.abs(p - a) / a)


def per_image(model, split, tau):
    rows = []
    for e in matching.prepare_split(model, split, iou_kind="box", min_score=tau):
        if e["n_gt"] == 0 or e["scores"].size == 0:
            continue
        pairs = matching.hungarian_match(e["iou"], BOX_IOU)
        ratios = np.array([e["pred_areas"][r] / e["gt_areas"][c] for r, c in pairs.items()])
        rows.append((e["pred_areas"].mean(), e["gt_areas"].mean(), ratios))
    return rows


def calibrate(rows, rng):
    p = np.array([r[0] for r in rows]); g = np.array([r[1] for r in rows])
    ratios = [r[2] for r in rows]; cnt = np.array([len(r) for r in ratios])
    n = p.size
    if n < 6 or cnt.sum() < CAL_N + 2:
        return None
    raw_r2, cor_r2, raw_md, cor_md = [], [], [], []
    for _ in range(REPEATS):
        order = rng.permutation(n)
        cal, tot = [], 0
        for i in order:
            cal.append(i); tot += cnt[i]
            if tot >= CAL_N:
                break
        mask = np.ones(n, bool); mask[cal] = False
        pooled = np.concatenate([ratios[i] for i in cal])
        if mask.sum() < 2 or pooled.size < CAL_N:
            continue
        pooled = rng.choice(pooled, CAL_N, replace=False)
        s = float(np.median(pooled))
        raw_r2.append(r2(p[mask], g[mask])); cor_r2.append(r2(p[mask] / s, g[mask]))
        raw_md.append(mdape(p[mask], g[mask])); cor_md.append(mdape(p[mask] / s, g[mask]))
    if not raw_r2:
        return None
    return dict(n_images=n, r2_raw=np.median(raw_r2), r2_cor=np.median(cor_r2),
                mdape_raw=np.median(raw_md), mdape_cor=np.median(cor_md),
                d_r2=np.median(np.array(cor_r2) - np.array(raw_r2)))


def main() -> int:
    taus = dict(config.thresholds())
    out = []
    for split in config.TARGET_SPLITS:
        for model in config.ALL_MODELS:
            rows = per_image(model, split, taus[model])
            KEY[0] = (split, model)
            res = calibrate(rows, np.random.default_rng(SEED))
            KEY[0] = None
            if res is None:
                print(f"{split:10s} {model:13s} too few measurable images or pairs", flush=True)
                continue
            out.append({"split": split, "model": model, **res})
            print(f"{split:10s} {model:13s} n={res['n_images']:3d} R2 {res['r2_raw']:7.2f} -> {res['r2_cor']:6.2f}"
                  f"  MdAPE {res['mdape_raw']:5.1f} -> {res['mdape_cor']:5.1f}", flush=True)
    df = pd.DataFrame(out)
    df.to_csv(HERE / "e2e_calibration.csv", index=False)
    pd.DataFrame([{"split": s, "model": m, "n_repeats": len(v) // 2, "n_heldout_median": float(np.median(v[::2])),
                   "n_heldout_min": int(min(v[::2]))} for (s, m), v in SIZES.items() if v]).to_csv(
        HERE / "heldout_n.csv", index=False)
    e = df[df.model.isin(config.END_TO_END_MODELS)]
    print(f"\nend-to-end cells: raw negative {(e.r2_raw < 0).sum()}/{len(e)}, "
          f"corrected negative {(e.r2_cor < 0).sum()}/{len(e)}, median R2 {e.r2_raw.median():.2f} -> {e.r2_cor.median():.2f}")
    for s in config.TARGET_SPLITS:
        x = e[e.split == s]
        if len(x):
            print(f"  {s:10s} negative {int((x.r2_raw < 0).sum())}/{len(x)} -> {int((x.r2_cor < 0).sum())}/{len(x)}; "
                  f"best corrected {x.loc[x.r2_cor.idxmax(), 'model']} {x.r2_cor.max():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
