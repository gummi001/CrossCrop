"""Deployment area agreement: per-image mean area of every returned mask against the reference, with an image bootstrap."""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

import config
import matching

REFERENCE_MODEL = "GTbox-SAM2.1"

MIN_PAIRED_IMAGES = 5


def frozen_thresholds() -> dict:
    return dict(config.thresholds())


def image_means(model: str, split: str, tau: float):
    entries = matching.prepare_split(model, split, iou_kind="box", min_score=tau)
    predicted, reference, empty = {}, {}, 0
    for entry in entries:
        keep = np.flatnonzero(entry["scores"] >= tau)
        if entry["gt_areas"].size == 0:
            continue
        reference[entry["image_id"]] = float(entry["gt_areas"].mean())
        if keep.size == 0:
            empty += 1
            continue
        predicted[entry["image_id"]] = float(entry["pred_areas"][keep].mean())
    return predicted, reference, empty


def metrics(pred: np.ndarray, ref: np.ndarray) -> dict:
    if pred.size < 2:
        return {k: np.nan for k in ("r2", "mdape", "bias")}
    ratio = pred / ref
    return {
        "r2": float(r2_score(ref, pred)),
        "mdape": 100 * float(np.median(np.abs((pred - ref) / ref))),
        "bias": 100 * float(np.exp(np.median(np.log(ratio))) - 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=config.BOOTSTRAP_REPLICATES)
    parser.add_argument("--split", action="append")
    args = parser.parse_args()

    taus = frozen_thresholds()
    point_rows, contrast_rows = [], []

    for split in (args.split or config.ANALYSIS_SPLITS):
        data = {m: image_means(m, split, taus[m]) for m in config.ALL_MODELS}
        common = sorted(set.intersection(*(set(p) for p, _, _ in data.values())))
        rng = np.random.default_rng(config.BOOTSTRAP_SEED)
        paired_draws = rng.integers(0, len(common), size=(args.replicates, len(common))) \
            if len(common) >= MIN_PAIRED_IMAGES else None

        print(f"\n== {split} ==  {len(common)} images measurable by all systems")
        print(f"{'model':<15}{'dep R2':>12}{'dep MdAPE [95% CI]':>26}"
              f"{'bias':>8}{'blank':>7}")

        boots = {}
        for model in config.ALL_MODELS:
            predicted, reference, empty = data[model]
            own = sorted(predicted)
            point = metrics(np.array([predicted[i] for i in own]),
                            np.array([reference[i] for i in own]))

            own_p = np.array([predicted[i] for i in own])
            own_r = np.array([reference[i] for i in own])
            sample = {"mdape": np.full(args.replicates, np.nan)}
            if own_p.size >= 2:
                own_rng = np.random.default_rng(config.BOOTSTRAP_SEED)
                for b, draw in enumerate(own_rng.integers(0, own_p.size,
                                                          size=(args.replicates, own_p.size))):
                    sample["mdape"][b] = metrics(own_p[draw], own_r[draw])["mdape"]

            paired = np.full(args.replicates, np.nan)
            if paired_draws is not None:
                pv = np.array([predicted[i] for i in common])
                rv = np.array([reference[i] for i in common])
                for b, draw in enumerate(paired_draws):
                    paired[b] = metrics(pv[draw], rv[draw])["mdape"]
            boots[model] = sample | {"paired": paired}

            md = np.nanpercentile(sample["mdape"], [2.5, 97.5])
            md_text = f"{point['mdape']:.1f} [{md[0]:.1f}, {md[1]:.1f}]"
            print(f"{model:<15}{point['r2']:>12.2f}{md_text:>26}"
                  f"{point['bias']:>+8.1f}{empty:>7}")

            point_rows.append({
                "split": split, "model": model, "tau": taus[model],
                "n_images_measured": len(own), "n_images_blank": empty,
                "n_images_common": len(common),
                **point, "mdape_lo": md[0], "mdape_hi": md[1],
                "deployment": ("human-in-the-loop"
                               if model in config.HUMAN_IN_LOOP_MODELS else "end-to-end"),
            })

        if paired_draws is None:
            print(f"  paired contrasts skipped: only {len(common)} shared images")
            continue
        reference_boot = boots[REFERENCE_MODEL]["paired"]
        print(f"  paired MdAPE difference vs {REFERENCE_MODEL} "
              f"(positive = worse, on {len(common)} shared images)")
        for model in config.END_TO_END_MODELS:
            diff = boots[model]["paired"] - reference_boot
            if np.all(np.isnan(diff)):
                continue
            lo, hi = np.nanpercentile(diff, [2.5, 97.5])
            print(f"    {model:<15}{np.nanmedian(diff):>+8.1f}pp  [{lo:+.1f}, {hi:+.1f}]"
                  f"  {'distinguishable' if lo * hi > 0 else 'not distinguishable'}")
            contrast_rows.append({"split": split, "model": model,
                                  "reference": REFERENCE_MODEL,
                                  "delta_mdape": float(np.nanmedian(diff)),
                                  "lo": float(lo), "hi": float(hi),
                                  "distinguishable": bool(lo * hi > 0)})

    config.CSV_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(point_rows)
    frame["split"] = pd.Categorical(frame["split"], config.DISPLAY_ORDER, ordered=True)
    frame["model"] = pd.Categorical(frame["model"], config.ALL_MODELS, ordered=True)
    frame.sort_values(["split", "model"]).to_csv(
        config.CSV_DIR / "deployment.csv", index=False)
    pd.DataFrame(contrast_rows).to_csv(
        config.CSV_DIR / "deployment_contrasts.csv", index=False)
    print(f"\nwrote {config.CSV_DIR / 'deployment.csv'} and deployment_contrasts.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
