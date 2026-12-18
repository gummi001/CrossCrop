"""Recalibrate each system's threshold on a few labelled test-set micrographs, repeated over random calibration splits."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crosscrop"))
import config
import matching

HERE = config.OUT / "analysis"
HERE.mkdir(parents=True, exist_ok=True)

GRID = np.round(np.arange(.01, 1, .01), 2)


def arrays(model, split):
    entries = matching.prepare_split(model, split, iou_kind="mask", min_score=.01)
    n = len(entries)
    counts = np.zeros((n, len(GRID), 3), dtype=int)
    predicted = np.full((n, len(GRID)), np.nan)
    reference = np.zeros(n)
    returned = np.zeros((n, len(GRID)), dtype=int)
    refs = np.zeros(n, dtype=int)
    ids = np.zeros(n, dtype=int)
    for i, e in enumerate(entries):
        ids[i] = e["image_id"]
        refs[i] = e["n_gt"]
        assert refs[i] > 0
        reference[i] = e["gt_areas"].mean()
        scores = e["scores"]
        assert np.all(scores[:-1] >= scores[1:])
        order = np.arange(len(scores))
        matches = matching.greedy_match(e["iou"], order, .5)
        flags = np.zeros(len(scores), dtype=int)
        flags[list(matches)] = 1
        k = np.sum(scores[:, None] >= GRID, axis=0)
        tp = np.r_[0, flags.cumsum()][k]
        counts[i, :, 0] = tp
        counts[i, :, 1] = k - tp
        counts[i, :, 2] = refs[i] - tp
        returned[i] = k
        predicted[i] = np.divide(np.r_[0., e["pred_areas"].cumsum()][k], k,
                                 out=np.full(len(GRID), np.nan), where=k > 0)
    for t in (.01, .03, .50, .99):
        index = np.flatnonzero(np.isclose(GRID, t))[0]
        assert tuple(counts[:, index].sum(axis=0)) == matching.counts_at_threshold(entries, t, .5)
    return ids, counts, predicted, reference, returned, refs


def select(counts):
    c = counts.sum(axis=0)
    f = matching.f1_from_counts(c)
    index = int(np.flatnonzero(f >= f.max() - 1e-12)[0])
    return index


def agreement(predicted, reference):
    if len(reference) < 2:
        return np.nan
    den = np.sum((reference - reference.mean()) ** 2)
    return float(1 - np.sum((predicted - reference) ** 2) / den) if den > 0 else np.nan


def median(values):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    return float(np.median(values)) if len(values) else np.nan


def score(predicted, reference, returned, refs, counts, indices, tau_index):
    p = predicted[indices, tau_index]
    g = reference[indices]
    nr = returned[indices, tau_index]
    ng = refs[indices]
    valid = nr > 0
    err = 100 * np.abs(p[valid] - g[valid]) / g[valid]
    tp, fp, fn = counts[indices, tau_index].sum(axis=0)
    return {
        "tau": float(GRID[tau_index]), "n_test": len(indices),
        "n_measured": int(valid.sum()), "blanks": int((~valid).sum()),
        "blank_pct": 100 * float((~valid).mean()),
        "area_r2": agreement(p[valid], g[valid]),
        "mdape": float(np.median(err)) if valid.sum() >= 2 else np.nan,
        "bias": float(100 * np.expm1(np.median(np.log(p[valid] / g[valid])))) if valid.sum() >= 2 else np.nan,
        "within10_all": 100 * float((err <= 10).sum()) / len(indices),
        "count_r2": agreement(nr, ng),
        "count_mdape": 100 * float(np.median(np.abs(nr - ng) / ng)),
        "mask_f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "mask_coverage": float(tp / max(tp + fn, 1)),
    }


def split_schedule(split, ids, repeats, budget):
    coco = json.load(open(config.gt_path(split)))
    names = {im["id"]: Path(im["file_name"]).name for im in coco["images"]}
    if split == "T-DSSS400":
        group = np.array([re.match(r"^(.+?_R[0-9]+)_", names[i], re.I).group(1).upper() for i in ids])
        kind = "filename-defined plants"
    else:
        group = np.array([str(i) for i in ids])
        kind = "images; plant independence unverified"
    rng = np.random.default_rng(42)
    out = []
    for repeat in range(repeats):
        selected = []
        for g in rng.permutation(np.unique(group)):
            selected.append(g)
            if np.isin(group, selected).sum() >= budget:
                break
        cal = np.flatnonzero(np.isin(group, selected))
        test = np.flatnonzero(~np.isin(group, selected))
        assert len(test) >= 2 and not (set(group[cal]) & set(group[test]))
        out.append((repeat, cal, test, len(selected), len(np.unique(group[test]))))
    return kind, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=config.END_TO_END_MODELS)
    parser.add_argument("--splits", nargs="+", default=config.TARGET_SPLITS)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--calibration-images", type=int, default=5)
    args = parser.parse_args()
    tau = dict(config.thresholds())
    table = pd.read_csv(config.CSV_DIR / "deployment.csv").set_index(["split", "model"])
    all_rows, summaries = [], []
    for model in args.models:
        _, c, _, _, _, _ = arrays(model, "IS-Valid")
        selected = float(GRID[select(c)])
        assert np.isclose(selected, tau[model]), (model, selected, tau[model])
        print(f"SOURCE RULE VERIFIED {model}: tau={selected}", flush=True)
        for split in args.splits:
            ids, counts, p, g, nr, ng = arrays(model, split)
            frozen_index = int(np.flatnonzero(np.isclose(GRID, tau[model]))[0])
            whole = score(p, g, nr, ng, counts, np.arange(len(ids)), frozen_index)
            assert np.isclose(whole["area_r2"], table.loc[(split, model), "r2"], equal_nan=True)
            kind, schedule = split_schedule(split, ids, args.repeats, args.calibration_images)
            rows = []
            for repeat, cal, test, cal_groups, test_groups in schedule:
                choices = {"frozen": frozen_index, "calibrated": select(counts[cal]),
                           "test_oracle": select(counts[test])}
                for policy, index in choices.items():
                    row = {"split": split, "model": model, "repeat": repeat, "policy": policy,
                           "grouping": kind, "n_calibration_images": len(cal),
                           "calibration_reference_instances": int(ng[cal].sum()),
                           "n_calibration_groups": cal_groups, "n_test_groups": test_groups,
                           **score(p, g, nr, ng, counts, test, index)}
                    rows.append(row)
            frame = pd.DataFrame(rows)
            for policy, d in frame.groupby("policy", sort=False):
                out = {"split": split, "model": model, "policy": policy, "grouping": kind,
                       "repeats": len(d), "valid_r2_repeats": int(d.area_r2.notna().sum())}
                for key in ("tau", "n_calibration_images", "calibration_reference_instances", "n_test", "n_measured",
                            "blanks", "blank_pct", "area_r2", "mdape", "bias", "within10_all",
                            "count_r2", "count_mdape", "mask_f1", "mask_coverage"):
                    out[key + "_median"] = median(d[key])
                out["negative_r2_fraction_when_defined"] = float((d.area_r2.dropna() < 0).mean())
                summaries.append(out)
            a = frame[frame.policy.eq("frozen")]
            b = frame[frame.policy.eq("calibrated")]
            print(f"{model:13s} {split:10s} blank% {a.blank_pct.median():5.1f}->{b.blank_pct.median():5.1f} "
                  f"R2 {median(a.area_r2):7.2f}->{median(b.area_r2):7.2f} "
                  f"labels {b.calibration_reference_instances.median():.0f}", flush=True)
            all_rows.extend(rows)
            pd.DataFrame(all_rows).to_csv(HERE / "heldout_threshold_splits.csv", index=False)
            pd.DataFrame(summaries).to_csv(HERE / "heldout_threshold_summary.csv", index=False)
    frame = pd.DataFrame(summaries)
    for policy, d in frame.groupby("policy", sort=False):
        print("SUMMARY", policy, "negative median R2", int((d.area_r2_median < 0).sum()),
              "defined", int(d.area_r2_median.notna().sum()),
              "median blank%", round(d.blank_pct_median.median(), 2),
              "median success10%", round(d.within10_all_median.median(), 2), flush=True)
    print("COMPLETE: mask-F1 source rule and all frozen target R2 values verified.", flush=True)


if __name__ == "__main__":
    main()
