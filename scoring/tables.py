"""Seed spread per component and the augmentation runs against it, plus a markdown digest."""
from __future__ import annotations

import numpy as np
import pandas as pd

import plan
from cells import UNIT_R2
from sources import DATASETS, FIELD_DATASETS, TARGETS, config

FIELD = config.FIELD_SPLIT

METRICS = ["tau", "AP_m", "AP_b", "AR_m", "coverage", "Prec30", "Prec50", "Prec70", "r2", "mdape", "bias", "blanks",
           "n_measured", "iou70_r2", "r2_plant", "r2_hybrid"]
R2_METRICS = {"r2", "iou70_r2", "r2_plant", "r2_hybrid"}
TAU_FREE = {"AP_m", "AP_b", "AR_m"}
UNIT_N = {"r2_plant": "n_plants", "r2_hybrid": "n_hybrids"}


def block(dataset: str) -> str:
    return "paper target" if dataset in TARGETS else "in-domain"


def _cells_for(metric: str) -> list[str]:
    if metric == "tau":
        return ["IS-Valid"]
    if metric in UNIT_N:
        return [d for d in FIELD_DATASETS if metric[3:] in UNIT_R2.get(d, ())]
    return DATASETS


def _value(cells: pd.DataFrame, system: str, dataset: str, metric: str):
    if (system, dataset) not in cells.index:
        return False, np.nan
    row = cells.loc[(system, dataset)]
    if metric not in TAU_FREE and pd.isna(row["tau"]):
        return False, np.nan
    v = row.get(metric, np.nan)
    return True, (float(v) if pd.notna(v) else np.nan)


def seeds(cells: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    long, summary = [], []
    for comp, spec in plan.SEEDS.items():
        for metric in METRICS:
            for ds in _cells_for(metric):
                vals, avail, units = [], [], []
                for role in ("seeds", "extra"):
                    for label, system in spec.get(role, []):
                        ok, v = _value(cells, system, ds, metric)
                        long.append({"component": comp, "role": "seed" if role == "seeds" else "extra",
                                     "label": label, "system": system, "block": block(ds), "dataset": ds,
                                     "metric": metric, "available": ok, "value": v})
                        if role == "seeds":
                            vals.append(v)
                            avail.append(ok)
                            if metric in UNIT_N:
                                n = _value(cells, system, ds, UNIT_N[metric])[1]
                                units.append(str(int(n)) if np.isfinite(n) else "-")
                row = {"component": comp, "block": block(ds), "dataset": ds, "metric": metric}
                for i, ((label, system), v, ok) in enumerate(zip(spec["seeds"], vals, avail), 1):
                    row[f"seed{i}_system"], row[f"seed{i}"] = system, (v if ok else np.nan)
                have = [v for v, ok in zip(vals, avail) if ok]
                defined = [v for v in have if np.isfinite(v)]
                row.update(n_available=len(have), n_defined=len(defined),
                           mean=np.mean(defined) if defined else np.nan, min=min(defined, default=np.nan),
                           max=max(defined, default=np.nan))
                row["range"] = row["max"] - row["min"] if len(defined) >= 2 else np.nan
                if metric in R2_METRICS:
                    neg = sum(v < 0 for v in defined)
                    row.update(n_negative=neg, n_undefined=len(have) - len(defined),
                               sign_stable="incomplete" if len(defined) < 3 else "yes" if neg in (0, 3) else "no")
                if metric in UNIT_N:
                    row["n_units"] = ",".join(units)
                ex = []
                for label, system in spec.get("extra", []):
                    ok, v = _value(cells, system, ds, metric)
                    ex.append(f"{label}={v:.4g}" if np.isfinite(v) else f"{label}={'undefined' if ok else 'n/a'}")
                row["extras"] = "; ".join(ex)
                summary.append(row)
    summary = pd.DataFrame(summary)
    for c in ("n_negative", "n_undefined"):
        summary[c] = summary[c].astype("Int64")
    return summary, pd.DataFrame(long)


def ablations(cells: pd.DataFrame, seed_summary: pd.DataFrame) -> pd.DataFrame:
    s = seed_summary.set_index(["component", "dataset", "metric"])
    rows = []
    for comp, recipe, kind, system, pair in plan.ABLATIONS:
        for metric in METRICS:
            for ds in _cells_for(metric):
                ok_a, a = _value(cells, system, ds, metric)
                ok_b, b = _value(cells, pair, ds, metric)
                ref = s.loc[(comp, ds, metric)]
                d = a - b if ok_a and ok_b else np.nan
                full = ref["n_defined"] == 3
                rows.append({"component": comp, "recipe": recipe, "kind": kind, "system": system, "pair": pair,
                             "block": block(ds), "dataset": ds, "metric": metric,
                             "value": a if ok_a else np.nan, "pair_value": b if ok_b else np.nan, "diff": d,
                             "n_seeds": int(ref["n_available"]), "n_seeds_defined": int(ref["n_defined"]),
                             "seed_min": ref["min"], "seed_max": ref["max"], "seed_range": ref["range"],
                             "abs_diff_gt_seed_range": bool(abs(d) > ref["range"]) if full and np.isfinite(d) else None,
                             "outside_seed_minmax": bool((a < ref["min"]) or (a > ref["max"]))
                             if full and ok_a and np.isfinite(a) else None,
                             "r2_sign_change": bool((a < 0) != (b < 0)) if metric in R2_METRICS and np.isfinite(d)
                             else None,
                             "status": "ok" if ok_a and ok_b else "system not scored" if not ok_a
                             else "pair not scored"})
    return pd.DataFrame(rows)


def _r2(cells: pd.DataFrame, system: str, dataset: str, metric: str = "r2") -> str:
    ok, v = _value(cells, system, dataset, metric)
    if not ok:
        return "n/a"
    row = cells.loc[(system, dataset)]
    text = "undefined" if not np.isfinite(v) else f"{v:.2f}"
    if metric == "r2":
        return f"{text} (n={int(row['n_measured'])})"
    n, total, dropped = (int(row[f"{UNIT_N[metric]}{k}"]) for k in ("", "_total", "_dropped"))
    return f"{text} (n={n}/{total}" + (f", {dropped} dropped)" if dropped else ")")


def digest(systems: pd.DataFrame, cells: pd.DataFrame, seed_summary: pd.DataFrame, abl: pd.DataFrame,
           unit_mean: str) -> str:
    cells = cells.set_index(["system", "dataset"])
    out = ["# CrossCrop scoring digest", ""]
    out += ["Protocol: the paper's (COCO AP, IS-Valid tau rule, plant and hybrid units on the field set). AP/AR in percent,",
            "areas in px^2, R2 from per-image mean mask area at the IS-Valid tau, MdAPE CI = 2000-image bootstrap.",
            f"Tallies count the {len(TARGETS)} targets. Unit-level R2 only on {FIELD} (14 plants, 5 hybrids); "
            f"unit value = {unit_mean} mean.", ""]
    out += ["## Systems", "", "| system | group | tau | IS-Valid F1 | datasets | missing |",
            "|---|---|---|---|---|---|"]
    for _, r in systems.iterrows():
        tau = "" if pd.isna(r.tau) else f"{r.tau:.2f}"
        f1 = "" if pd.isna(r.f1) else f"{r.f1:.4f}"
        out.append(f"| {r.system} | {r.group} | {tau} | {f1} | {r.n_datasets} | {r.missing} |")
    out.append("")

    out += [f"## Seeds (paper-recipe runs; R2 sign on the {len(TARGETS)} paper targets)", "",
            f"| component | runs scored | sign same in all 3 runs | negative in all 3 | {FIELD} R2 per run "
            "| IS-Test-2024 AP range |", "|---|---|---|---|---|---|"]
    for comp, spec in plan.SEEDS.items():
        sc = seed_summary[seed_summary.component == comp]
        g = sc[(sc.metric == "r2") & (sc.block == "paper target")]
        full = g[g.n_defined == 3]
        ap = sc[(sc.metric == "AP_m") & (sc.dataset == "IS-Test-2024")].iloc[0]
        n_runs = int(sc[sc.metric == "tau"].n_available.iloc[0])
        stable = f"{int((full.sign_stable == 'yes').sum())}/{len(full)}" if len(full) else "incomplete"
        neg = int((full.n_negative == 3).sum()) if len(full) else ""
        field = "; ".join(_r2(cells, s, FIELD) for _, s in spec["seeds"])
        rng = f"{ap['min']:.2f}-{ap['max']:.2f} ({int(ap['n_defined'])} runs)" if ap["n_defined"] else "n/a"
        out.append(f"| {comp} | {n_runs}/3 | {stable} (of {len(g)}) | {neg} | {field} | {rng} |")
    out.append("")

    out += [f"## Ablations (R2 on the {len(TARGETS)} paper targets; seed runs = runs scored; the seed-range flag counts only targets where all 3 have an R2)", "",
            f"| system | pair | recipe | seed runs | targets scored | abs diff > seed range | R2 sign changes "
            f"| {FIELD} R2 system / pair |", "|---|---|---|---|---|---|---|---|"]
    t = abl[(abl.metric == "r2") & (abl.block == "paper target")]
    for (system, pair, recipe), g in t.groupby(["system", "pair", "recipe"], sort=False):
        ok = g[g.status == "ok"]
        n_seeds = int(g.n_seeds.max())
        if ok.empty:
            out.append(f"| {system} | {pair} | {recipe} | {n_seeds}/3 | {g.status.iloc[0]} | | | |")
            continue
        beyond = ok.abs_diff_gt_seed_range.dropna()
        flag = f"{int(beyond.sum())}/{len(beyond)}" if len(beyond) else "n/a (needs 3 seed runs)"
        sign = ok.r2_sign_change.dropna()
        out.append(f"| {system} | {pair} | {recipe} | {n_seeds}/3 | {len(ok)}/{len(g)} | {flag} | "
                   f"{int(sign.sum())}/{len(sign)} | {_r2(cells, system, FIELD)} / "
                   f"{_r2(cells, pair, FIELD)} |")
    out.append("")

    out += [f"## {FIELD} (image-level R2 with images measured; unit-level R2 with units used/total)", "",
            "| system | R2 | plant R2 | hybrid R2 |", "|---|---|---|---|"]
    for s in systems.system:
        if (s, FIELD) not in cells.index:
            continue
        out.append(f"| {s} | {_r2(cells, s, FIELD)} | {_r2(cells, s, FIELD, 'r2_plant')} | "
                   f"{_r2(cells, s, FIELD, 'r2_hybrid')} |")
    out.append("")
    return "\n".join(out)
