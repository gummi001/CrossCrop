"""Score every system in the dataset repo's predictions/ with the paper's protocol.

    python scoring/score.py --data <dataset repo> [--out outputs/scoring] [--systems ...] [--jobs 4]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _data_arg() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--data", type=Path)
    known, _ = pre.parse_known_args()
    if known.data:
        os.environ["CROSSCROP_DATA"] = str(known.data.resolve())


_data_arg()
import cells
import plan
import sources
import tables

import pandas as pd


def pool_run(fn, tasks, jobs, label):
    if not tasks:
        return []
    t0, out = time.time(), []
    if jobs <= 1:
        for i, t in enumerate(tasks, 1):
            out.append(fn(t))
            print(f"  [{label} {i}/{len(tasks)}] {t['system']} {t.get('dataset', '')}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = {ex.submit(fn, t): t for t in tasks}
            for i, f in enumerate(as_completed(futs), 1):
                t = futs[f]
                try:
                    out.append(f.result())
                except Exception as e:
                    raise SystemExit(f"!!! {label} {t['system']} {t.get('dataset', '')}: {e}")
                print(f"  [{label} {i}/{len(tasks)}] {t['system']} {t.get('dataset', '')}", flush=True)
    print(f"  {label}: {len(tasks)} done in {time.time() - t0:.0f} s", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=sources.config.DATA)
    ap.add_argument("--predictions", type=Path, help="prediction tree to score (default: <data>/predictions)")
    ap.add_argument("--out", type=Path, default=sources.config.OUT / "scoring")
    ap.add_argument("--systems", nargs="+")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--plant-mean", choices=["image-mean", "pooled"], default="image-mean",
                    help="unit value: mean of per-image means (default) or pooled over stomata; "
                         "pooled writes into <out>/plant_mean_pooled")
    a = ap.parse_args()

    cache = a.out / "cache"
    sha = sources.ShaCache(cache / "sha256.json")
    idx = sources.build(a.predictions or a.data / "predictions", sha)
    sha.save()
    if idx.errors:
        raise SystemExit("!!! " + "\n".join(idx.errors))
    problems = plan.check(set(idx.files))
    if problems and not a.systems:
        raise SystemExit("!!! plan:\n" + "\n".join(problems))
    print(f"{len(idx.files)} systems in {idx.root}")

    first = plan.PAPER
    if a.systems:
        unknown = [s for s in a.systems if s not in idx.files]
        if unknown:
            raise SystemExit(f"!!! no predictions folder: {unknown}")
        todo = list(a.systems)
    else:
        todo = idx.systems()
    todo.sort(key=lambda s: (first.index(s) if s in first else len(first), s))

    print(f"\nthresholds on IS-Valid ({len(todo)} systems)", flush=True)
    tau_tasks = []
    for s in todo:
        f = idx.path(s, "IS-Valid")
        if f is None:
            print(f"!!! {s}: no IS-Valid predictions, so no tau: only AP is scored", flush=True)
            continue
        e = idx.files[s]["IS-Valid"]
        key = cells.cell_key(e.sha256, sha(cells.gt_file("IS-Valid")), "tau", 0)
        tau_tasks.append({"system": s, "pred": str(f), "pred_sha": e.sha256, "key": key,
                          "cache": str(cache / "tau" / f"{s}.json")})
    taus = {t["system"]: (t["tau"], t["f1"]) for t in pool_run(cells.run_tau, tau_tasks, a.jobs, "tau")}
    sha.save()

    tasks = []
    for s in todo:
        per = idx.files[s]
        tau = taus.get(s, (None, None))[0]
        for d in [d for d in sources.DATASETS if d in per]:
            e = per[d]
            g = cells.gt_file(d)
            gs = sha(g)
            tasks.append({"system": s, "dataset": d, "pred": str(e.path), "pred_sha": e.sha256, "gt": str(g),
                          "gt_sha": gs, "tau": tau, "replicates": cells.REPLICATES,
                          "key": cells.cell_key(e.sha256, gs, tau, cells.REPLICATES),
                          "cache": str(cache / "cells" / s / f"{d}.json")})
    sha.save()
    tasks.sort(key=lambda t: -Path(t["pred"]).stat().st_size)
    print(f"\ncells ({len(tasks)})", flush=True)
    results = pool_run(cells.run, tasks, a.jobs, "cell")
    return write(a, idx, todo, taus, results)


def write(a, idx, todo, taus, results) -> int:
    out = a.out / "subset" if a.systems else a.out
    out = out / "plant_mean_pooled" if a.plant_mean == "pooled" else out
    out.mkdir(parents=True, exist_ok=True)
    order = {s: i for i, s in enumerate(todo)}
    dorder = {d: i for i, d in enumerate(sources.DATASETS)}
    results.sort(key=lambda r: (order[r["row"]["system"]], dorder[r["row"]["dataset"]]))
    rows, pairs, units, within = [], [], [], []
    for r in results:
        row = dict(r["row"], group=idx.groups[r["row"]["system"]])
        key = {"system": row["system"], "dataset": row["dataset"]}
        if row["dataset"] in sources.FIELD_DATASETS and r["pairs"]:
            extra, u, w = cells.field_summary(row["dataset"], r["pairs"], a.plant_mean)
            row.update(extra)
            units += [{**key, **x} for x in u]
            within += [{**key, **x} for x in w]
        row.update(pred=sources.rel(r["pred"], idx.root), pred_sha256=r["pred_sha256"],
                   gt=Path(r["gt"]).name, gt_sha256=r["gt_sha256"])
        rows.append(row)
        pairs += [{**key, **x} for x in r["pairs"]]
    cells_df = pd.DataFrame(rows)
    lead, tail = ["system", "dataset", "group", "tau"], ["pred", "pred_sha256", "gt", "gt_sha256"]
    cells_df = cells_df[lead + [c for c in cells_df.columns if c not in lead + tail] + tail]
    cells_df.to_csv(out / "cells.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "image_pairs.csv", index=False)
    pd.DataFrame(units).to_csv(out / "field_units.csv", index=False)
    pd.DataFrame(within).to_csv(out / "field_within_hybrid.csv", index=False)

    sysrows, mismatch = [], []
    for s in todo:
        have = [d for d in sources.DATASETS if ((cells_df.system == s) & (cells_df.dataset == d)).any()]
        w = sorted({x for e in idx.files[s].values() for x in e.weights})
        tau, f1 = taus.get(s, (None, None))
        stated = idx.taus.get(s)
        if tau is not None and stated is not None and abs(tau - stated) > 1e-9:
            mismatch.append(f"{s}: selected tau {tau}, system.json {stated}")
        sysrows.append({"system": s, "group": idx.groups[s], "folder": idx.folders[s], "tau": tau, "f1": f1,
                        "n_datasets": len(have), "missing": ", ".join(d for d in sources.DATASETS if d not in have),
                        "weights": " | ".join(sources.short(x) for x in w)})
    systems = pd.DataFrame(sysrows)
    systems.to_csv(out / "systems.csv", index=False)
    indexed = cells_df.set_index(["system", "dataset"])
    if not a.systems:
        seed_summary, seed_runs = tables.seeds(indexed)
        seed_summary.to_csv(out / "seeds_summary.csv", index=False)
        seed_runs.to_csv(out / "seeds_runs.csv", index=False)
        abl = tables.ablations(indexed, seed_summary)
        abl.to_csv(out / "ablations.csv", index=False)
        (out / "digest.md").write_text(tables.digest(systems, cells_df, seed_summary, abl, a.plant_mean))
    print(f"\nwrote {out}")
    if mismatch:
        print("!!! thresholds differ from system.json:\n" + "\n".join(mismatch))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
