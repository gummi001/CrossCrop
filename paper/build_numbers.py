"""LaTeX tables per system and dataset and the counts behind the paper's text, from the scorer's cells.csv."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "crosscrop"))
import config

RES = config.OUT / "scoring"
CELLS = RES / "cells.csv"
GEN, NUM = config.OUT / "paper" / "generated", config.OUT / "paper" / "numbers"

MIN_IMAGES_R2 = 10
SOURCE = ["IS-Train", "IS-Valid", "IS-Test-2024"]
FIELD = "IS-Test-2026"
IN_DOMAIN = SOURCE + [FIELD]
TARGET = ["T-ICSHB", "T-ICLSB", "T-DCSTW", "T-DFDW400", "T-ICSHP", "T-DSSS400", "T-DFDW200"]
SYSTEMS = {
    "M-R-CNN": "Mask R-CNN",
    "C-M-R-CNN": "CMRCNN",
    "YOLO26-Seg": "YOLO26x-Seg",
    "RF-DETR-Seg-xl": "RF-DETR-Seg",
    "SAM3": "SAM~3",
    "GDINO-SAM2.1": "G-DINO+SAM~2.1",
    "GTbox-SAM2.1": "GTbox+SAM~2.1",
}
E2E = list(SYSTEMS)[:-1]
DIAG = "GTbox-SAM2.1"
SHADE = r"\cellcolor{black!8}"
RHO: dict = {}
TWO_LINE = {"GDINO-SAM2.1": r"G-DINO+\\SAM~2.1", "GTbox-SAM2.1": r"GTbox+\\SAM~2.1"}
BLANK = r"$\emptyset$"
FEW_BLANKS = {"M-R-CNN", "SAM3", "GDINO-SAM2.1", "GTbox-SAM2.1"}


def load() -> pd.DataFrame:
    c = pd.read_csv(CELLS)
    c = c[c.system.isin(SYSTEMS) & c.dataset.isin(IN_DOMAIN + TARGET)].copy()
    assert len(c) == 77, len(c)
    c["r2_ok"] = c.r2.where(c.n_measured >= MIN_IMAGES_R2)
    return c.set_index(["dataset", "system"])


def cell(c, d, s, col):
    return c.loc[(d, s), col]


def fmt(x, nd, sign=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "$-$") if sign or x < 0 else s


def italic(s, sys_name):
    return rf"\textit{{{s}}}" if sys_name == DIAG else s


def numbers(c) -> dict:
    e = c.reset_index()
    e = e[e.system.isin(E2E)]
    tgt, src = e[e.dataset.isin(TARGET)], e[e.dataset.isin(IN_DOMAIN)]
    out = {"min_images_r2": MIN_IMAGES_R2, "cells_sha256": hashlib.sha256(CELLS.read_bytes()).hexdigest()}

    def neg(df):
        d = df.r2_ok.dropna()
        return f"{int((d < 0).sum())}/{len(d)}"

    out["negative_r2_all"] = neg(e)
    out["negative_r2_targets"] = neg(tgt)
    out["undefined_or_guarded"] = [f"{r.system}/{r.dataset} (n={r.n_measured})"
                                   for r in e.itertuples() if math.isnan(r.r2_ok)]
    out["blanks_targets"] = f"{int(tgt.blanks.sum())}/{int(tgt.n_images.sum())}"
    out["blanks_targets_pct"] = round(100 * tgt.blanks.sum() / tgt.n_images.sum(), 1)
    out["blanks_all"] = f"{int(e.blanks.sum())}/{int(e.n_images.sum())}"
    out["blanks_source"] = int(src.blanks.sum())
    out["blanks_by_system_targets"] = {SYSTEMS[s]: int(g.blanks.sum()) for s, g in tgt.groupby("system")}

    rows = []
    for d in IN_DOMAIN + TARGET:
        g = e[(e.dataset == d) & e.r2_ok.notna()]
        rho = spearmanr(g.AP_m, g.r2_ok).correlation
        ap_lead, r2_lead = g.loc[g.AP_m.idxmax()], g.loc[g.r2_ok.idxmax()]
        rows.append({"dataset": d, "n_systems": len(g), "rho": round(float(rho), 2),
                     "AP_leader": SYSTEMS[ap_lead.system], "R2_leader": SYSTEMS[r2_lead.system],
                     "R2_of_AP_leader": round(float(ap_lead.r2_ok), 2), "best_R2": round(float(r2_lead.r2_ok), 2),
                     "negative": int((g.r2_ok < 0).sum())})
    rho = pd.DataFrame(rows)
    out["per_dataset"] = rows
    out["median_rho_targets"] = round(float(rho[rho.dataset.isin(TARGET)].rho.median()), 2)
    out["median_rho_all"] = round(float(rho.rho.median()), 2)
    out["leaders_agree"] = f"{int((rho.AP_leader == rho.R2_leader).sum())}/{len(rho)}"
    t = rho[rho.dataset.isin(TARGET)]
    out["leaders_agree_targets"] = f"{int((t.AP_leader == t.R2_leader).sum())}/{len(t)}"
    out["r2_positive_2024_splits"] = bool((src[src.dataset.isin(SOURCE)].r2_ok > 0).all())
    out["targets_all_e2e_negative"] = rho[rho.dataset.isin(TARGET) & (rho.best_R2 < 0)].dataset.tolist()
    hi = tgt[tgt.AP_m >= 50].dropna(subset=["r2_ok"])
    out["target_cells_APm_ge_50"] = f"{int((hi.r2_ok < 0).sum())}/{len(hi)} negative"
    out["tau"] = {SYSTEMS[s]: round(float(c.xs(s, level="system").tau.iloc[0]), 2) for s in SYSTEMS}
    g = c.xs(DIAG, level="system").loc[TARGET]
    out["gtbox_bias_targets"] = [round(float(g.bias.min()), 1), round(float(g.bias.max()), 1)]
    pos = g[g.r2_ok > 0]
    out["gtbox_positive_r2_targets"] = {"n": len(pos), "bias": [round(float(pos.bias.min()), 1),
                                                                round(float(pos.bias.max()), 1)]}
    out["blanks_in_caption"] = {SYSTEMS[s]: {d: int(c.loc[(d, s), "blanks"]) for d in IN_DOMAIN + TARGET
                                             if c.loc[(d, s), "blanks"] > 0} for s in sorted(FEW_BLANKS)}
    return out


def table(c, cols, extra=None, skip=(), gaps=None) -> str:
    per = {s: [(lab, fn) for lab, fn in cols if (s, lab) not in skip] for s in SYSTEMS}
    gaps = gaps or ["4pt"] * (len(SYSTEMS) - 1)
    runs = ["r" * len(per[s]) for s in SYSTEMS]
    groups = runs[0] + "".join(rf" @{{\hspace{{{g}}}}} " + r for g, r in zip(gaps, runs[1:]))
    tail = r" @{\hspace{6pt}} r" if extra else ""
    lines = [rf"\begin{{tabular}}{{@{{}}l @{{\hspace{{5pt}}}} {groups}{tail}@{{}}}}", r"\toprule"]
    heads, rules, col = [], [], 2
    for s in SYSTEMS:
        n = len(per[s])
        name = TWO_LINE.get(s, SYSTEMS[s])
        name = rf"\begin{{tabular}}[b]{{@{{}}c@{{}}}}{name}\end{{tabular}}" if s in TWO_LINE else name
        name = rf"\textbf{{\textit{{{name}}}}}" if s == DIAG else rf"\textbf{{{name}}}"
        heads.append(rf"\multicolumn{{{n}}}{{c}}{{{name}}}")
        rules.append(rf"\cmidrule(lr){{{col}-{col + n - 1}}}")
        col += n
    lines += [" & " + " & ".join(heads) + (" & " if extra else "") + r" \\", "".join(rules)]
    lines.append(r"\textbf{Dataset} & " + " & ".join(lab for s in SYSTEMS for lab, _ in per[s])
                 + (" & " + extra[0] if extra else "") + r" \\")
    lines.append(r"\midrule")
    width = col - 1 + (1 if extra else 0)
    for band, color, sets in [("In-domain (maize)", "srcgray", IN_DOMAIN), ("Cross-crop", "heldblue", TARGET)]:
        lines.append(rf"\multicolumn{{{width}}}{{@{{}}l}}{{\colorbox{{{color}}}{{\textit{{{band}}}}}}} \\")
        for d in sets:
            name = d + (r"$^{\dagger}$" if d == "IS-Train" else "")
            vals = [fn(d, s) for s in SYSTEMS for _, fn in per[s]] + ([extra[1](d)] if extra else [])
            lines.append(name + " & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def seeds_table(nums) -> tuple:
    res = RES
    allc = pd.read_csv(CELLS).set_index(["system", "dataset"])
    s = pd.read_csv(res / "seeds_summary.csv")
    a = pd.read_csv(res / "ablations.csv")
    s = s[(s.metric == "r2") & (s.block == "paper target")]
    a = a[(a.metric == "r2") & (a.block == "paper target") & (a.kind == "system")]

    def guard(system, d, v):
        if pd.isna(system) or pd.isna(v) or (system, d) not in allc.index:
            return float("nan")
        return v if allc.loc[(system, d), "n_measured"] >= MIN_IMAGES_R2 else float("nan")

    rows, out = [], {}
    for comp in SYSTEMS:
        g = s[s.component == comp]
        seeds = {r.dataset: [guard(getattr(r, f"seed{k}_system"), r.dataset, getattr(r, f"seed{k}")) for k in (1, 2, 3)]
                 for r in g.itertuples()}
        full = {d: v for d, v in seeds.items() if all(not math.isnan(x) for x in v)}
        neg3 = sum(all(x < 0 for x in v) for v in full.values())
        stable = sum(all(x < 0 for x in v) or all(x >= 0 for x in v) for v in full.values())
        rec = {"negative_all_seeds": f"{neg3}/{len(full)}", "sign_stable": f"{stable}/{len(full)}"}
        cells = [str(neg3) + "/" + str(len(full)), f"{stable}/{len(full)}"]
        for recipe in ("commonaug", "noaug"):
            x = a[(a.component == comp) & (a.recipe == recipe)]
            beyond = defined = neg = n_val = 0
            for r in x.itertuples():
                v = guard(r.system, r.dataset, r.value)
                pv = guard(r.pair, r.dataset, r.pair_value)
                if not math.isnan(v):
                    n_val += 1
                    neg += v < 0
                if r.dataset in full and not math.isnan(v) and not math.isnan(pv):
                    defined += 1
                    beyond += abs(v - pv) > (max(full[r.dataset]) - min(full[r.dataset]))
            rec[recipe] = {"system": x.system.iloc[0], "beyond_seed_range": f"{beyond}/{defined}",
                           "negative": f"{neg}/{n_val}"}
            cells += [f"{beyond}/{defined}", f"{neg}/{n_val}"]
        runs = [[seeds[d][k] for d in seeds] for k in range(3)]
        for recipe in ("commonaug", "noaug"):
            x = a[(a.component == comp) & (a.recipe == recipe)]
            runs.append([guard(r.system, r.dataset, r.value) for r in x.itertuples()])
        rec["max_positive_targets_any_run"] = max(sum(v >= 0 for v in run if not math.isnan(v)) for run in runs)
        out[SYSTEMS[comp]] = rec
        name = SYSTEMS[comp] if comp != DIAG else rf"\textit{{{SYSTEMS[comp]}}}"
        rows.append(name + " & " + " & ".join(cells) + r" \\")
    body = "\n".join([
        r"\begin{tabular}{@{}l rr rr rr@{}}", r"\toprule",
        r" & \multicolumn{2}{c}{\textbf{Three seeds}} & \multicolumn{2}{c}{\textbf{Common aug.}} & "
        r"\multicolumn{2}{c}{\textbf{No aug.}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"\textbf{System} & Neg. & Stable & Shift & Neg. & Shift & Neg. \\", r"\midrule"] + rows
        + [r"\bottomrule", r"\end{tabular}"])
    return body, out


def tables(c) -> dict:
    def ap(col):
        return lambda d, s: italic(f"{cell(c, d, s, col):.1f}", s)

    def r2(d, s):
        v = cell(c, d, s, "r2_ok")
        txt = italic(fmt(v, 2), s)
        return SHADE + txt if not math.isnan(v) and v < 0 else txt

    def bias(d, s):
        return italic(fmt(cell(c, d, s, "bias"), 1, sign=True), s)

    def blanks(d, s):
        return italic(str(int(cell(c, d, s, "blanks"))), s)

    def mdape(d, s):
        v = cell(c, d, s, "mdape")
        if math.isnan(v):
            return "--"
        lo, hi = cell(c, d, s, "mdape_lo"), cell(c, d, s, "mdape_hi")
        return italic(rf"\bci{{{v:.1f}}}{{{lo:.1f}}}{{{hi:.1f}}}", s)

    def prec(col):
        return lambda d, s: italic(fmt(cell(c, d, s, col), 2), s)

    return {
        "tab_ap": table(c, [(r"AP\textsuperscript{m}", ap("AP_m")), (r"AP\textsuperscript{b}", ap("AP_b")),
                            (r"AR\textsuperscript{m}", ap("AR_m"))], extra=(r"$\rho$", lambda d: fmt(RHO[d], 2)),
                        skip={(DIAG, r"AP\textsuperscript{b}")}, gaps=["7pt"] * 6),
        "tab_deployment": table(c, [(r"$R^2$", r2), (r"$B$", bias), (BLANK, blanks)],
                                skip={(s, BLANK) for s in FEW_BLANKS}, gaps=["4pt"] * 4 + ["8pt"] * 2),
        "tab_mdape": table(c, [("MdAPE", mdape), (r"$R^2$", r2)]),
        "tab_precision": table(c, [("0.30", prec("Prec30")), ("0.50", prec("Prec50")), ("0.70", prec("Prec70"))]),
    }


def main() -> int:
    global RES, CELLS, GEN, NUM
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=RES)
    ap.add_argument("--out", type=Path, default=GEN.parent)
    a = ap.parse_args()
    RES, CELLS, GEN, NUM = a.results, a.results / "cells.csv", a.out / "generated", a.out / "numbers"
    c = load()
    GEN.mkdir(parents=True, exist_ok=True)
    NUM.mkdir(parents=True, exist_ok=True)
    nums = numbers(c)
    RHO.update({r["dataset"]: r["rho"] for r in nums["per_dataset"]})
    seeds_body, nums["seeds"] = seeds_table(nums)
    (NUM / "numbers.json").write_text(json.dumps(nums, indent=1) + "\n")
    md = ["# Paper numbers", "", f"Source: `{CELLS.name}` (sha256 {nums['cells_sha256'][:12]}…). "
          f"R2 needs at least {MIN_IMAGES_R2} measured images.", ""]
    for k, v in nums.items():
        if k in ("per_dataset", "cells_sha256"):
            continue
        md.append(f"- **{k}**: {v}")
    pd_rows = nums["per_dataset"]
    md += ["", "| " + " | ".join(pd_rows[0]) + " |", "|" + "---|" * len(pd_rows[0])]
    md += ["| " + " | ".join(str(v) for v in r.values()) + " |" for r in pd_rows]
    (NUM / "numbers.md").write_text("\n".join(md) + "\n")
    frags = tables(c)
    frags["tab_seeds"] = seeds_body
    for k, v in frags.items():
        (GEN / f"{k}.tex").write_text(v + "\n")
    print((NUM / "numbers.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
