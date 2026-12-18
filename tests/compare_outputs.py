"""Compare every CSV, LaTeX table and numbers file of a fresh run with reference/."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOL = 1e-9


def compare(a: pd.DataFrame, b: pd.DataFrame) -> str:
    if list(a.columns) != list(b.columns):
        return f"columns differ: {sorted(set(a.columns) ^ set(b.columns))}"
    if len(a) != len(b):
        return f"{len(a)} rows vs {len(b)}"
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            close = np.isclose(x.to_numpy(float), y.to_numpy(float), rtol=TOL, atol=TOL, equal_nan=True)
        else:
            close = x.fillna("").astype(str).to_numpy() == y.fillna("").astype(str).to_numpy()
        if not close.all():
            i = int(np.flatnonzero(~close)[0])
            return f"{c} differs, first at row {i}: {x.iloc[i]!r} vs {y.iloc[i]!r}"
    return ""


def compare_csv(new: Path, ref: Path) -> str:
    a, b = pd.read_csv(new), pd.read_csv(ref)
    why = compare(a, b)
    if why and list(a.columns) == list(b.columns) and len(a) == len(b):
        keys = [c for c in a.columns if not pd.api.types.is_float_dtype(a[c])]
        if keys and not compare(a.sort_values(keys, ignore_index=True), b.sort_values(keys, ignore_index=True)):
            return ""
    return why


def lf(p: Path) -> str:
    return p.read_bytes().decode().replace("\r\n", "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare a fresh run with the reference tables.")
    ap.add_argument("outputs", type=Path)
    ap.add_argument("reference", type=Path)
    a = ap.parse_args()
    bad = n = 0
    for ref in sorted(p for p in a.reference.rglob("*") if p.suffix in {".csv", ".tex", ".md"}):
        rel = ref.relative_to(a.reference)
        if rel.parts[0] == "precomputed" or ref.name == "README.md":
            continue
        new = a.outputs / rel
        n += 1
        if not new.exists():
            print(f"MISSING  {rel}")
            bad += 1
            continue
        why = compare_csv(new, ref) if ref.suffix == ".csv" else ("" if lf(new) == lf(ref) else "text differs")
        print(f"{'DIFFERS ' if why else 'same    '} {rel}{'  ' + why if why else ''}")
        bad += bool(why)
    print(f"\n{n - bad}/{n} files reproduce")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
