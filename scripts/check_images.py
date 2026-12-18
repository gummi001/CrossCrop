"""Verify downloaded test-set images against the manifest hashes and copy them into data/images/<dataset>/."""
import argparse
import csv
import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crosscrop"))
import config


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify downloaded target images against the manifest and copy them "
                                             "into <data>/images/<dataset>/.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--source-dir", type=Path, required=True, help="folder holding the images, searched recursively")
    ap.add_argument("--data", type=Path, default=config.DATA)
    a = ap.parse_args()
    if not a.source_dir.is_dir():
        raise SystemExit(f"no folder {a.source_dir}")
    rows =[r for r in csv.DictReader(open(a.data / "metadata" / "image_manifest.csv")) if r["dataset"] == a.dataset]
    if not rows:
        raise SystemExit(f"{a.dataset} is not in the manifest")
    wanted = {}
    for r in rows:
        wanted.setdefault(r["sha256"], []).append(r["basename"])
    found = {}
    for p in sorted(a.source_dir.rglob("*")):
        if p.is_file():
            h = sha256(p)
            if h in wanted:
                found.setdefault(h, p)
    out = a.data / "images" / a.dataset
    for h, p in found.items():
        for name in wanted[h]:
            dest = out / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists() or dest.resolve() != p.resolve():
                shutil.copy2(p, dest)
    missing = [n for h in wanted if h not in found for n in wanted[h]]
    print(f"{a.dataset}: {len(rows) - len(missing)}/{len(rows)} images verified, in {out}")
    if missing:
        print(f"  {len(missing)} not found: {', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''}")
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
