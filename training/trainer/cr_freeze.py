import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "FROZEN.sha256"


def code_files() -> list[Path]:
    return sorted(p for p in HERE.iterdir()
                  if p.is_file() and p.suffix in (".py", ".sh", ".sbatch") and not p.name.startswith("."))


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    if "--verify" not in sys.argv:
        FROZEN.write_text("".join(f"{sha256(p)}  {p.name}\n" for p in code_files()))
        print(f"wrote {FROZEN} ({len(code_files())} files)")
        return 0
    if not FROZEN.exists():
        print(f"!!! {FROZEN.name} missing")
        return 1
    listed = dict(line.split()[::-1] for line in FROZEN.read_text().splitlines() if line.strip())
    current = {p.name: sha256(p) for p in code_files()}
    changed = sorted(n for n in listed if current.get(n) != listed[n])
    unlisted = sorted(set(current) - set(listed))
    for n in changed:
        print(f"!!! changed or missing since freeze: {n}")
    for n in unlisted:
        print(f"!!! not in {FROZEN.name}: {n}")
    if changed or unlisted:
        return 1
    print(f"  ok    {len(listed)} files match {FROZEN.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
