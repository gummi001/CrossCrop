"""Index the downloaded prediction files by system and dataset, with their file and checkpoint hashes."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crosscrop"))
import config

DATASETS = list(config.DATASETS)
FIELD_DATASETS = [config.FIELD_SPLIT]
TARGETS = list(config.TARGET_SPLITS)

WEIGHT_KEYS = ("weights_sha256", "checkpoint_sha256", "finetuned_checkpoint_sha256", "base_weights_sha256",
               "sam2_checkpoint_sha256", "gdino_sha256")


class ShaCache:
    def __init__(self, path: Path | None):
        self.path, self.data = path, {}
        if path and path.is_file():
            self.data = json.load(open(path))

    def __call__(self, f: Path) -> str:
        st = f.stat()
        key = str(f.resolve())
        hit = self.data.get(key)
        if hit and hit[0] == st.st_size and hit[1] == st.st_mtime_ns:
            return hit[2]
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 22), b""):
                h.update(block)
        self.data[key] = [st.st_size, st.st_mtime_ns, h.hexdigest()]
        return self.data[key][2]

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            json.dump(self.data, open(self.path, "w"), indent=0, sort_keys=True)


@dataclass
class Entry:
    path: Path
    sha256: str
    weights: set = field(default_factory=set)


@dataclass
class Index:
    root: Path
    files: dict = field(default_factory=dict)
    groups: dict = field(default_factory=dict)
    folders: dict = field(default_factory=dict)
    taus: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)

    def systems(self) -> list[str]:
        return sorted(self.files)

    def path(self, system: str, dataset: str) -> Path | None:
        e = self.files.get(system, {}).get(dataset)
        return e.path if e else None


def weights_of(meta: Path):
    if not meta.is_file():
        return None
    m = json.load(open(meta))
    return tuple(sorted((k, str(m[k])) for k in WEIGHT_KEYS if m.get(k))) or None


def build(root: Path, sha: ShaCache) -> Index:
    idx = Index(root=Path(root))
    for sj in sorted(idx.root.glob("*/*/*/system.json")):
        d = sj.parent
        if d.relative_to(idx.root).parts[0] == "tta":
            continue
        rec = json.load(open(sj))
        name = rec["system"]
        if name in idx.files:
            idx.errors.append(f"{name}: in {idx.folders[name]} and {d.relative_to(idx.root)}")
            continue
        idx.groups[name] = d.relative_to(idx.root).parts[0]
        idx.folders[name] = str(d.relative_to(idx.root))
        idx.taus[name] = rec.get("tau")
        per = idx.files[name] = {}
        for ds in DATASETS:
            f = d / f"{ds}.json"
            if f.is_file():
                w = weights_of(d / f"{ds}_meta.json")
                per[ds] = Entry(path=f, sha256=sha(f), weights={w} if w else set())
    return idx


def rel(p, root: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return Path(p).name


def short(ident) -> str:
    return ",".join(f"{k.replace('_sha256', '')}={v[:12]}" for k, v in ident) if ident else ""
