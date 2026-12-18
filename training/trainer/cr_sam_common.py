from __future__ import annotations

import contextlib
import difflib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import cr_common as cc
from cr_registry import HERE, PRED, ROOT, SCRIPTS, check_names, check_scratch

LANES = (("T-ICSHB", "IS-Valid", "IS-Test", "T-DCSTW"),
         ("IS-Train", "T-ICLSB", "T-DFDW400", "T-ICSHP", "T-DSSB400", "T-DFDW200", "IS-Test-2026", "IS-Ext-2026"))
CHECKED_TOO = ("num_images", "category_id")
COMPOSE_TARGET = "ComposeAPI"


def _content(line: str) -> bool:
    s = line.strip()
    return bool(s) and not s.startswith("#")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def block(lines: list[str], k: int) -> tuple[int, int]:
    ki, hi = _indent(lines[k]), k + 1
    for i in range(k + 1, len(lines)):
        if not _content(lines[i]):
            continue
        ind = _indent(lines[i])
        if ind > ki or (ind == ki and lines[i].lstrip().startswith("- ")):
            hi = i + 1
        else:
            break
    return k + 1, hi


def key_line(lines: list[str], dotted: str) -> int:
    lo, hi, k = 0, len(lines), -1
    for part in dotted.split("."):
        child, found = None, []
        for i in range(lo, hi):
            if not _content(lines[i]):
                continue
            ind = _indent(lines[i])
            child = ind if child is None else child
            if ind == child and re.match(rf"{re.escape(part)}:(\s|$)", lines[i].lstrip()):
                found.append(i)
        if len(found) != 1:
            raise KeyError(f"{dotted}: {len(found)} lines hold {part!r}")
        k = found[0]
        lo, hi = block(lines, k)
    return k


def _scalar(line: str):
    m = re.match(r"^(\s*[^\s:]+:\s+)(\S+)(.*)$", line.rstrip("\n"))
    if not m:
        raise ValueError(f"not a scalar line: {line.rstrip()}")
    return m


def value(lines: list[str], dotted: str) -> str:
    return _scalar(lines[key_line(lines, dotted)]).group(2)


def set_value(lines: list[str], dotted: str, new, expect=None) -> None:
    i = key_line(lines, dotted)
    m = _scalar(lines[i])
    if expect is not None and m.group(2) != str(expect):
        raise ValueError(f"paper config has {dotted}: {m.group(2)}, expected {expect}")
    lines[i] = f"{m.group(1)}{new}{m.group(3)}\n"


def list_items(lines: list[str], lo: int, hi: int) -> list[tuple[int, int]]:
    starts, d = [], None
    for i in range(lo, hi):
        if not _content(lines[i]):
            continue
        ind, s = _indent(lines[i]), lines[i].lstrip()
        if d is None:
            d = ind
        if ind == d and s.startswith("- "):
            starts.append(i)
        elif ind <= d:
            raise ValueError(f"line {i + 1} is not part of the list: {lines[i].rstrip()}")
    return list(zip(starts, starts[1:] + [hi]))


def target(line: str) -> str:
    m = re.match(r"^\s*- _target_:\s*(\S+)\s*$", line)
    if not m:
        raise ValueError(f"list item does not start with _target_: {line.rstrip()}")
    return m.group(1)


def short(t: str) -> str:
    return t.rsplit(".", 1)[-1]


def compose_items(lines: list[str], list_key: str) -> tuple[list[tuple[str, list[str]]], int, int]:
    s, e = list_items(lines, *block(lines, key_line(lines, list_key)))[0]
    if short(target(lines[s])) != COMPOSE_TARGET:
        raise ValueError(f"{list_key} does not open with {COMPOSE_TARGET}")
    inner = _indent(lines[s]) + 2
    t = [i for i in range(s, e) if _indent(lines[i]) == inner and re.match(r"transforms:\s*$", lines[i].lstrip())]
    if len(t) != 1:
        raise ValueError(f"{list_key}: no single transforms key in the {COMPOSE_TARGET}")
    lo, hi = block(lines, t[0])
    return [(target(lines[a]), lines[a:b]) for a, b in list_items(lines, lo, hi)], lo, hi


def aug_item(cls: str, params: dict, like: list[str]) -> tuple[str, list[str]]:
    d = " " * _indent(like[0])
    out = [f"{d}- _target_: {cls}\n"] + [f"{d}  {k}: {v}\n" for k, v in params.items()]
    return cls, out + (["\n"] if not like[-1].strip() else [])


def reindent(item: list[str], like: list[str]) -> list[str]:
    shift = _indent(like[0]) - _indent(item[0])
    if shift < 0 and any(_content(l) and _indent(l) < -shift for l in item):
        raise ValueError("cannot dedent item")
    return [(" " * shift + l if shift >= 0 else l[-shift:]) if _content(l) else l for l in item]


def allowed_lines(lines: list[str], keys, list_key: str | None) -> tuple[set[int], tuple[int, int] | None]:
    idx = {key_line(lines, k) for k in keys}
    span = None
    if list_key:
        _, lo, hi = compose_items(lines, list_key)
        span = (lo, hi)
        idx |= set(range(lo, hi))
    return idx, span


def diff(paper: str, gen: str, allowed: set[int], span) -> tuple[list[str], list[str]]:
    a, b = paper.splitlines(), gen.splitlines()
    out, outside = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        out += [f"  - {i + 1:4d}  {a[i]}" for i in range(i1, i2)] + [f"  + {j + 1:4d}  {b[j]}" for j in range(j1, j2)]
        inside = all(i in allowed for i in range(i1, i2)) if i2 > i1 else bool(span and span[0] <= i1 <= span[1])
        if not inside:
            outside.append(f"paper lines {i1 + 1}-{max(i1 + 1, i2)} changed outside the allowed keys")
    return out, outside


def with_header(text: str, header: str) -> str:
    return text if "@package _global_" in "".join(text.splitlines(True)[:3]) else header + text


def write_if_changed(path: Path, text: str) -> None:
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def resolvers(register) -> None:
    from omegaconf import OmegaConf
    if not OmegaConf.has_resolver("times"):
        register()


def compose(module: str, name: str):
    from hydra import compose as hydra_compose, initialize_config_module
    from hydra.core.global_hydra import GlobalHydra
    GlobalHydra.instance().clear()
    initialize_config_module(module, version_base="1.2")
    return hydra_compose(config_name=name)


def flatten(x, prefix: str = "") -> dict:
    if isinstance(x, dict):
        items = ((f"{prefix}.{k}" if prefix else str(k), v) for k, v in x.items())
    elif isinstance(x, list):
        items = ((f"{prefix}[{i}]", v) for i, v in enumerate(x))
    else:
        return {prefix: x}
    out = {}
    for k, v in items:
        out.update(flatten(v, k))
    return out


def tree_diff(paper: dict, gen: dict, allowed) -> tuple[list[str], list[str]]:
    a, b = flatten(paper), flatten(gen)
    changed = sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))
    ok = lambda k: any(k == p or k.startswith(p + ".") or k.startswith(p + "[") for p in allowed)
    return changed, [k for k in changed if not ok(k)]


def check_config(cfg, paper_path: Path, allowed, transforms_key: str) -> list:
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    changed, outside = tree_diff(OmegaConf.to_container(OmegaConf.load(paper_path), resolve=False),
                                 OmegaConf.to_container(cfg, resolve=False), allowed)
    cc.info("keys that differ from the paper config (OmegaConf): "
            + ", ".join(sorted({k.split("[")[0] for k in changed})))
    for k in outside:
        cc.bad(f"generated config changes {k}")
    OmegaConf.to_container(cfg, resolve=True)
    cc.ok("every interpolation resolves")
    ts = instantiate(OmegaConf.select(cfg, transforms_key))
    cc.ok(f"Hydra instantiates {transforms_key}; the pipeline as it will run:")
    for line in describe(ts):
        print(line, flush=True)
    return ts


def describe(ts, pad: str = "    ") -> list[str]:
    out = []
    for t in ts:
        name = f"{type(t).__module__}.{type(t).__name__}"
        if hasattr(t, "transforms"):
            out += [f"{pad}{name}:"] + describe(t.transforms, pad + "  ")
        else:
            out.append(f"{pad}{name} {({k: v for k, v in vars(t).items() if not k.startswith('_')})}")
    return out


def compose_list(ts) -> list:
    if type(ts[0]).__name__ != COMPOSE_TARGET:
        raise ValueError("training list does not open with ComposeAPI")
    return list(ts[0].transforms)


def apply(ts, dp):
    for t in ts:
        dp = t(dp, epoch=0)
    return dp


def unnormalize(t, mean, std):
    import torch
    m = torch.tensor([float(x) for x in mean])[:, None, None]
    s = torch.tensor([float(x) for x in std])[:, None, None]
    return ((t * s + m).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()


def train_env() -> dict:
    rest = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    return {"PYTHONPATH": os.pathsep.join([str(HERE)] + rest)}


def check_train_import(cwd: Path) -> None:
    r = subprocess.run([sys.executable, "-c", "import cr_sam_transforms as t; print(t.__file__)"], cwd=cwd,
                       env={**os.environ, **train_env()}, capture_output=True, text=True)
    got = r.stdout.strip()
    if r.returncode == 0 and Path(got).resolve() == (HERE / "cr_sam_transforms.py").resolve():
        cc.ok(f"train.py's environment imports cr_sam_transforms from {HERE}")
    else:
        cc.bad(f"train.py's environment cannot import cr_sam_transforms from {HERE}: {got or r.stderr[-300:]}")


def same_dir(module_file: str, want: Path) -> bool:
    return Path(module_file).parent.exists() and want.exists() and os.path.samefile(Path(module_file).parent, want)


def keep_config(ctx, path: Path) -> Path:
    kept = ctx.dir / path.name
    shutil.copy2(path, kept)
    return kept


def mark_trained(ctx, kept: Path) -> None:
    cc.mark_trained(ctx, config=str(kept), config_sha256=cc.sha256_file(kept),
                    checkpoints=str(ctx.train_dir / "checkpoints"))


def trained_config(ctx) -> Path:
    rec = json.load(open(ctx.trained_path))
    kept = Path(rec["config"])
    if not kept.is_file() or cc.sha256_file(kept) != rec["config_sha256"]:
        cc.stop(f"{kept} is not the config {ctx.run_id} was trained with (sha256 {rec['config_sha256'][:12]})")
    return kept


def check_state(ctx) -> None:
    ckpts = ctx.train_dir.is_dir() and any(f.suffix in cc.CHECKPOINT_SUFFIXES for f in ctx.train_dir.rglob("*"))
    if ctx.done_path.exists():
        cc.info(f"{ctx.run_id} is trained (DONE); a job only predicts what is missing")
    elif ctx.trained_path.exists():
        cc.info(f"{ctx.run_id} finished training (TRAINED); a job selects and copies the weights, nothing is retrained")
    elif ckpts:
        cc.bad(f"{ctx.train_dir} holds checkpoints of an unfinished run: move {ctx.dir} aside before submitting")
    elif ctx.train_dir.is_dir() and any(ctx.train_dir.iterdir()):
        cc.info(f"{ctx.train_dir} holds no checkpoint; the next job moves it aside and trains")
    own = (*(f"{PRED / s} " for s in ctx.run["systems"]), f"{ROOT / 'replicates' / ctx.run_id} ")
    problems = check_names() + [p for p in check_scratch() if p.startswith(own)]
    for p in problems:
        cc.bad(p)
    if not problems:
        cc.ok("the plan's names are unique and this run's run and prediction ids are free on scratch")


def checkpoint_info(path: Path) -> dict:
    import torch
    c = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    return {"epoch": c.get("epoch"), "steps": c.get("steps"),
            "time_elapsed_h": round((c.get("time_elapsed") or 0) / 3600, 3)}


def seed_overlap(seed: int, others, epochs: int, gpus: int) -> bool:
    mine = {(seed + r) * epochs for r in range(gpus)}
    return any(mine & {(o + r) * epochs for r in range(gpus)} for o in others if o != seed)


@contextlib.contextmanager
def tee():
    buf, out = io.StringIO(), sys.stdout

    class _Tee:
        def write(self, s):
            out.write(s)
            buf.write(s)

        def flush(self):
            out.flush()

    with contextlib.redirect_stdout(_Tee()):
        yield buf


def gpus(ctx) -> list[str]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    ids = [g.strip() for g in raw.split(",") if g.strip()]
    if len(ids) != ctx.run["gpus"]:
        cc.stop(f"{ctx.run_id} needs {ctx.run['gpus']} GPUs from Slurm, CUDA_VISIBLE_DEVICES is {raw!r}")
    return ids


def paper_settings(system: str, ds: str, flags: dict) -> dict | None:
    m = cc.paper_meta(system, ds)
    return {k: m[k] for k in flags} if all(k in m for k in flags) else None


def paper_args(system: str, ds: str, flags: dict) -> list[str]:
    s = paper_settings(system, ds, flags)
    if s is None:
        cc.stop(f"{PRED / system / f'{ds}_meta.json'} is missing or lacks one of {list(flags)}: "
                f"the paper export settings for {ds} are unknown")
    return [a for k, v in s.items() for a in (flags[k], str(v))]


def check_paper_settings(system: str, flags: dict, datasets) -> None:
    missing = [ds for ds in datasets if paper_settings(system, ds, flags) is None]
    (cc.bad if missing else cc.ok)(f"paper {system} export settings ({', '.join(flags)}) read for "
                                   f"{len(datasets) - len(missing)}/{len(datasets)} datasets"
                                   + (f"; missing or incomplete meta for {missing}" if missing else ""))


def split(datasets) -> list[list[str]]:
    return [[d for d in lane if d in datasets] for lane in LANES]


def run_lanes(lanes: list[list[tuple[list, str]]], gpu_ids: list[str], log_dir: Path) -> list[str]:
    failed = []

    def lane(i):
        log = log_dir / f"infer_gpu{gpu_ids[i]}.log"
        for cmd, label in lanes[i]:
            if cc.run_cmd(cmd, log=log, env={"CUDA_VISIBLE_DEVICES": gpu_ids[i]}, cwd=SCRIPTS) != 0:
                failed.append(f"{label} failed on GPU {gpu_ids[i]} (see {log})")

    threads = [threading.Thread(target=lane, args=(i,)) for i in range(len(lanes))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return failed


def pending(ctx, system: str, ds: str, sha_key: str, sha: str) -> bool:
    pj = ctx.pred_json(system, ds)
    mj = pj.with_name(f"{ds}_meta.json")
    if not mj.exists():
        return True
    got = json.load(open(mj)).get(sha_key)
    if got != sha:
        cc.stop(f"{mj} was made by {str(got)[:12]}, not by this run's {sha[:12]}: foreign predictions")
    return not pj.exists()


def export_keys(ctx, keys) -> tuple:
    return tuple(k for k in keys if not (ctx.mode == "smoke" and k == "num_images"))
