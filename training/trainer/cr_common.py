from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import cr_aug
from cr_registry import (CHECKS_DIR, DATASETS, GT_FILENAME, HERE, PRED, ROOT, RUNS_DIR, SCRIPTS, SMOKE_DIR,
                         get_run)

FROZEN = HERE / "FROZEN.sha256"
CHECKPOINT_SUFFIXES = (".pth", ".pt", ".ckpt", ".pkl", ".safetensors", ".bin")
problems: list[str] = []


def step(msg: str) -> None:
    print(f"=== {time.strftime('%F %T')} {msg}", flush=True)


def ok(msg: str) -> None:
    print(f"  ok    {msg}", flush=True)


def info(msg: str) -> None:
    print(f"  info  {msg}", flush=True)


def bad(msg: str) -> None:
    problems.append(msg)
    print(f"!!! {msg}", flush=True)


def stop(msg: str, code: int = 2):
    print(f"!!! {msg}", flush=True)
    raise SystemExit(code)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def parse_args(description: str, extra=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--run-id", required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="login node, no GPU, no training writes")
    g.add_argument("--smoke", action="store_true", help="a few steps into trained/smoke/<run id>/")
    g.add_argument("--infer-only", action="store_true", help="predict with the weights recorded in DONE")
    if extra:
        extra(ap)
    args = ap.parse_args()
    args.mode = "check" if args.check else "smoke" if args.smoke else "infer" if args.infer_only else "full"
    return args


class Ctx:
    def __init__(self, run_id: str, mode: str, component: str):
        self.run = get_run(run_id)
        if self.run["component"] != component:
            stop(f"{run_id} belongs to {self.run['component']}, not this trainer ({component})")
        self.mode = mode
        self.run_id, self.recipe, self.seed = run_id, self.run["recipe"], self.run["seed"]
        base = SMOKE_DIR if mode == "smoke" else RUNS_DIR
        self.dir = base / run_id
        self.train_dir, self.weights_dir = self.dir / "train", self.dir / "weights"
        self.meta_path, self.done_path, self.infer_done_path = (self.dir / "run_meta.json", self.dir / "DONE",
                                                                self.dir / "INFER_DONE")
        self.trained_path = self.dir / "TRAINED"
        self.pred_root = self.dir / "predictions" if mode == "smoke" else PRED
        self.datasets = ["IS-Test"] if mode == "smoke" else list(DATASETS)
        self.aug = cr_aug.spec(self.recipe)

    def pred_json(self, system: str, ds: str) -> Path:
        return self.pred_root / system / f"{ds}.json"

    def dataset_json(self, ds: str) -> Path:
        src = ROOT / "datasets" / ds / GT_FILENAME
        if self.mode != "smoke":
            return src
        out = self.dir / "subsets" / f"{ds}_1img.json"
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            coco = json.load(open(src))
            first = coco["images"][0]
            coco["images"] = [first]
            coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] == first["id"]]
            json.dump(coco, open(out, "w"))
        return out

    def image_dir(self, ds: str) -> Path:
        return ROOT / "datasets" / ds / "images"


def check_frozen(strict: bool) -> None:
    if not FROZEN.exists():
        (stop if strict else info)(f"{FROZEN.name} missing: scripts are not frozen yet")
        return
    changed = []
    for line in FROZEN.read_text().splitlines():
        if not line.strip():
            continue
        want, name = line.split(maxsplit=1)
        p = HERE / name.strip().lstrip("*")
        if not p.exists() or sha256_file(p) != want:
            changed.append(name)
    if changed:
        (stop if strict else bad)(f"files differ from {FROZEN.name}: {', '.join(changed)}")
    else:
        ok(f"scripts match {FROZEN.name}")


def script_hashes() -> dict:
    return {p.name: sha256_file(p) for p in sorted(HERE.glob("*"))
            if p.suffix in (".py", ".sh", ".sbatch") and not p.name.startswith(".")}


def versions(modules=("torch",)) -> dict:
    out = {"python": platform.python_version()}
    for m in modules:
        try:
            mod = __import__(m)
            out[m] = getattr(mod, "__version__", "?")
            if m == "torch":
                out["cuda"] = mod.version.cuda
        except Exception as e:
            out[m] = f"unavailable: {type(e).__name__}"
    return out


def gpu_report() -> list[str]:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        return [l.strip() for l in r.stdout.splitlines() if l.strip()]
    except Exception:
        return []


def start(ctx: Ctx, modules=("torch",), allow_resume: bool = False) -> str:
    if ctx.mode == "check":
        return "check"
    if ctx.mode == "full":
        check_frozen(strict=True)
    if ctx.mode == "smoke" and ctx.dir.exists():
        shutil.rmtree(ctx.dir)
    if ctx.done_path.exists():
        step(f"{ctx.run_id} already trained (DONE); training is skipped")
        return "trained"
    if ctx.mode == "infer":
        stop(f"--infer-only needs {ctx.done_path}")
    if ctx.trained_path.exists():
        step(f"{ctx.run_id}: training finished earlier ({ctx.trained_path.name}); only selection and the weights copy "
             f"are left, nothing is retrained")
        return "select"
    if ctx.train_dir.exists() and any(ctx.train_dir.iterdir()):
        has_ckpt = any(f.is_file() and f.suffix in CHECKPOINT_SUFFIXES for f in ctx.train_dir.rglob("*"))
        if has_ckpt and allow_resume and ctx.mode == "full":
            step(f"{ctx.run_id}: resuming its own unfinished training in {ctx.train_dir}")
            update_meta(ctx, resumed=(read_meta(ctx).get("resumed") or []) + [
                {"job_id": os.environ.get("SLURM_JOB_ID"), "host": socket.gethostname(), "at": time.strftime("%F %T")}])
            return "resume"
        if has_ckpt:
            stop(f"{ctx.train_dir} holds checkpoints of an unfinished run and there is no TRAINED or DONE. Nothing is "
                 f"trained twice: move {ctx.dir} to {ctx.dir.name}.failed_<job id> and resubmit.", 3)
        aside = ctx.train_dir.with_name(f"train.aborted_{time.strftime('%Y%m%d-%H%M%S')}")
        ctx.train_dir.rename(aside)
        info(f"{ctx.train_dir} held no checkpoint (the last job failed before saving any); kept as {aside.name}")
    for s in ctx.run["systems"]:
        p = ctx.pred_root / s
        if ctx.mode == "full" and p.exists() and any(p.iterdir()):
            stop(f"{p} already has files but {ctx.run_id} was never trained: old or foreign predictions", 3)
    if ctx.mode == "full":
        ctx.dir.parent.mkdir(parents=True, exist_ok=True)
        free_gb = shutil.disk_usage(ctx.dir.parent).free / 1e9
        if free_gb < ctx.run["disk_gb"]:
            stop(f"{free_gb:.0f} GB free on scratch, {ctx.run_id} needs {ctx.run['disk_gb']} GB; nothing was started "
                 f"(cr_cleanup.py lists what can go)", 5)
    ctx.train_dir.mkdir(parents=True, exist_ok=True)
    ctx.weights_dir.mkdir(parents=True, exist_ok=True)
    meta = {**{k: ctx.run[k] for k in ("run_id", "component", "recipe", "seed", "systems", "pairs_with", "env")},
            "mode": ctx.mode, "augmentation": ctx.aug, "scripts_sha256": script_hashes(),
            "site_env_sha256": sha256_file(HERE / "cr_site.env") if (HERE / "cr_site.env").exists() else None,
            "job_id": os.environ.get("SLURM_JOB_ID"), "host": socket.gethostname(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "gpus": gpu_report(),
            "versions": versions(modules), "started": time.strftime("%F %T"), "argv": sys.argv}
    write_meta(ctx, meta)
    step(f"{ctx.run_id}: {ctx.recipe}, seed {ctx.seed}, mode {ctx.mode}, dir {ctx.dir}")
    return "train"


def mark_trained(ctx: Ctx, **fields) -> None:
    rec = {"finished": time.strftime("%F %T"), "job_id": os.environ.get("SLURM_JOB_ID"), **fields}
    json.dump(rec, open(ctx.trained_path, "w"), indent=2, default=str)
    update_meta(ctx, training_finished=rec)
    step(f"{ctx.run_id}: training finished; {ctx.trained_path.name} written")


def read_meta(ctx: Ctx) -> dict:
    return json.load(open(ctx.meta_path)) if ctx.meta_path.exists() else {}


def write_meta(ctx: Ctx, meta: dict) -> None:
    ctx.dir.mkdir(parents=True, exist_ok=True)
    tmp = ctx.meta_path.with_suffix(".tmp")
    json.dump(meta, open(tmp, "w"), indent=2, default=str)
    tmp.replace(ctx.meta_path)


def update_meta(ctx: Ctx, **fields) -> dict:
    meta = read_meta(ctx)
    meta.update(fields)
    write_meta(ctx, meta)
    return meta


def finish_training(ctx: Ctx, weights: Path, selection_rule: str, extra_files=(), **fields) -> dict:
    weights = Path(weights)
    if not weights.exists():
        stop(f"selected weights {weights} do not exist")
    dst = ctx.weights_dir / weights.name
    if weights.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(weights, dst)
        files = sorted(p for p in dst.rglob("*") if p.is_file())
        digest = {str(p.relative_to(ctx.weights_dir)): sha256_file(p) for p in files}
        main_sha = hashlib.sha256(json.dumps(digest, sort_keys=True).encode()).hexdigest()
    else:
        shutil.copy2(weights, dst)
        digest = {dst.name: sha256_file(dst)}
        main_sha = digest[dst.name]
    for f in extra_files:
        f = Path(f)
        shutil.copy2(f, ctx.weights_dir / f.name)
        digest[f.name] = sha256_file(ctx.weights_dir / f.name)
    done = {"run_id": ctx.run_id, "weights": str(dst), "weights_sha256": main_sha, "source": str(weights),
            "files_sha256": digest, "selection_rule": selection_rule, "finished": time.strftime("%F %T"),
            **fields}
    update_meta(ctx, trained=done)
    json.dump(done, open(ctx.done_path, "w"), indent=2, default=str)
    step(f"{ctx.run_id} trained; weights {dst.name} sha256 {main_sha[:12]}")
    return done


def done_info(ctx: Ctx) -> dict:
    if not ctx.done_path.exists():
        stop(f"{ctx.done_path} missing")
    return json.load(open(ctx.done_path))


def paper_meta(system: str, ds: str) -> dict:
    p = PRED / system / f"{ds}_meta.json"
    return json.load(open(p)) if p.exists() else {}


def check_prediction_files(ctx: Ctx, system: str, sha_key: str, sha: str, export_keys=(),
                           paper_system: str | None = None) -> int:
    good = 0
    for ds in ctx.datasets:
        pj, mj = ctx.pred_json(system, ds), ctx.pred_json(system, ds).with_name(f"{ds}_meta.json")
        if not (pj.exists() and mj.exists()):
            bad(f"{system}/{ds}: prediction or meta missing")
            continue
        m = json.load(open(mj))
        if m.get(sha_key) != sha:
            bad(f"{system}/{ds}: {sha_key} {str(m.get(sha_key))[:12]} != run weights {sha[:12]}")
            continue
        ref = paper_meta(paper_system, ds) if paper_system else {}
        if paper_system and not ref:
            bad(f"{system}/{ds}: no paper {paper_system}/{ds}_meta.json to compare the export settings with")
            continue
        diff = [k for k in export_keys if k in ref and m.get(k) != ref.get(k)]
        if diff:
            bad(f"{system}/{ds}: export settings differ from {paper_system}: "
                + ", ".join(f"{k}={m.get(k)!r} vs {ref.get(k)!r}" for k in diff))
            continue
        good += 1
    return good


def finish_inference(ctx: Ctx, counts: dict) -> None:
    expected = len(ctx.datasets)
    if all(n == expected for n in counts.values()) and not problems:
        json.dump({"systems": counts, "datasets": ctx.datasets, "finished": time.strftime("%F %T")},
                  open(ctx.infer_done_path, "w"), indent=2)
        step(f"{ctx.run_id}: " + ", ".join(f"{s} {n}/{expected}" for s, n in counts.items()) + " checked")
    else:
        stop(f"{ctx.run_id}: predictions incomplete or inconsistent: {counts}, {len(problems)} problem(s)", 4)


def free_gpu(label: str) -> None:
    import gc
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
        info(f"{label}: GPU memory after cleanup {torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated, "
             f"{torch.cuda.memory_reserved() / 2**30:.1f} GiB reserved")


def env_python(env: str) -> list:
    if os.environ.get("CONDA_DEFAULT_ENV") == env:
        return [sys.executable]
    return [os.environ.get("CONDA_EXE", "conda"), "run", "--no-capture-output", "-n", env, "python"]


def run_cmd(cmd: list, log: Path | None = None, env: dict | None = None, cwd: Path | None = None) -> int:
    info(" ".join(str(c) for c in cmd)[:400])
    full_env = {**os.environ, **(env or {})}
    if log is None:
        return subprocess.run([str(c) for c in cmd], env=full_env, cwd=cwd).returncode
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab") as f:
        return subprocess.run([str(c) for c in cmd], env=full_env, cwd=cwd, stdout=f, stderr=subprocess.STDOUT).returncode


def dump_samples(ctx: Ctx, samples: list[dict], tag: str = "train_aug", out_dir: Path | None = None) -> list[Path]:
    import cv2
    import numpy as np
    out_dir = Path(out_dir) if out_dir else ctx.dir / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, s in enumerate(samples):
        img = np.asarray(s["image"])
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img[..., ::-1].copy()
        masks, boxes = s.get("masks"), s.get("boxes")
        for m in ([] if masks is None else masks):
            cs, _ = cv2.findContours(np.asarray(m, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cs, -1, (0, 255, 255), 1)
        for b in ([] if boxes is None else boxes):
            x0, y0, x1, y1 = [int(round(v)) for v in b]
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255), 1)
        if s.get("note"):
            cv2.putText(img, str(s["note"])[:80], (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        p = out_dir / f"{tag}_{i:02d}.png"
        cv2.imwrite(str(p), img)
        paths.append(p)
    info(f"wrote {len(paths)} augmented samples to {out_dir}")
    return paths


def write_check_report(run_id: str, lines: list[str]) -> None:
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    (CHECKS_DIR / f"{run_id}.txt").write_text("\n".join(lines) + "\n")


def exit_code() -> int:
    if problems:
        print(f"!!! {len(problems)} problem(s)", flush=True)
        return 1
    return 0


__all__ = ["Ctx", "PRED", "ROOT", "SCRIPTS", "DATASETS", "GT_FILENAME", "parse_args", "start", "finish_training",
           "done_info", "check_prediction_files", "finish_inference", "run_cmd", "dump_samples", "step", "ok",
           "info", "bad", "stop", "sha256_file", "update_meta", "read_meta", "paper_meta", "check_frozen",
           "exit_code", "versions", "write_check_report", "mark_trained", "env_python", "free_gpu"]
