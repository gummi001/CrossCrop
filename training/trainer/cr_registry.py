"""Training runs: the one list every script reads, and the naming rules (README.md).

    python trainer/cr_registry.py list            # the 20 runs in submission order
    python trainer/cr_registry.py show <run id>   # one run as JSON
    python trainer/cr_registry.py collisions      # refuse if any new id already exists on scratch
    python trainer/cr_registry.py ids [first last] # run ids in order, for the shell scripts
    python trainer/cr_registry.py field <run id> <key>
    python trainer/cr_registry.py plan            # run id, GPUs, lane, runs it needs (for cr_submit.sh)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

def site_path(name: str) -> Path:
    value = os.environ.get(name)
    return Path(value) if value else Path(f"/{name}_is_not_set")


ROOT = site_path("CROSSCROP_ROOT")


def require_root() -> None:
    if not os.environ.get("CROSSCROP_ROOT"):
        raise SystemExit("!!! CROSSCROP_ROOT is not set: source trainer/cr_site.env first")
SCRIPTS = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
CR = ROOT / "trained"
RUNS_DIR, SMOKE_DIR, CHECKS_DIR = CR / "runs", CR / "smoke", CR / "checks"
PRED = ROOT / "predictions"
GT_FILENAME = os.environ.get("CROSSCROP_GT_FILENAME", "_annotations.coco.checked.json")

PAPER_DATASETS = ["IS-Train", "IS-Valid", "IS-Test", "T-ICSHB", "T-ICLSB", "T-DCSTW",
                  "T-DFDW400", "T-ICSHP", "T-DSSB400", "T-DFDW200"]
FIELD_DATASETS = ["IS-Test-2026", "IS-Ext-2026"]
DATASETS = PAPER_DATASETS + FIELD_DATASETS

RECIPES = ("paper", "commonaug", "noaug")

COMPONENTS = {
    "M-R-CNN":        dict(trainer="cr_d2.py", env="stomata_d2", gpus=1, hours=6, paper_seed=42, disk_gb=30,
                           paper_weights="M-R-CNN", paper_system="M-R-CNN", ablation_ref="M-R-CNN"),
    "C-M-R-CNN":      dict(trainer="cr_d2.py", env="stomata_d2", gpus=1, hours=14, paper_seed=42, disk_gb=40,
                           paper_weights="C-M-RCNN", paper_system="C-M-R-CNN", ablation_ref="C-M-R-CNN"),
    "YOLO26-Seg":     dict(trainer="cr_yolo.py", env="stomata_yolo", gpus=2, hours=4, paper_seed=0, disk_gb=30,
                           paper_weights="YOLO26-Seg", paper_system="YOLO26-Seg", ablation_ref="YOLO26-Seg-s0"),
    "RF-DETR-Seg-xl": dict(trainer="cr_rfdetr.py", env="rtdetrseg", gpus=1, hours=10, paper_seed=None,
                           ablation_seed=1, disk_gb=30, paper_weights="RF-DETR-Seg", paper_system="RF-DETR-Seg-xl",
                           ablation_ref="RF-DETR-Seg-xl-s1"),
    "SAM3":           dict(trainer="cr_sam3.py", env="sam3", gpus=2, hours=4, paper_seed=123, disk_gb=350,
                           paper_weights="SAM3", paper_system="SAM3", ablation_ref="SAM3"),
    "GDINO":          dict(trainer="cr_gdino.py", env="sam3", gpus=1, hours=14, paper_seed=42, disk_gb=30,
                           paper_weights="GDINO-SB", paper_system="GDINO-SAM2.1", ablation_ref="GDINO-SAM2.1"),
    "SAM2.1":         dict(trainer="cr_sam21.py", env="sam21", gpus=2, hours=14, paper_seed=123, disk_gb=20,
                           paper_weights="SAM2.1", paper_system="GTbox-SAM2.1", ablation_ref="GTbox-SAM2.1"),
}

JOINT_DECODER = {"GDINO-s1": "SAM2.1-s1", "GDINO-s2": "SAM2.1-s3"}
EARLIER_DECODERS = {"SAM2.1-s1": "sam21_logs/crosscrop_sam21_s1"}


def decoder_checkpoint(decoder_run: str) -> tuple[Path, Path]:
    if decoder_run in EARLIER_DECODERS:
        d = ROOT.parent / EARLIER_DECODERS[decoder_run]
        return d / "checkpoints" / "checkpoint.pt", d / "done"
    done = RUNS_DIR / decoder_run / "DONE"
    return Path(json.load(open(done))["weights"]) if done.exists() else RUNS_DIR / decoder_run / "weights", done

EXISTING_PREDICTIONS = {
    "M-R-CNN", "C-M-R-CNN", "YOLO26-Seg", "RF-DETR-Seg", "RF-DETR-Seg-xl", "SAM3", "GDINO-SAM2.1", "GTbox-SAM2.1",
    "M-R-CNN-s1", "M-R-CNN-s2", "M-R-CNN-photo-s1", "M-R-CNN-photo-s2", "M-R-CNN-photo-s42", "M-R-CNN-target",
    "RF-DETR-Seg-xl-s1", "RF-DETR-Seg-xl-s2", "SAM3-s1", "SAM3-s3",
    "YOLO26-Seg-s0", "YOLO26-Seg-s1", "YOLO26-Seg-nohsv-s0", "YOLO26-Seg-nohsv-s1",
    "GDINO-SAM2.1-s1", "GTbox-SAM2.1-s1", "GDINO-SAM2.1-nojitter-s123", "GTbox-SAM2.1-nojitter-s123",
}
EXISTING_RUNS = {
    "M-R-CNN-s1", "M-R-CNN-s2", "M-R-CNN-photo-s1", "M-R-CNN-photo-s2", "M-R-CNN-photo-s42",
    "RF-DETR-Seg-xl-s1", "RF-DETR-Seg-xl-s2", "SAM3-s1", "SAM3-s3",
    "YOLO26-Seg-s0", "YOLO26-Seg-s1", "YOLO26-Seg-nohsv-s0", "YOLO26-Seg-nohsv-s1",
    "SAM2.1-s1", "SAM2.1-nojitter-s123",
}

ABLATION_ORDER = ["M-R-CNN", "C-M-R-CNN", "YOLO26-Seg", "RF-DETR-Seg-xl", "SAM3", "GDINO", "SAM2.1"]
SEED_RUNS = [("C-M-R-CNN", 1), ("GDINO", 1), ("YOLO26-Seg", 3), ("SAM2.1", 3), ("C-M-R-CNN", 2), ("GDINO", 2),
             ("RF-DETR-Seg-xl", 3)]


def run_id(component: str, recipe: str, seed: int) -> str:
    if component not in COMPONENTS or recipe not in RECIPES:
        raise ValueError(f"unknown component/recipe {component}/{recipe}")
    return f"{component}{'' if recipe == 'paper' else '-' + recipe}-s{seed}"


def ablation_seed(component: str) -> int:
    c = COMPONENTS[component]
    return c["paper_seed"] if c["paper_seed"] is not None else c["ablation_seed"]


PAPER_IS_NOAUG = {"GDINO"}


def systems(component: str, recipe: str, seed: int) -> list[str]:
    rid = run_id(component, recipe, seed)
    if component == "GDINO":
        return [f"{rid}-SAM2.1"] + ([f"{rid}-{JOINT_DECODER[rid]}"] if rid in JOINT_DECODER else [])
    if component == "SAM2.1":
        out = [f"GDINO-{rid}", f"GTbox-{rid}"]
        if recipe != "paper" and not (recipe == "noaug" and "GDINO" in PAPER_IS_NOAUG):
            out.append(f"{run_id('GDINO', recipe, ablation_seed('GDINO'))}-{rid}")
        return out
    return [rid]


def _build() -> list[dict]:
    plan = [(c, "paper", s) for c, s in SEED_RUNS]
    for recipe in ("commonaug", "noaug"):
        plan += [(c, recipe, ablation_seed(c)) for c in ABLATION_ORDER
                 if not (recipe == "noaug" and c in PAPER_IS_NOAUG)]
    late = ("SAM2.1", "commonaug", ablation_seed("SAM2.1"))
    plan = [x for x in plan if x != late] + [late]
    runs = []
    for i, (c, recipe, seed) in enumerate(plan, 1):
        rid = run_id(c, recipe, seed)
        comp = COMPONENTS[c]
        runs.append({
            "order": i, "run_id": rid, "component": c, "recipe": recipe, "seed": seed,
            "trainer": comp["trainer"], "env": comp["env"], "gpus": comp["gpus"], "hours": comp["hours"],
            "disk_gb": comp["disk_gb"], "systems": systems(c, recipe, seed),
            "paper_weights": str(ROOT / "model_weights" / comp["paper_weights"]),
            "pairs_with": comp["paper_system"] if recipe == "paper" else comp["ablation_ref"],
            "run_dir": str(RUNS_DIR / rid),
        })
    return runs


RUNS = _build()
BY_ID = {r["run_id"]: r for r in RUNS}


def needs(rid: str) -> list[str]:
    r, out = BY_ID[rid], []
    if JOINT_DECODER.get(rid) in BY_ID:
        out.append(JOINT_DECODER[rid])
    if r["component"] == "SAM2.1" and r["recipe"] != "paper":
        joint = run_id("GDINO", r["recipe"], ablation_seed("GDINO"))
        if joint in BY_ID:
            out.append(joint)
    return out


def lanes() -> dict[str, str]:
    out, hours = {}, {"A": 0, "B": 0}
    for r in RUNS:
        if r["gpus"] == 2:
            out[r["run_id"]] = "C"
        else:
            lane = min(hours, key=lambda k: (hours[k], k))
            out[r["run_id"]] = lane
            hours[lane] += r["hours"]
    return out


def get_run(rid: str) -> dict:
    if rid not in BY_ID:
        raise SystemExit(f"!!! {rid} is not in the run registry; `cr_registry.py list` shows the 20 ids")
    return BY_ID[rid]


def check_names() -> list[str]:
    problems = []
    ids = [r["run_id"] for r in RUNS]
    sys_ids = [s for r in RUNS for s in r["systems"]]
    if len(set(ids)) != len(ids):
        problems.append("duplicate run ids in the plan")
    if len(set(sys_ids)) != len(sys_ids):
        problems.append("duplicate prediction ids in the plan")
    problems += [f"run id {i} already used by an earlier run" for i in ids if i in EXISTING_RUNS]
    problems += [f"prediction id {s} already used by an earlier run" for s in sys_ids if s in EXISTING_PREDICTIONS]
    if len(RUNS) != 20:
        problems.append(f"{len(RUNS)} runs planned, expected 20")
    return problems


def check_scratch() -> list[str]:
    problems = []
    for r in RUNS:
        rd = Path(r["run_dir"])
        for s in r["systems"]:
            p = PRED / s
            if p.exists() and any(p.iterdir()) and not (rd / "DONE").exists():
                problems.append(f"{p} has files but {r['run_id']} has no DONE: old or foreign predictions")
        legacy = ROOT / "replicates" / r["run_id"]
        if legacy.exists():
            problems.append(f"{legacy} exists from an earlier round with the same name")
    return problems


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "list"
    if cmd == "list":
        for r in RUNS:
            print(f"{r['order']:>2}  {r['run_id']:<30} {r['recipe']:<9} seed {r['seed']:<4} "
                  f"{r['gpus']} GPU  ~{r['hours']:>2} h  -> {', '.join(r['systems'])}")
        print(f"   total ~{sum(r['hours'] for r in RUNS)} h one after the other")
        return 0
    if cmd == "show":
        print(json.dumps(get_run(argv[2]), indent=2))
        return 0
    if cmd == "collisions":
        require_root()
        problems = check_names() + check_scratch()
        for p in problems:
            print(f"!!! {p}")
        print(f"collision check: {len(problems)} problem(s)")
        return 1 if problems else 0
    if cmd == "ids":
        lo, hi = (int(argv[2]), int(argv[3])) if len(argv) > 3 else (1, len(RUNS))
        print(" ".join(r["run_id"] for r in RUNS if lo <= r["order"] <= hi))
        return 0
    if cmd == "plan":
        lane = lanes()
        for r in RUNS:
            print(f"{r['run_id']} {r['gpus']} {lane[r['run_id']]} {','.join(needs(r['run_id'])) or '-'}")
        return 0
    if cmd == "field":
        print(get_run(argv[2])[argv[3]])
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
