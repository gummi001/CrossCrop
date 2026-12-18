"""Paths, dataset names, maxDets and the systems' fixed thresholds, shared by every script."""
from __future__ import annotations

import csv
import json
import os
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def env_dir(var: str, default: str) -> Path:
    p = Path(os.environ.get(var) or default)
    return p if p.is_absolute() else REPO / p


DATA = env_dir("CROSSCROP_DATA", "data")
OUT = env_dir("CROSSCROP_OUT", "outputs")
ANNOTATION_DIR = DATA / "annotations"
PREDICTION_DIR = DATA / "predictions"
CSV_DIR = OUT / "csv"

SOURCE_SPLITS = ["IS-Train", "IS-Valid", "IS-Test-2024"]
FIELD_SPLIT = "IS-Test-2026"
IN_DOMAIN_SPLITS = SOURCE_SPLITS + [FIELD_SPLIT]
TARGET_SPLITS = ["T-ICSHB", "T-ICLSB", "T-DCSTW", "T-DFDW400", "T-ICSHP", "T-DSSS400", "T-DFDW200"]
DATASETS = IN_DOMAIN_SPLITS + TARGET_SPLITS
ANALYSIS_SPLITS = SOURCE_SPLITS + TARGET_SPLITS
DISPLAY_ORDER = ANALYSIS_SPLITS

END_TO_END_MODELS = ["M-R-CNN", "C-M-R-CNN", "YOLO26-Seg", "RF-DETR-Seg", "SAM3", "GDINO-SAM2.1"]
HUMAN_IN_LOOP_MODELS = ["GTbox-SAM2.1"]
ALL_MODELS = END_TO_END_MODELS + HUMAN_IN_LOOP_MODELS
SYSTEM = {"RF-DETR-Seg": "RF-DETR-Seg-xl"}

PROTOCOL_B_BOX_IOU = 0.50
MAXDETS_BY_SPLIT = {s: 100 for s in DATASETS} | {"T-DFDW200": 300}
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 42


def maxdets(split: str) -> int:
    return MAXDETS_BY_SPLIT[split]


def gt_path(split: str) -> Path:
    return ANNOTATION_DIR / f"{split}.coco.json"


@lru_cache(maxsize=None)
def folders(group: str = "") -> dict:
    out = {}
    for r in csv.DictReader(open(PREDICTION_DIR / "predictions_index.csv")):
        tta = r["folder"].startswith("tta/")
        if (group and r["folder"].startswith(group + "/")) or (not group and not tta):
            out[r["system"]] = r["folder"]
    return out


def system_dir(model: str, group: str = "") -> Path:
    return PREDICTION_DIR / folders(group)[SYSTEM.get(model, model)]


def pred_path(model: str, split: str) -> Path:
    return system_dir(model) / f"{split}.json"


@lru_cache(maxsize=None)
def thresholds() -> dict:
    return {m: json.load(open(system_dir(m) / "system.json"))["tau"] for m in ALL_MODELS}
