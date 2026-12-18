"""Mask decoding and one-to-one matching, shared by the AP, coverage and precision steps."""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
from pycocotools import mask as mask_utils
from scipy.optimize import linear_sum_assignment

import config


def to_rle(segmentation, height: int, width: int):
    if not segmentation:
        return None

    if isinstance(segmentation, list):
        rles = mask_utils.frPyObjects(segmentation, height, width)
        return mask_utils.merge(rles)

    if isinstance(segmentation, dict):
        counts = segmentation["counts"]
        if isinstance(counts, list):
            return mask_utils.frPyObjects(segmentation, height, width)
        return {
            "size": [int(segmentation["size"][0]), int(segmentation["size"][1])],
            "counts": counts.encode("utf-8") if isinstance(counts, str) else counts,
        }

    raise TypeError(f"unrecognised segmentation encoding: {type(segmentation)}")


def mask_iou_matrix(pred_rles, gt_rles) -> np.ndarray:
    if not pred_rles or not gt_rles:
        return np.zeros((len(pred_rles), len(gt_rles)), dtype=np.float64)

    return np.asarray(
        mask_utils.iou(pred_rles, gt_rles, [0] * len(gt_rles)), dtype=np.float64
    ).reshape(len(pred_rles), len(gt_rles))


def box_iou_matrix(pred_boxes, gt_boxes) -> np.ndarray:
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros((len(pred_boxes), len(gt_boxes)), dtype=np.float64)
    return np.asarray(
        mask_utils.iou(
            [list(map(float, b)) for b in pred_boxes],
            [list(map(float, b)) for b in gt_boxes],
            [0] * len(gt_boxes),
        ),
        dtype=np.float64,
    ).reshape(len(pred_boxes), len(gt_boxes))


def greedy_match(iou: np.ndarray, order: np.ndarray, iou_threshold: float):
    if iou.size == 0:
        return {}

    taken = np.zeros(iou.shape[1], dtype=bool)
    matches: dict[int, int] = {}

    for p in order:
        row = iou[p].copy()
        row[taken] = -1.0
        g = int(row.argmax())
        if row[g] >= iou_threshold:
            matches[int(p)] = g
            taken[g] = True

    return matches


def prepare_split(model: str, split: str, iou_kind: str = "mask",
                  min_score: float = 0.0) -> list[dict]:
    with open(config.gt_path(split)) as fh:
        gt = json.load(fh)
    with open(config.pred_path(model, split)) as fh:
        preds = json.load(fh)

    frames = {im["id"]: (im["height"], im["width"]) for im in gt["images"]}

    gt_by_image = defaultdict(list)
    for ann in gt["annotations"]:
        if ann["image_id"] not in frames or ann.get("area", 0) <= 0:
            continue
        if not ann.get("segmentation"):
            continue
        gt_by_image[ann["image_id"]].append(ann)

    pred_by_image = defaultdict(list)
    for p in preds:
        if p["image_id"] in frames and p.get("segmentation") and p["score"] >= min_score:
            pred_by_image[p["image_id"]].append(p)

    entries = []
    for image_id, (height, width) in frames.items():
        gts = gt_by_image.get(image_id, [])
        dts = sorted(pred_by_image.get(image_id, []), key=lambda p: -p["score"])

        gt_rles = [to_rle(a["segmentation"], height, width) for a in gts]
        dt_rles = [to_rle(p["segmentation"], height, width) for p in dts]

        if iou_kind == "mask":
            iou = mask_iou_matrix(dt_rles, gt_rles)
        elif iou_kind == "box":
            iou = box_iou_matrix([p["bbox"] for p in dts], [a["bbox"] for a in gts])
        else:
            raise ValueError(f"iou_kind must be 'mask' or 'box', got {iou_kind!r}")

        entries.append({
            "image_id": image_id,
            "n_gt": len(gts),
            "scores": np.asarray([p["score"] for p in dts], dtype=np.float64),
            "iou": iou,
            "gt_areas": np.asarray([mask_utils.area(r) for r in gt_rles], dtype=np.float64),
            "pred_areas": np.asarray([mask_utils.area(r) for r in dt_rles], dtype=np.float64),
            "gt_annotations": gts,
            "predictions": dts,
        })

    return entries


def hungarian_match(iou: np.ndarray, iou_threshold: float):
    if iou.size == 0:
        return {}
    rows, cols = linear_sum_assignment(-iou)
    return {int(r): int(c) for r, c in zip(rows, cols) if iou[r, c] >= iou_threshold}


def counts_at_threshold(
    per_image, score_threshold: float, iou_threshold: float
) -> tuple[int, int, int]:
    tp = fp = fn = 0
    for entry in per_image:
        keep = np.flatnonzero(entry["scores"] >= score_threshold)
        n_gt = entry["n_gt"]

        if keep.size == 0:
            fn += n_gt
            continue

        iou = entry["iou"][keep]
        order = np.argsort(-entry["scores"][keep], kind="stable")
        matches = greedy_match(iou, order, iou_threshold)

        tp += len(matches)
        fp += keep.size - len(matches)
        fn += n_gt - len(matches)

    return tp, fp, fn


def per_image_counts(per_image, thresholds, iou_threshold: float) -> np.ndarray:
    out = np.zeros((len(per_image), len(thresholds), 3), dtype=np.int64)

    for i, entry in enumerate(per_image):
        n_gt = entry["n_gt"]
        for j, tau in enumerate(thresholds):
            keep = np.flatnonzero(entry["scores"] >= tau)
            if keep.size == 0:
                out[i, j] = (0, 0, n_gt)
                continue
            order = np.argsort(-entry["scores"][keep], kind="stable")
            matches = greedy_match(entry["iou"][keep], order, iou_threshold)
            tp = len(matches)
            out[i, j] = (tp, keep.size - tp, n_gt - tp)

    return out


def f1_from_counts(counts: np.ndarray) -> np.ndarray:
    tp = counts[..., 0].astype(np.float64)
    fp = counts[..., 1].astype(np.float64)
    fn = counts[..., 2].astype(np.float64)
    denominator = 2 * tp + fp + fn
    return np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator > 0)


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1
