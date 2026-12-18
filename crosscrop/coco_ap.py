"""COCO mask AP50:95, AP50, AP75, box AP50:95 and mask AR for every system and dataset."""
from __future__ import annotations

import contextlib
import gc
import io
import json

import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

import config

METRICS = ["AP_m", "AP50_m", "AP75_m", "AP_b", "AR_m"]


def clip_bbox(bbox, width, height):
    x, y, w, h = (float(v) for v in bbox)
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(float(width), x + w), min(float(height), y + h)
    return [x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)]


def load_gt(split: str) -> COCO:
    with open(config.gt_path(split)) as fh:
        raw = json.load(fh)
    frames = {im["id"]: (im["width"], im["height"]) for im in raw["images"]}

    usable = [a for a in raw["annotations"]
              if a.get("area", 0) > 0 and a.get("segmentation")]
    for ann in usable:
        w, h = frames[ann["image_id"]]
        ann["bbox"] = clip_bbox(ann["bbox"], w, h)
        ann.setdefault("iscrowd", 0)

    raw["annotations"] = usable
    if not raw.get("categories"):
        raw["categories"] = [{"id": 1, "name": "stomata", "supercategory": "none"}]

    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = raw
        coco.createIndex()
    coco.n_dropped = len(raw["annotations"]) - len(usable)
    return coco


def summarize(ev: COCOeval, max_det: int) -> tuple[float, float, float, float]:
    precision, recall = ev.eval["precision"], ev.eval["recall"]
    area, dets = 0, ev.params.maxDets.index(max_det)

    def mean(v):
        v = v[v > -1]
        return float(v.mean()) if v.size else float("nan")

    return (mean(precision[:, :, :, area, dets]),
            mean(precision[0, :, :, area, dets]),
            mean(precision[5, :, :, area, dets]),
            mean(recall[:, :, area, dets]))


def evaluate(gt: COCO, model: str, split: str, iou_type: str, max_det: int):
    with open(config.pred_path(model, split)) as fh:
        dets = [d for d in json.load(fh) if d["image_id"] in set(gt.getImgIds())]
    if not dets:
        return (float("nan"),) * 4, 0

    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, iouType=iou_type)
        ev.params.maxDets = [1, 10, max_det]
        ev.params.catIds = sorted({a["category_id"] for a in gt.dataset["annotations"]})
        ev.evaluate()
        ev.accumulate()
        out = summarize(ev, max_det)

    n = len(dets)
    del ev, dt, dets
    gc.collect()
    return out, n


def main() -> int:
    rows = []
    for split in config.ANALYSIS_SPLITS:
        gt = load_gt(split)
        max_det = config.maxdets(split)
        n_ref, n_img = len(gt.getAnnIds()), len(gt.getImgIds())
        print(f"[{split}] {n_img} images, {n_ref} usable instances, maxDets={max_det}")

        for model in config.ALL_MODELS:
            (ap_m, ap50, ap75, ar_m), n_det = evaluate(gt, model, split, "segm", max_det)
            (ap_b, _, _, _), _ = evaluate(gt, model, split, "bbox", max_det)
            rows.append({
                "split": split, "model": model, "max_det": max_det,
                "n_images": n_img, "n_reference": n_ref, "n_detections": n_det,
                "AP_m": ap_m, "AP50_m": ap50, "AP75_m": ap75,
                "AP_b": ap_b, "AR_m": ar_m,
                "deployment": ("human-in-the-loop"
                               if model in config.HUMAN_IN_LOOP_MODELS else "end-to-end"),
            })
            print(f"    {model:<15}AP_m={ap_m:.4f}  AP50={ap50:.4f}  AP75={ap75:.4f}  "
                  f"AP_b={ap_b:.4f}  AR={ar_m:.4f}  ({n_det:,} dets)")
        del gt
        gc.collect()

    frame = pd.DataFrame(rows)
    frame["split"] = pd.Categorical(frame["split"], config.DISPLAY_ORDER, ordered=True)
    frame["model"] = pd.Categorical(frame["model"], config.ALL_MODELS, ordered=True)
    frame = frame.sort_values(["split", "model"])
    config.CSV_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(config.CSV_DIR / "coco_ap.csv", index=False)
    print(f"\nwrote {config.CSV_DIR / 'coco_ap.csv'} ({len(frame)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
