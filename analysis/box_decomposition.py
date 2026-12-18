"""Same stomata, different boxes: G-DINO+SAM 2.1 against GTbox+SAM 2.1, which share one SAM 2.1 checkpoint."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crosscrop"))
import config
HERE = config.OUT / "analysis"
HERE.mkdir(parents=True, exist_ok=True)
import matching

IOU = 0.50
STEPS = ["end_to_end", "found_own_box", "found_ref_box", "all_ref_box"]


def r2(p, a):
    return float(1 - ((p - a) ** 2).sum() / ((a - a.mean()) ** 2).sum()) if len(a) >= 2 else np.nan


def gtbox_areas(split):
    out = {}
    gt = json.load(open(config.gt_path(split)))
    frames = {im["id"]: (im["width"], im["height"]) for im in gt["images"]}
    for e in matching.prepare_split("GTbox-SAM2.1", split, iou_kind="box", min_score=0.0):
        width, height = frames[e["image_id"]]
        report_boxes = []
        for a in e["gt_annotations"]:
            x, y, w, h = a["bbox"]
            x = min(max(0, x), width); y = min(max(0, y), height)
            report_boxes.append([x, y, max(0, min(w, width - x)), max(0, min(h, height - y))])
        iou = matching.box_iou_matrix([p["bbox"] for p in e["predictions"]], report_boxes)
        pairs = matching.hungarian_match(iou, 0.99999)
        if len(pairs) != e["n_gt"]:
            raise ValueError(f"Incomplete reference-prompt identities: {split}/{e['image_id']}")
        for pi, gi in pairs.items():
            out[e["gt_annotations"][gi]["id"]] = e["pred_areas"][pi]
    return out


def main() -> int:
    tau = dict(config.thresholds())["GDINO-SAM2.1"]
    rows = []
    for split in ["IS-Test-2024"] + config.TARGET_SPLITS:
        ref_box = gtbox_areas(split)
        gt = json.load(open(config.gt_path(split)))
        frames = {im["id"]: (im["width"], im["height"]) for im in gt["images"]}
        mask_ratios, box_ratios = [], []
        per, no_match, no_ref, blank = [], 0, 0, 0
        for e in matching.prepare_split("GDINO-SAM2.1", split, iou_kind="box", min_score=tau):
            if e["n_gt"] == 0:
                continue
            if e["scores"].size == 0:
                blank += 1
                continue
            pairs = matching.hungarian_match(e["iou"], IOU)
            ids = [a["id"] for a in e["gt_annotations"]]
            if any(i not in ref_box for i in ids):
                no_ref += 1
                continue
            if not pairs:
                no_match += 1
                continue
            own = np.array([e["pred_areas"][d] for d in pairs])
            refb = np.array([ref_box[ids[g]] for g in pairs.values()])
            mask_ratios.extend((own / refb).tolist())
            width, height = frames[e["image_id"]]
            for pi, gi in pairs.items():
                pb = e["predictions"][pi]["bbox"]
                x, y, w, h = e["gt_annotations"][gi]["bbox"]
                rw = min(width, max(0, x + w)) - min(width, max(0, x))
                rh = min(height, max(0, y + h)) - min(height, max(0, y))
                box_ratios.append(pb[2] * pb[3] / (rw * rh))
            per.append({"truth": e["gt_areas"].mean(), "end_to_end": e["pred_areas"].mean(),
                        "found_own_box": own.mean(), "found_ref_box": refb.mean(),
                        "all_ref_box": np.mean([ref_box[i] for i in ids]),
                        "coverage": len(pairs) / e["n_gt"]})
        d = pd.DataFrame(per)
        row = {"split": split, "images": len(d), "no_match": no_match, "no_ref_mask": no_ref, "blank": blank,
               "coverage": d.coverage.mean()}
        for s in STEPS:
            row[f"r2_{s}"] = r2(d[s].values, d.truth.values)
            row[f"bias_{s}"] = 100 * float(np.exp(np.median(np.log(d[s] / d.truth))) - 1)
        row["matched_instances"] = len(mask_ratios)
        row["own_vs_ref_prompt_mask_area_median"] = float(np.median(mask_ratios)) if mask_ratios else np.nan
        row["pred_vs_ref_prompt_box_area_median"] = float(np.median(box_ratios)) if box_ratios else np.nan
        rows.append(row)
        print(f"{split:10s} n={len(d):3d} (no match {no_match}, no ref mask {no_ref}, blank {blank}) cov {row['coverage']:.2f} | R2 "
              + " -> ".join(f"{row[f'r2_{s}']:7.2f}" for s in STEPS) + " | bias "
              + " -> ".join(f"{row[f'bias_{s}']:+6.1f}" for s in STEPS)
              + f" | paired mask area {row['own_vs_ref_prompt_mask_area_median']:.2f}"
              + f" | prompt box area {row['pred_vs_ref_prompt_box_area_median']:.2f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "same_object.csv", index=False)
    t = df[df.split != "IS-Test-2024"]
    print("\nnegative R2 on the 7 targets, same images per target: " +
          ", ".join(f"{s} {int((t[f'r2_{s}'] < 0).sum())}/7" for s in STEPS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
