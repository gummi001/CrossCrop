"""
RF-DETR-Seg (Roboflow) instance-segmentation inference for CrossCrop.

conda environment: rtdetrseg

The `rfdetr` package has renamed its segmentation entry point more than once.
`--model-class` pins it explicitly; without it the script resolves the first
segmentation class that exists in the installed package and prints which one it
used, so the choice ends up in the prediction metadata.

Example
-------
python infer_rfdetr_seg.py \
  --model-id RF-DETR-Seg \
  --checkpoint $CROSSCROP_ROOT/model_weights/RF-DETR-Seg/RF-DETR-Seg.pth \
  --training-config $CROSSCROP_ROOT/model_weights/RF-DETR-Seg/training_config.json \
  --image-dir $CROSSCROP_ROOT/datasets/IS-Test/images \
  --coco-json $CROSSCROP_ROOT/datasets/IS-Test/_annotations.coco.json \
  --out-json  $CROSSCROP_ROOT/predictions/RF-DETR-Seg/IS-Test.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from common_is import (
    add_common_args,
    clip_xywh,
    load_coco_items,
    mask_to_bbox_xywh,
    open_image_rgb,
    prepare_mask,
    print_header,
    report,
    resolve_category_id,
    runtime_meta,
    save_coco_predictions,
    set_seed,
    sha256_file,
    skip_if_done,
    write_meta,
    xyxy_to_xywh,
)

SEG_CLASS_CANDIDATES = ("RFDETRSegPreview", "RFDETRSegLarge", "RFDETRSeg")
DEFAULT_RESOLUTION = 1008


def resolve_seg_class(explicit: str | None):
    import rfdetr

    names = [explicit] if explicit else list(SEG_CLASS_CANDIDATES)
    for name in names:
        cls = getattr(rfdetr, name, None)
        if cls is not None:
            print(f"Using rfdetr class: {name}")
            return cls, name

    available = sorted(n for n in dir(rfdetr) if n.startswith("RFDETR"))
    raise SystemExit(
        f"None of {names} exist in the installed rfdetr package. "
        f"Available RFDETR classes: {available}. Pass --model-class."
    )


def resolve_resolution(training_config, explicit: int | None) -> int:
    if explicit is not None:
        return explicit

    path = Path(training_config) if training_config else None
    if path and path.exists():
        with open(path) as f:
            config = json.load(f)
        resolution = config.get("resolution")
        if isinstance(resolution, (int, float)) and resolution > 0:
            print(f"Using resolution from training config: {int(resolution)}")
            return int(resolution)

    print(f"No resolution in training config; falling back to {DEFAULT_RESOLUTION}")
    return DEFAULT_RESOLUTION


@torch.no_grad()
def infer(model, items, args):
    raw_preds = []

    for image_id, path, height, width in tqdm(items, desc=args.model_id):
        image = open_image_rgb(path)
        if image is None:
            continue

        detections = model.predict(image, threshold=args.score_threshold)

        boxes = getattr(detections, "xyxy", None)
        boxes = np.zeros((0, 4), dtype=np.float32) if boxes is None else np.asarray(boxes)
        confidence = getattr(detections, "confidence", None)
        scores = None if confidence is None else np.asarray(confidence)
        masks = getattr(detections, "mask", None)
        masks = None if masks is None else np.asarray(masks)

        for index in range(len(boxes)):
            score = float(scores[index]) if scores is not None else 1.0
            if score < args.score_threshold:
                continue

            pred = {"image_id": int(image_id), "score": score}

            segmentation = None
            if masks is not None and index < len(masks):
                prepared = prepare_mask(masks[index], height, width, args.mask_threshold)
                if prepared is not None:
                    segmentation, binary = prepared
                    pred["segmentation"] = segmentation

            bbox = list(clip_xywh(*xyxy_to_xywh(boxes[index]), width, height))
            if bbox[2] <= 0 or bbox[3] <= 0:
                # RF-DETR occasionally returns a degenerate query box next to a
                # valid mask; fall back to the tight box of the mask.
                if segmentation is None:
                    continue
                fallback = mask_to_bbox_xywh(binary)
                if fallback is None:
                    continue
                bbox = list(clip_xywh(*fallback, width, height))
                if bbox[2] <= 0 or bbox[3] <= 0:
                    continue

            pred["bbox"] = bbox
            raw_preds.append(pred)

    return raw_preds


def main():
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--training-config", default=None)
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--model-class", default=None,
                        help=f"rfdetr class name. Tried in order: {', '.join(SEG_CLASS_CANDIDATES)}")
    args = parser.parse_args()

    if skip_if_done(args.out_json, args.overwrite):
        return

    set_seed(args.seed)
    start = time.time()

    coco, items, size_map = load_coco_items(args.coco_json, args.image_dir)
    category_id = args.category_id if args.category_id is not None else resolve_category_id(coco)

    seg_class, seg_class_name = resolve_seg_class(args.model_class)
    resolution = resolve_resolution(args.training_config, args.resolution)

    print_header(
        f"CrossCrop instance segmentation | {args.model_id} (rfdetr)",
        {
            "Checkpoint": args.checkpoint,
            "Class": seg_class_name,
            "Resolution": resolution,
            "Dataset": args.coco_json,
            "Image dir": args.image_dir,
            "Images": f"{len(items):,}",
            "Score threshold": args.score_threshold,
            "Max det/image": args.max_det,
            "Category id": category_id,
            "Device": args.device,
            "Out": args.out_json,
        },
    )

    model = seg_class(pretrain_weights=str(args.checkpoint), resolution=resolution)

    raw_preds = infer(model, items, args)

    final_preds, stats = save_coco_predictions(
        raw_preds=raw_preds,
        size_map=size_map,
        out_json=args.out_json,
        category_id=category_id,
        max_dets_per_image=args.max_det,
        require_segmentation=not args.keep_maskless,
    )

    elapsed = time.time() - start

    meta = {
        "model_id": args.model_id,
        "framework": "rfdetr",
        "model_class": seg_class_name,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "training_config": str(args.training_config) if args.training_config else None,
        "resolution": resolution,
        "coco_json": str(args.coco_json),
        "image_dir": str(args.image_dir),
        "out_json": str(args.out_json),
        "num_images": len(items),
        "num_raw_predictions": len(raw_preds),
        "score_threshold": args.score_threshold,
        "mask_threshold": args.mask_threshold,
        "max_det": args.max_det,
        "category_id": category_id,
        "device": args.device,
        "seed": args.seed,
        "elapsed_seconds": elapsed,
        **stats,
        **runtime_meta(),
    }
    meta_path = write_meta(args.out_json, meta)

    report(args.out_json, len(raw_preds), stats, elapsed, meta_path)


if __name__ == "__main__":
    main()
