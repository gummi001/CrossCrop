"""
Detectron2 instance-segmentation inference for CrossCrop.

Covers M-R-CNN (Mask R-CNN, ResNeXt-101-FPN) and C-M-R-CNN (Cascade Mask
R-CNN, ResNeXt-152-FPN) using each model's own config.yaml.

conda environment: stomata_d2

Example
-------
python infer_detectron2_seg.py \
  --model-id M-R-CNN \
  --config  $CROSSCROP_ROOT/model_weights/M-R-CNN/config.yaml \
  --weights $CROSSCROP_ROOT/model_weights/M-R-CNN/M-R-CNN.pth \
  --image-dir $CROSSCROP_ROOT/datasets/IS-Test/images \
  --coco-json $CROSSCROP_ROOT/datasets/IS-Test/_annotations.coco.json \
  --out-json  $CROSSCROP_ROOT/predictions/M-R-CNN/IS-Test.json
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import torch
from tqdm import tqdm

from common_is import (
    add_common_args,
    clip_xywh,
    load_coco_items,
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

from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor


def build_predictor(config_path, weights_path, score_threshold, max_det, device):
    cfg = get_cfg()
    cfg.merge_from_file(str(config_path))
    cfg.MODEL.WEIGHTS = str(weights_path)
    cfg.MODEL.DEVICE = device

    # Both architectures are ROI-head based; the guard keeps the script usable
    # if a config without ROI heads is ever passed in.
    if hasattr(cfg.MODEL, "ROI_HEADS"):
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = score_threshold
    cfg.TEST.DETECTIONS_PER_IMAGE = max_det

    cfg.freeze()
    return DefaultPredictor(cfg), cfg


@torch.no_grad()
def infer(predictor, items, score_threshold, mask_threshold, desc):
    raw_preds = []

    for image_id, path, height, width in tqdm(items, desc=desc):
        image = cv2.imread(path)
        if image is None:
            raise RuntimeError(f"cv2 could not read image: {path}")

        instances = predictor(image)["instances"].to("cpu")
        if len(instances) == 0:
            continue

        boxes = instances.pred_boxes.tensor.numpy()
        scores = instances.scores.numpy()
        has_masks = instances.has("pred_masks")
        masks = instances.pred_masks.numpy() if has_masks else None

        for index, (box, score) in enumerate(zip(boxes, scores)):
            score = float(score)
            if score < score_threshold:
                continue

            bbox = list(clip_xywh(*xyxy_to_xywh(box), width, height))
            if bbox[2] <= 0 or bbox[3] <= 0:
                continue

            pred = {"image_id": int(image_id), "bbox": bbox, "score": score}

            if has_masks and index < len(masks):
                # Detectron2 pastes masks back into the original image frame,
                # so the shape already matches (height, width).
                prepared = prepare_mask(masks[index], height, width, mask_threshold)
                if prepared is not None:
                    pred["segmentation"] = prepared[0]

            raw_preds.append(pred)

    return raw_preds


def main():
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    args = parser.parse_args()

    if skip_if_done(args.out_json, args.overwrite):
        return

    set_seed(args.seed)
    start = time.time()

    config_path = Path(args.config)
    weights_path = Path(args.weights)

    coco, items, size_map = load_coco_items(args.coco_json, args.image_dir)
    category_id = args.category_id if args.category_id is not None else resolve_category_id(coco)

    print_header(
        f"CrossCrop instance segmentation | {args.model_id} (detectron2)",
        {
            "Config": config_path,
            "Weights": weights_path,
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

    predictor, cfg = build_predictor(
        config_path=config_path,
        weights_path=weights_path,
        score_threshold=args.score_threshold,
        max_det=args.max_det,
        device=args.device,
    )

    raw_preds = infer(
        predictor=predictor,
        items=items,
        score_threshold=args.score_threshold,
        mask_threshold=args.mask_threshold,
        desc=args.model_id,
    )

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
        "framework": "detectron2",
        "architecture": cfg.MODEL.META_ARCHITECTURE,
        "backbone": cfg.MODEL.BACKBONE.NAME,
        "config": str(config_path),
        "weights": str(weights_path),
        "weights_sha256": sha256_file(weights_path),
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
