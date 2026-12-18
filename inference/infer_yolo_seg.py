"""
YOLO26-Seg (Ultralytics) instance-segmentation inference for CrossCrop.

conda environment: stomata_yolo

Mask handling
-------------
Ultralytics returns `results[0].masks.data` at the *letterboxed* network input
resolution unless retina_masks is requested. Resizing that tensor straight to
the original image size bakes the letterbox padding into the mask and shifts
every contour. This script therefore runs with retina_masks=True, which makes
Ultralytics decode the prototypes directly in the original image frame, and
then verifies the returned shape.

Example
-------
python infer_yolo_seg.py \
  --model-id YOLO26-Seg \
  --weights $CROSSCROP_ROOT/model_weights/YOLO26-Seg/YOLO26-Seg.pt \
  --image-dir $CROSSCROP_ROOT/datasets/IS-Test/images \
  --coco-json $CROSSCROP_ROOT/datasets/IS-Test/_annotations.coco.json \
  --out-json  $CROSSCROP_ROOT/predictions/YOLO26-Seg/IS-Test.json
"""

from __future__ import annotations

import argparse
import time

import torch
from tqdm import tqdm
from ultralytics import YOLO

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

DEFAULT_IMGSZ = 1280


def resolve_imgsz(model: YOLO, requested: int | None) -> int:
    """Use the training imgsz recorded in the checkpoint unless overridden."""
    if requested is not None:
        return requested

    ckpt = getattr(model, "ckpt", None)
    if isinstance(ckpt, dict):
        train_args = ckpt.get("train_args") or ckpt.get("args") or {}
        imgsz = train_args.get("imgsz") if isinstance(train_args, dict) else None
        if isinstance(imgsz, (list, tuple)) and imgsz:
            imgsz = imgsz[0]
        if isinstance(imgsz, (int, float)) and imgsz > 0:
            print(f"Using training imgsz from checkpoint: {int(imgsz)}")
            return int(imgsz)

    print(f"Checkpoint carries no imgsz; falling back to {DEFAULT_IMGSZ}")
    return DEFAULT_IMGSZ


@torch.no_grad()
def infer(model, items, args, imgsz):
    raw_preds = []
    shape_mismatch = 0

    for image_id, path, height, width in tqdm(items, desc=args.model_id):
        results = model.predict(
            source=path,
            conf=args.score_threshold,
            iou=args.nms_iou,
            max_det=args.max_det,
            imgsz=imgsz,
            device=args.device,
            retina_masks=True,
            verbose=False,
        )
        if not results:
            continue

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            continue

        boxes = result.boxes.xyxy.detach().cpu().numpy()
        scores = result.boxes.conf.detach().cpu().numpy()
        masks = result.masks.data.detach().cpu().numpy() if result.masks is not None else None

        if masks is not None and masks.shape[1:] != (height, width):
            shape_mismatch += 1

        for index, (box, score) in enumerate(zip(boxes, scores)):
            score = float(score)
            if score < args.score_threshold:
                continue

            bbox = list(clip_xywh(*xyxy_to_xywh(box), width, height))
            if bbox[2] <= 0 or bbox[3] <= 0:
                continue

            pred = {"image_id": int(image_id), "bbox": bbox, "score": score}

            if masks is not None and index < len(masks):
                prepared = prepare_mask(masks[index], height, width, args.mask_threshold)
                if prepared is not None:
                    pred["segmentation"] = prepared[0]

            raw_preds.append(pred)

    if shape_mismatch:
        print(
            f"NOTE: {shape_mismatch} image(s) returned masks at a size other than the "
            "COCO-declared size; those masks were resampled with nearest neighbour."
        )

    return raw_preds


def main():
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--imgsz", type=int, default=None,
                        help="Inference size. Defaults to the training imgsz in the checkpoint.")
    parser.add_argument("--nms-iou", type=float, default=0.7)
    args = parser.parse_args()

    if skip_if_done(args.out_json, args.overwrite):
        return

    set_seed(args.seed)
    start = time.time()

    coco, items, size_map = load_coco_items(args.coco_json, args.image_dir)
    category_id = args.category_id if args.category_id is not None else resolve_category_id(coco)

    model = YOLO(args.weights)
    imgsz = resolve_imgsz(model, args.imgsz)

    print_header(
        f"CrossCrop instance segmentation | {args.model_id} (ultralytics)",
        {
            "Weights": args.weights,
            "Dataset": args.coco_json,
            "Image dir": args.image_dir,
            "Images": f"{len(items):,}",
            "imgsz": imgsz,
            "Score threshold": args.score_threshold,
            "NMS IoU": args.nms_iou,
            "Max det/image": args.max_det,
            "Category id": category_id,
            "Device": args.device,
            "Out": args.out_json,
        },
    )

    raw_preds = infer(model, items, args, imgsz)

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
        "framework": "ultralytics",
        "weights": str(args.weights),
        "weights_sha256": sha256_file(args.weights),
        "coco_json": str(args.coco_json),
        "image_dir": str(args.image_dir),
        "out_json": str(args.out_json),
        "num_images": len(items),
        "num_raw_predictions": len(raw_preds),
        "score_threshold": args.score_threshold,
        "mask_threshold": args.mask_threshold,
        "nms_iou": args.nms_iou,
        "max_det": args.max_det,
        "imgsz": imgsz,
        "retina_masks": True,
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
