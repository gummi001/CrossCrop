"""
SAM 2.1 instance-segmentation inference for CrossCrop, in two modes.

  --box-source gdino : Grounding DINO proposes boxes, SAM 2.1 segments them.
                       This is the end-to-end GDINO-SAM2.1 pipeline.
  --box-source gt    : ground-truth boxes prompt SAM 2.1. This is the
                       human-in-the-loop diagnostic (GTbox-SAM2.1), i.e. the
                       mask-quality ceiling reachable when detection is perfect.

conda environment: sam21

Notes
-----
* SAM 2.1's Hydra config is resolved relative to the repository root, so the
  process changes directory into --sam2-repo. Every path is resolved to an
  absolute path before that happens.
* Boxes are segmented in chunks (--box-chunk) because a single predict() call
  materialises one full-resolution boolean mask per box.
* In gt mode the detection score is SAM 2.1's own predicted-IoU, which gives
  segm AP a meaningful ranking. Use --score-source constant for the flat
  score = 1.0 convention.

Example
-------
python infer_sam21.py \
  --model-id GDINO-SAM2.1 --box-source gdino \
  --sam2-repo $SAM2_REPO \
  --sam2-config configs/sam2.1/sam2.1_hiera_l.yaml \
  --sam2-checkpoint $CROSSCROP_ROOT/model_weights/SAM2.1/SAM2.1.pt \
  --gdino-dir $CROSSCROP_ROOT/model_weights/GDINO-SB \
  --image-dir $CROSSCROP_ROOT/datasets/IS-Test/images \
  --coco-json $CROSSCROP_ROOT/datasets/IS-Test/_annotations.coco.json \
  --out-json  $CROSSCROP_ROOT/predictions/GDINO-SAM2.1/IS-Test.json
"""

from __future__ import annotations

import argparse
import inspect
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import nms
from tqdm import tqdm

from common_is import (
    add_common_args,
    clamp_xyxy,
    clip_xywh,
    coco_xywh_to_xyxy,
    load_coco_items,
    mask_to_rle,
    open_image_rgb,
    print_header,
    report,
    resize_mask_nearest,
    resolve_category_id,
    runtime_meta,
    save_coco_predictions,
    set_seed,
    sha256_file,
    sha256_model_dir,
    skip_if_done,
    valid_box_xyxy,
    write_meta,
    xyxy_to_xywh,
)


# ---------------------------------------------------------------------------
# SAM 2.1
# ---------------------------------------------------------------------------

def load_sam2(repo_dir, config_file, checkpoint, device):
    repo_dir = str(repo_dir)
    os.chdir(repo_dir)
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    print(f"Loading SAM 2.1: {checkpoint}")
    model = build_sam2(
        config_file=str(config_file),
        ckpt_path=str(checkpoint),
        device=device,
        mode="eval",
        apply_postprocessing=True,
    )
    return SAM2ImagePredictor(model)


def normalize_sam_masks(masks, expected_n, height, width):
    arr = np.asarray(masks)

    if arr.ndim == 2:
        arr = arr[None, ...]
    elif arr.ndim == 4:
        if arr.shape[0] == expected_n:
            arr = arr[:, 0]
        elif arr.shape[0] == 1 and arr.shape[1] == expected_n:
            arr = arr[0]
        else:
            raise ValueError(f"Unexpected SAM mask shape {arr.shape} for {expected_n} boxes")
    elif arr.ndim == 3:
        if arr.shape[0] != expected_n:
            if expected_n == 1 and arr.shape[-2:] == (height, width):
                arr = arr[:1]
            else:
                raise ValueError(f"Unexpected SAM mask shape {arr.shape} for {expected_n} boxes")
    else:
        raise ValueError(f"Unexpected SAM mask shape {arr.shape}")

    if arr.shape[0] != expected_n:
        raise ValueError(f"Got {arr.shape[0]} masks for {expected_n} boxes")

    return arr.astype(bool)


def normalize_sam_scores(scores, expected_n):
    arr = np.asarray(scores).reshape(-1)
    if arr.size >= expected_n:
        return arr[:expected_n].astype(float)
    return np.ones(expected_n, dtype=float)


def segment_boxes(predictor, image, boxes_xyxy, chunk_size):
    """Run SAM 2.1 on already-clamped boxes. Returns (masks, iou_scores)."""
    width, height = image.size
    if len(boxes_xyxy) == 0:
        return np.zeros((0, height, width), dtype=bool), np.zeros((0,), dtype=float)

    predictor.set_image(np.asarray(image))

    masks_all = []
    scores_all = []

    for start in range(0, len(boxes_xyxy), chunk_size):
        chunk = np.asarray(boxes_xyxy[start:start + chunk_size], dtype=np.float32)
        masks, iou_scores, _ = predictor.predict(
            box=chunk,
            multimask_output=False,
            return_logits=False,
            normalize_coords=True,
        )
        masks_all.append(normalize_sam_masks(masks, len(chunk), height, width))
        scores_all.append(normalize_sam_scores(iou_scores, len(chunk)))

    return np.concatenate(masks_all, axis=0), np.concatenate(scores_all, axis=0)


# ---------------------------------------------------------------------------
# Grounding DINO box proposals
# ---------------------------------------------------------------------------

def load_gdino(model_dir, processor_id, device):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    try:
        processor = AutoProcessor.from_pretrained(str(model_dir))
        print(f"Loaded Grounding DINO processor from {model_dir}")
    except Exception as exc:
        print(f"Local Grounding DINO processor failed: {exc}")
        print(f"Falling back to processor: {processor_id}")
        processor = AutoProcessor.from_pretrained(processor_id)

    model = AutoModelForZeroShotObjectDetection.from_pretrained(str(model_dir))
    model.to(device).eval()
    return processor, model


def post_process_gdino(processor, outputs, input_ids, box_threshold, text_threshold, target_sizes):
    """Call post_process_grounded_object_detection across transformers versions."""
    fn = processor.post_process_grounded_object_detection
    params = inspect.signature(fn).parameters

    kwargs = {"target_sizes": target_sizes}
    if "threshold" in params:
        kwargs["threshold"] = box_threshold
    elif "box_threshold" in params:
        kwargs["box_threshold"] = box_threshold
    if "text_threshold" in params:
        kwargs["text_threshold"] = text_threshold
    if "input_ids" in params:
        kwargs["input_ids"] = input_ids

    return fn(outputs, **kwargs)[0]


@torch.no_grad()
def gdino_boxes(processor, model, image, args, device):
    prompt = args.text_prompt.strip()
    if not prompt.endswith("."):
        prompt += "."

    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
    outputs = model(**inputs)

    detections = post_process_gdino(
        processor=processor,
        outputs=outputs,
        input_ids=inputs.input_ids,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        target_sizes=[image.size[::-1]],
    )

    boxes = detections["boxes"].detach().cpu().float()
    scores = detections["scores"].detach().cpu().float()
    return boxes, scores


def filter_and_nms(boxes, scores, image_width, image_height, args):
    """Clamp, drop implausible boxes, run NMS and keep the top detections."""
    if len(boxes) == 0:
        return torch.empty((0, 4)), torch.empty((0,))

    image_area = float(image_width * image_height)
    clamped = []
    keep = []

    for index, box in enumerate(boxes):
        x0, y0, x1, y1 = clamp_xyxy(box.tolist(), image_width, image_height)
        area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        if args.min_box_area <= area <= args.max_box_area_frac * image_area:
            clamped.append([x0, y0, x1, y1])
            keep.append(index)

    if not keep:
        return torch.empty((0, 4)), torch.empty((0,))

    boxes = torch.tensor(clamped, dtype=torch.float32)
    scores = scores[torch.tensor(keep, dtype=torch.long)]

    kept = nms(boxes, scores, args.nms_iou)[: args.max_det]
    return boxes[kept], scores[kept]


# ---------------------------------------------------------------------------
# Ground-truth box prompts
# ---------------------------------------------------------------------------

def gt_boxes_by_image(coco):
    boxes = defaultdict(list)
    for ann in coco.dataset.get("annotations", []):
        if ann.get("iscrowd", 0) == 1 or "bbox" not in ann:
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        if w <= 0 or h <= 0:
            continue
        boxes[int(ann["image_id"])].append([x, y, w, h])
    return boxes


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def infer(predictor, items, args, gdino=None, gt_boxes=None):
    raw_preds = []
    processor = model = None
    if gdino is not None:
        processor, model = gdino

    for image_id, path, height, width in tqdm(items, desc=args.model_id):
        image = open_image_rgb(path)
        if image is None:
            continue

        image_width, image_height = image.size

        if args.box_source == "gdino":
            boxes, scores = gdino_boxes(processor, model, image, args, args.device)
            boxes, scores = filter_and_nms(boxes, scores, image_width, image_height, args)
            prompt_boxes = boxes.numpy().astype(np.float32)
            report_boxes = prompt_boxes
            det_scores = scores.numpy().astype(float)
        else:
            prompt_boxes, report_boxes = [], []
            for bbox_xywh in gt_boxes.get(int(image_id), []):
                xyxy = clamp_xyxy(coco_xywh_to_xyxy(bbox_xywh), image_width, image_height)
                if not valid_box_xyxy(xyxy):
                    continue
                prompt_boxes.append(xyxy)
                report_boxes.append(coco_xywh_to_xyxy(bbox_xywh))
            prompt_boxes = np.asarray(prompt_boxes, dtype=np.float32).reshape(-1, 4)
            report_boxes = np.asarray(report_boxes, dtype=np.float32).reshape(-1, 4)
            det_scores = None

        if len(prompt_boxes) == 0:
            continue

        masks, iou_scores = segment_boxes(predictor, image, prompt_boxes, args.box_chunk)

        for index in range(len(prompt_boxes)):
            if index >= len(masks):
                break

            if args.box_source == "gdino":
                score = float(det_scores[index])
            elif args.score_source == "sam_iou":
                score = float(iou_scores[index])
            else:
                score = 1.0

            if score < args.score_threshold:
                continue

            binary = resize_mask_nearest(masks[index].astype(np.uint8), height, width)
            if binary.sum() == 0:
                continue

            bbox = list(clip_xywh(*xyxy_to_xywh(report_boxes[index]), width, height))
            if bbox[2] <= 0 or bbox[3] <= 0:
                continue

            raw_preds.append({
                "image_id": int(image_id),
                "bbox": bbox,
                "score": score,
                "segmentation": mask_to_rle(binary),
            })

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return raw_preds


def main():
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--box-source", required=True, choices=["gdino", "gt"])
    parser.add_argument("--sam2-repo", required=True)
    parser.add_argument("--sam2-config", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    parser.add_argument("--sam2-checkpoint", required=True)
    parser.add_argument("--box-chunk", type=int, default=64,
                        help="Boxes segmented per SAM 2.1 predict() call.")

    # gdino mode
    parser.add_argument("--gdino-dir", default=None)
    parser.add_argument("--processor-id", default="IDEA-Research/grounding-dino-base")
    parser.add_argument("--text-prompt", default="stomata.")
    parser.add_argument("--box-threshold", type=float, default=0.001)
    parser.add_argument("--text-threshold", type=float, default=0.20)
    parser.add_argument("--nms-iou", type=float, default=0.50)
    parser.add_argument("--max-box-area-frac", type=float, default=0.25,
                        help="Reject proposals covering more than this fraction of the image.")
    parser.add_argument("--min-box-area", type=float, default=2.0)

    # gt mode
    parser.add_argument("--score-source", default="sam_iou", choices=["sam_iou", "constant"])

    args = parser.parse_args()

    if args.box_source == "gdino" and not args.gdino_dir:
        raise SystemExit("--gdino-dir is required when --box-source gdino")

    if skip_if_done(args.out_json, args.overwrite):
        return

    # Resolve everything before SAM 2.1's loader changes the working directory.
    args.image_dir = str(Path(args.image_dir).expanduser().resolve())
    args.coco_json = str(Path(args.coco_json).expanduser().resolve())
    args.out_json = str(Path(args.out_json).expanduser().resolve())
    args.sam2_repo = str(Path(args.sam2_repo).expanduser().resolve())
    args.sam2_checkpoint = str(Path(args.sam2_checkpoint).expanduser().resolve())
    if args.gdino_dir:
        args.gdino_dir = str(Path(args.gdino_dir).expanduser().resolve())

    set_seed(args.seed)
    torch.set_grad_enabled(False)
    start = time.time()

    coco, items, size_map = load_coco_items(args.coco_json, args.image_dir)
    category_id = args.category_id if args.category_id is not None else resolve_category_id(coco)

    gt_boxes = None
    max_det = args.max_det
    if args.box_source == "gt":
        gt_boxes = gt_boxes_by_image(coco)
        max_gt_per_image = max((len(v) for v in gt_boxes.values()), default=0)
        # The oracle must not lose ground-truth instances to the per-image cap.
        max_det = max(max_det, max_gt_per_image)

    header = {
        "Box source": args.box_source,
        "SAM 2.1 repo": args.sam2_repo,
        "SAM 2.1 config": args.sam2_config,
        "SAM 2.1 ckpt": args.sam2_checkpoint,
        "Dataset": args.coco_json,
        "Image dir": args.image_dir,
        "Images": f"{len(items):,}",
        "Score threshold": args.score_threshold,
        "Max det/image": max_det,
        "Box chunk": args.box_chunk,
        "Category id": category_id,
        "Device": args.device,
        "Out": args.out_json,
    }
    if args.box_source == "gdino":
        header.update({
            "GDINO dir": args.gdino_dir,
            "Text prompt": args.text_prompt,
            "Box threshold": args.box_threshold,
            "Text threshold": args.text_threshold,
            "NMS IoU": args.nms_iou,
        })
    else:
        header["Score source"] = args.score_source
    print_header(f"CrossCrop instance segmentation | {args.model_id} (SAM 2.1)", header)

    gdino = None
    if args.box_source == "gdino":
        gdino = load_gdino(args.gdino_dir, args.processor_id, args.device)

    predictor = load_sam2(args.sam2_repo, args.sam2_config, args.sam2_checkpoint, args.device)

    raw_preds = infer(predictor, items, args, gdino=gdino, gt_boxes=gt_boxes)

    final_preds, stats = save_coco_predictions(
        raw_preds=raw_preds,
        size_map=size_map,
        out_json=args.out_json,
        category_id=category_id,
        max_dets_per_image=max_det,
        require_segmentation=not args.keep_maskless,
    )

    elapsed = time.time() - start

    meta = {
        "model_id": args.model_id,
        "framework": "sam2.1",
        "box_source": args.box_source,
        "sam2_repo": args.sam2_repo,
        "sam2_config": args.sam2_config,
        "sam2_checkpoint": args.sam2_checkpoint,
        "sam2_checkpoint_sha256": sha256_file(args.sam2_checkpoint),
        "coco_json": args.coco_json,
        "image_dir": args.image_dir,
        "out_json": args.out_json,
        "num_images": len(items),
        "num_raw_predictions": len(raw_preds),
        "score_threshold": args.score_threshold,
        "max_det": max_det,
        "box_chunk": args.box_chunk,
        "category_id": category_id,
        "device": args.device,
        "seed": args.seed,
        "elapsed_seconds": elapsed,
        **stats,
        **runtime_meta(),
    }
    if args.box_source == "gdino":
        meta.update({
            "gdino_dir": args.gdino_dir,
            "gdino_sha256": sha256_model_dir(args.gdino_dir),
            "processor_id": args.processor_id,
            "text_prompt": args.text_prompt,
            "box_threshold": args.box_threshold,
            "text_threshold": args.text_threshold,
            "nms_iou": args.nms_iou,
            "max_box_area_frac": args.max_box_area_frac,
            "min_box_area": args.min_box_area,
        })
    else:
        meta["score_source"] = args.score_source

    meta_path = write_meta(args.out_json, meta)
    report(args.out_json, len(raw_preds), stats, elapsed, meta_path)


if __name__ == "__main__":
    main()
