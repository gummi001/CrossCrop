"""
SAM 3 text-prompted instance-segmentation inference for CrossCrop.

conda environment: sam3

The base SAM 3 image model is built with segmentation enabled and the CrossCrop
fine-tuned checkpoint is loaded on top of it (strict=False, because the
fine-tune only touches a subset of the modules). Base weights and the BPE
vocabulary live with the SAM 3 source tree, not in the CrossCrop release, so
both are explicit arguments.

Example
-------
python infer_sam3_is.py \
  --model-id SAM3 \
  --base-weights $SAM3_BASE_WEIGHTS \
  --finetuned-checkpoint $CROSSCROP_ROOT/model_weights/SAM3/SAM3.pt \
  --bpe-path $SAM3_BPE_PATH \
  --image-dir $CROSSCROP_ROOT/datasets/IS-Test/images \
  --coco-json $CROSSCROP_ROOT/datasets/IS-Test/_annotations.coco.json \
  --out-json  $CROSSCROP_ROOT/predictions/SAM3/IS-Test.json
"""

from __future__ import annotations

import argparse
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

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("model", "state_dict", "module"):
            if key in checkpoint:
                return checkpoint[key]
    return checkpoint


def load_model(base_weights, finetuned_checkpoint, bpe_path, device):
    print("Building SAM 3 image model (segmentation enabled)")
    model = build_sam3_image_model(
        bpe_path=str(bpe_path),
        device=device,
        eval_mode=True,
        enable_segmentation=True,
        checkpoint_path=str(base_weights),
    )

    checkpoint = torch.load(str(finetuned_checkpoint), map_location="cpu", weights_only=False)
    state_dict = extract_state_dict(checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    print(f"Fine-tuned tensors: {len(state_dict)}")
    print(f"Missing keys:       {len(missing)}")
    print(f"Unexpected keys:    {len(unexpected)}")
    if unexpected:
        print("First unexpected keys:", unexpected[:10])

    model.to(device).eval()
    return model, Sam3Processor(model)


def to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def normalize_outputs(boxes, scores, masks):
    """Flatten the optional leading batch dimension and align the three arrays."""
    boxes = to_numpy(boxes)
    scores = to_numpy(scores)
    masks = to_numpy(masks)

    if boxes.ndim == 3:
        boxes = boxes[0]
    if scores.ndim == 2:
        scores = scores[0]

    if masks.ndim == 2:
        masks = masks[None, ...]
    elif masks.ndim == 4:
        # (1, N, H, W) or (N, 1, H, W)
        if masks.shape[0] == 1 and masks.shape[1] == len(scores):
            masks = masks[0]
        elif masks.shape[1] == 1:
            masks = masks[:, 0]
        else:
            masks = masks[0]

    n = min(len(boxes), len(scores), len(masks))
    return boxes[:n], scores[:n], masks[:n]


@torch.no_grad()
def infer(processor, items, args):
    raw_preds = []

    for image_id, path, height, width in tqdm(items, desc=args.model_id):
        image = open_image_rgb(path)
        if image is None:
            continue

        state = processor.set_image(image)
        output = processor.set_text_prompt(state=state, prompt=args.text_prompt)

        boxes, scores, masks = normalize_outputs(
            output["boxes"], output["scores"], output["masks"]
        )

        for box, score, mask in zip(boxes, scores, masks):
            score = float(score)
            if score < args.score_threshold:
                continue

            prepared = prepare_mask(mask, height, width, args.mask_threshold)
            if prepared is None:
                continue
            segmentation, binary = prepared

            bbox = list(clip_xywh(*xyxy_to_xywh(box), width, height))
            if bbox[2] <= 0 or bbox[3] <= 0:
                fallback = mask_to_bbox_xywh(binary)
                if fallback is None:
                    continue
                bbox = list(clip_xywh(*fallback, width, height))
                if bbox[2] <= 0 or bbox[3] <= 0:
                    continue

            raw_preds.append({
                "image_id": int(image_id),
                "bbox": bbox,
                "score": score,
                "segmentation": segmentation,
            })

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return raw_preds


def main():
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--base-weights", required=True)
    parser.add_argument("--finetuned-checkpoint", required=True)
    parser.add_argument("--bpe-path", required=True)
    parser.add_argument("--text-prompt", default="stomata")
    args = parser.parse_args()

    if skip_if_done(args.out_json, args.overwrite):
        return

    for label, path in (
        ("--base-weights", args.base_weights),
        ("--finetuned-checkpoint", args.finetuned_checkpoint),
        ("--bpe-path", args.bpe_path),
    ):
        if not Path(path).exists():
            raise SystemExit(f"{label} does not exist: {path}")

    set_seed(args.seed)
    start = time.time()

    coco, items, size_map = load_coco_items(args.coco_json, args.image_dir)
    category_id = args.category_id if args.category_id is not None else resolve_category_id(coco)

    print_header(
        f"CrossCrop instance segmentation | {args.model_id} (SAM 3)",
        {
            "Base weights": args.base_weights,
            "Fine-tuned ckpt": args.finetuned_checkpoint,
            "BPE": args.bpe_path,
            "Text prompt": args.text_prompt,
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

    model, processor = load_model(
        base_weights=args.base_weights,
        finetuned_checkpoint=args.finetuned_checkpoint,
        bpe_path=args.bpe_path,
        device=args.device,
    )

    raw_preds = infer(processor, items, args)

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
        "framework": "sam3",
        "base_weights": str(args.base_weights),
        "base_weights_sha256": sha256_file(args.base_weights),
        "finetuned_checkpoint": str(args.finetuned_checkpoint),
        "finetuned_checkpoint_sha256": sha256_file(args.finetuned_checkpoint),
        "bpe_path": str(args.bpe_path),
        "text_prompt": args.text_prompt,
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
