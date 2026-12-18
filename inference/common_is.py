"""
Shared helpers for CrossCrop instance-segmentation inference.

All five inference scripts emit exactly the same prediction JSON so that a
single evaluator can score every model:

    [
      {
        "image_id": int,                  # COCO image id from the GT json
        "category_id": int,               # the single stomata category of that GT json
        "bbox": [x, y, w, h],             # COCO xywh, clipped to the image
        "score": float,
        "segmentation": {"size": [H, W], "counts": "<compressed RLE>"}
      },
      ...
    ]

Predictions are written with a low score threshold (0.001 by default) and are
NOT re-thresholded here: COCO AP needs the full score range, and the downstream
density / measurement stage re-thresholds the same file at tau.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_util
from pycocotools.coco import COCO

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")

# torch is imported lazily so that the evaluation and table scripts, which only
# need pycocotools / numpy / pandas, can import this module anywhere.


# ---------------------------------------------------------------------------
# Reproducibility and provenance
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path, chunk_size: int = 1024 * 1024):
    path = Path(path)
    if not path.exists() or path.is_dir():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def sha256_model_dir(model_dir):
    """Hash the single weight file of a HuggingFace-style model directory."""
    model_dir = Path(model_dir)
    for name in ("model.safetensors", "pytorch_model.bin"):
        candidate = model_dir / name
        if candidate.exists():
            return sha256_file(candidate)
    return None


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def resolve_image_path(image_dir, file_name) -> Path:
    """Locate an image referenced by a COCO record.

    Handles the two layouts that occur across the CrossCrop sources: file_name
    relative to the dataset root, and a bare basename. Falls back to matching
    the stem against any supported extension.
    """
    image_dir = Path(image_dir)

    candidate = image_dir / file_name
    if candidate.exists():
        return candidate

    candidate = image_dir / Path(file_name).name
    if candidate.exists():
        return candidate

    stem = Path(file_name).stem
    for ext in IMAGE_EXTENSIONS:
        candidate = image_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"Image not found: {file_name} under {image_dir}")


def resolve_category_id(coco: COCO) -> int:
    """Return the one stomata category id actually used by the annotations.

    CrossCrop is single class, but the COCO exports differ in whether the
    stomata class is id 0 or id 1 and some carry an unused placeholder
    category. Reading the id from the annotations (not from `categories`)
    keeps predictions and ground truth aligned on every dataset.
    """
    used = Counter(int(a["category_id"]) for a in coco.dataset.get("annotations", []))

    if not used:
        category_ids = sorted(int(c["id"]) for c in coco.dataset.get("categories", []))
        if not category_ids:
            raise SystemExit("Ground-truth COCO json has neither annotations nor categories.")
        return category_ids[0]

    if len(used) > 1:
        raise SystemExit(
            "Ground truth uses more than one category id "
            f"({dict(used)}). CrossCrop is single class; fix the export first."
        )

    return next(iter(used))


def load_coco_items(coco_json, image_dir):
    """Load a CrossCrop dataset.

    Returns (coco, items, size_map) where items is a list of
    (image_id, image_path, height, width) and size_map maps image_id -> (H, W).
    """
    coco = COCO(str(coco_json))

    items = []
    size_map = {}

    for im in coco.loadImgs(coco.getImgIds()):
        image_id = int(im["id"])
        height = int(im["height"])
        width = int(im["width"])
        path = resolve_image_path(image_dir, im["file_name"])

        items.append((image_id, str(path), height, width))
        size_map[image_id] = (height, width)

    return coco, items, size_map


def open_image_rgb(path):
    """Open an image as RGB, returning None (with a warning) on failure."""
    try:
        return Image.open(path).convert("RGB")
    except Exception as exc:  # corrupted file in one of the third-party sources
        print(f"WARNING: failed to load {path}: {exc}", file=sys.stderr)
        return None


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def xyxy_to_xywh(box):
    x1, y1, x2, y2 = [float(v) for v in box]
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def clip_xywh(x, y, w, h, image_width, image_height):
    x = max(0.0, min(float(x), float(image_width)))
    y = max(0.0, min(float(y), float(image_height)))
    w = max(0.0, min(float(w), float(image_width) - x))
    h = max(0.0, min(float(h), float(image_height) - y))
    return x, y, w, h


def clamp_xyxy(box, image_width, image_height):
    x0, y0, x1, y1 = [float(v) for v in box]
    x0 = max(0.0, min(x0, float(image_width)))
    y0 = max(0.0, min(y0, float(image_height)))
    x1 = max(0.0, min(x1, float(image_width)))
    y1 = max(0.0, min(y1, float(image_height)))
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return [x0, y0, x1, y1]


def valid_box_xyxy(box) -> bool:
    x0, y0, x1, y1 = [float(v) for v in box]
    return (x1 > x0) and (y1 > y0)


def coco_xywh_to_xyxy(box_xywh):
    x, y, w, h = [float(v) for v in box_xywh]
    return [x, y, x + w, y + h]


def mask_to_bbox_xywh(binary_mask):
    """Tight COCO xywh box of a binary mask, or None if the mask is empty."""
    ys, xs = np.nonzero(binary_mask)
    if xs.size == 0:
        return None
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    return [x0, y0, x1 - x0 + 1.0, y1 - y0 + 1.0]


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------

def binarize_mask(mask, threshold: float = 0.5):
    """Convert a float / logit / bool mask to uint8 {0, 1}."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.dtype == bool:
        return arr.astype(np.uint8)
    return (arr > threshold).astype(np.uint8)


def resize_mask_nearest(binary_mask, height: int, width: int):
    """Nearest-neighbour resize of a {0,1} mask to (height, width)."""
    if binary_mask.shape == (height, width):
        return binary_mask
    resized = Image.fromarray(binary_mask.astype(np.uint8) * 255).resize(
        (width, height), Image.NEAREST
    )
    return (np.asarray(resized) > 127).astype(np.uint8)


def mask_to_rle(binary_mask) -> dict:
    """Compressed COCO RLE, JSON serialisable."""
    rle = mask_util.encode(np.asfortranarray(binary_mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def prepare_mask(mask, height: int, width: int, threshold: float = 0.5):
    """Binarise, resize to the ground-truth image size and RLE-encode.

    Returns None when the mask is empty, which callers use to drop the
    detection from the segm predictions.
    """
    binary = binarize_mask(mask, threshold=threshold)
    binary = resize_mask_nearest(binary, height, width)
    if binary.sum() == 0:
        return None
    return mask_to_rle(binary), binary


# ---------------------------------------------------------------------------
# Prediction writing
# ---------------------------------------------------------------------------

def save_coco_predictions(
    raw_preds,
    size_map,
    out_json,
    category_id: int,
    max_dets_per_image: int = 300,
    require_segmentation: bool = True,
):
    """Clip, sort by score, truncate per image and write the prediction JSON.

    `raw_preds` entries must carry image_id, bbox (xywh), score and normally
    segmentation (compressed RLE). Detections whose box degenerates after
    clipping, or whose mask is missing when `require_segmentation` is set, are
    dropped and counted in the returned stats.
    """
    per_image = defaultdict(list)
    dropped_unknown_image = 0
    dropped_degenerate_box = 0
    dropped_no_segmentation = 0

    for pred in raw_preds:
        image_id = int(pred["image_id"])
        if image_id not in size_map:
            dropped_unknown_image += 1
            continue

        height, width = size_map[image_id]
        x, y, w, h = clip_xywh(*pred["bbox"], width, height)
        if w <= 0 or h <= 0:
            dropped_degenerate_box += 1
            continue

        segmentation = pred.get("segmentation")
        if segmentation is None and require_segmentation:
            dropped_no_segmentation += 1
            continue

        record = {
            "image_id": image_id,
            "category_id": int(category_id),
            "bbox": [round(float(x), 4), round(float(y), 4), round(float(w), 4), round(float(h), 4)],
            "score": round(float(pred["score"]), 6),
        }
        if segmentation is not None:
            record["segmentation"] = segmentation

        per_image[image_id].append(record)

    final = []
    for image_id in sorted(per_image):
        dets = sorted(per_image[image_id], key=lambda d: d["score"], reverse=True)
        final.extend(dets[:max_dets_per_image])

    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(final, f)

    stats = {
        "num_saved_predictions": len(final),
        "num_images_with_predictions": len(per_image),
        "num_with_segmentation": sum(1 for p in final if "segmentation" in p),
        "dropped_unknown_image": dropped_unknown_image,
        "dropped_degenerate_box": dropped_degenerate_box,
        "dropped_no_segmentation": dropped_no_segmentation,
    }
    return final, stats


def write_meta(out_json, meta: dict) -> Path:
    out_json = Path(out_json)
    meta_path = out_json.with_name(out_json.stem + "_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    return meta_path


def runtime_meta() -> dict:
    import torch

    return {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def print_header(title: str, fields: dict) -> None:
    width = max((len(k) for k in fields), default=0) + 2
    print("=" * 80)
    print(title)
    for key, value in fields.items():
        print(f"{key + ':':<{width}} {value}")
    print("=" * 80)


def report(out_json, raw_count: int, stats: dict, elapsed: float, meta_path) -> None:
    print(f"Saved predictions: {out_json}")
    print(f"Saved metadata:    {meta_path}")
    print(f"Raw detections:    {raw_count:,}")
    print(f"Saved detections:  {stats['num_saved_predictions']:,}")
    print(f"  with masks:      {stats['num_with_segmentation']:,}")
    print(f"  images covered:  {stats['num_images_with_predictions']:,}")
    for key in ("dropped_unknown_image", "dropped_degenerate_box", "dropped_no_segmentation"):
        if stats[key]:
            print(f"  {key}: {stats[key]:,}")
    print(f"Elapsed seconds:   {elapsed:.1f}")

    maskless = stats["dropped_no_segmentation"]
    if maskless and maskless > 0.1 * max(raw_count, 1):
        print(
            f"WARNING: {maskless:,} of {raw_count:,} detections had no usable mask and were "
            "dropped. Check the mask threshold and the model's mask output before trusting "
            "these numbers; --keep-maskless retains them for bbox AP only."
        )


# ---------------------------------------------------------------------------
# Shared CLI
# ---------------------------------------------------------------------------

def add_common_args(parser) -> None:
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--coco-json", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.001,
        help="Keep detections at or above this score. Low by design: COCO AP "
             "needs the score tail, downstream counting re-thresholds.",
    )
    parser.add_argument("--max-det", type=int, default=300,
                        help="Detections kept per image after sorting by score.")
    parser.add_argument("--mask-threshold", type=float, default=0.5,
                        help="Binarisation threshold for soft masks.")
    parser.add_argument("--category-id", type=int, default=None,
                        help="Override the category id read from the ground truth.")
    parser.add_argument("--keep-maskless", action="store_true",
                        help="Keep detections whose mask is missing or empty. Off by default, "
                             "so bbox AP and segm AP are scored on the same detection set.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true",
                        help="Regenerate even if the prediction JSON already exists.")


def skip_if_done(out_json, overwrite: bool) -> bool:
    out_json = Path(out_json)
    if out_json.exists() and out_json.stat().st_size > 0 and not overwrite:
        print(f"Prediction file already exists: {out_json}")
        print("Skipping. Pass --overwrite to regenerate.")
        return True
    return False
