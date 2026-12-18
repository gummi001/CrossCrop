#!/bin/bash
# G-DINO+SAM 2.1 and GTbox+SAM 2.1 on every dataset, or on those in CROSSCROP_DATASETS.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
check_env sam21

GPU=${1:-0}
SAM2_CKPT="$WEIGHTS_DIR/SAM2.1/seed123/SAM2.1_seed123.pt"
GDINO_DIR="$WEIGHTS_DIR/GDINO/seed42"

TEXT_PROMPT=${GDINO_TEXT_PROMPT:-"stomata."}
BOX_THRESHOLD=${GDINO_BOX_THRESHOLD:-0.001}
TEXT_THRESHOLD=${GDINO_TEXT_THRESHOLD:-0.20}
NMS_IOU=${GDINO_NMS_IOU:-0.50}
SCORE_THRESHOLD=${SCORE_THRESHOLD:-0.001}
MAX_DET=${MAX_DET:-300}
BOX_CHUNK=${BOX_CHUNK:-64}

require_path "SAM 2.1 repo" "$SAM2_REPO"
require_path "SAM 2.1 checkpoint" "$SAM2_CKPT"
require_path "Grounding DINO dir" "$GDINO_DIR"

for DS in "${DATASETS[@]}"; do
  require_path "dataset" "$(dataset_coco "$DS")"

  if wanted_model "GDINO-SAM2.1"; then
  banner "GDINO-SAM2.1 on $DS"
  CUDA_VISIBLE_DEVICES=$GPU python "$SCRIPTS_DIR/infer_sam21.py" \
    --model-id "GDINO-SAM2.1" \
    --box-source gdino \
    --sam2-repo "$SAM2_REPO" \
    --sam2-config "$SAM2_CONFIG" \
    --sam2-checkpoint "$SAM2_CKPT" \
    --gdino-dir "$GDINO_DIR" \
    --text-prompt "$TEXT_PROMPT" \
    --box-threshold "$BOX_THRESHOLD" \
    --text-threshold "$TEXT_THRESHOLD" \
    --nms-iou "$NMS_IOU" \
    --box-chunk "$BOX_CHUNK" \
    --image-dir "$(dataset_images "$DS")" \
    --coco-json "$(dataset_coco "$DS")" \
    --out-json "$(prediction_json "GDINO-SAM2.1" "$DS")" \
    --score-threshold "$SCORE_THRESHOLD" \
    --max-det "$MAX_DET" \
    --device cuda:0
  fi

  if wanted_model "GTbox-SAM2.1"; then
  banner "GTbox-SAM2.1 on $DS"
  CUDA_VISIBLE_DEVICES=$GPU python "$SCRIPTS_DIR/infer_sam21.py" \
    --model-id "GTbox-SAM2.1" \
    --box-source gt \
    --sam2-repo "$SAM2_REPO" \
    --sam2-config "$SAM2_CONFIG" \
    --sam2-checkpoint "$SAM2_CKPT" \
    --box-chunk "$BOX_CHUNK" \
    --image-dir "$(dataset_images "$DS")" \
    --coco-json "$(dataset_coco "$DS")" \
    --out-json "$(prediction_json "GTbox-SAM2.1" "$DS")" \
    --score-threshold 0.0 \
    --max-det "$MAX_DET" \
    --device cuda:0
  fi
done

echo ""
echo "SAM 2.1 predictions complete."
