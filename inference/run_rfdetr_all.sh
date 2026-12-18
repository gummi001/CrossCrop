#!/bin/bash
# RF-DETR-Seg on every dataset, or on those in CROSSCROP_DATASETS.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
check_env rtdetrseg

GPU=${1:-0}
MODEL_ID=RF-DETR-Seg-xl
CHECKPOINT="$WEIGHTS_DIR/RF-DETR-Seg-xl/seed-unset/RF-DETR-Seg-xl_seed-unset.pth"
SCORE_THRESHOLD=${SCORE_THRESHOLD:-0.001}
MAX_DET=${MAX_DET:-300}

require_path "checkpoint" "$CHECKPOINT"

for DS in "${DATASETS[@]}"; do
  require_path "dataset" "$(dataset_coco "$DS")"
  banner "$MODEL_ID on $DS"

  CUDA_VISIBLE_DEVICES=$GPU python "$SCRIPTS_DIR/infer_rfdetr_seg.py" \
    --model-id "$MODEL_ID" \
    --checkpoint "$CHECKPOINT" \
    --image-dir "$(dataset_images "$DS")" \
    --coco-json "$(dataset_coco "$DS")" \
    --out-json "$(prediction_json "$MODEL_ID" "$DS")" \
    --score-threshold "$SCORE_THRESHOLD" \
    --max-det "$MAX_DET" \
    --model-class "${RFDETR_CLASS:-RFDETRSegXLarge}" \
    --resolution "${RFDETR_RESOLUTION:-1008}" \
    --device cuda:0
done

echo ""
echo "RF-DETR-Seg predictions complete."
