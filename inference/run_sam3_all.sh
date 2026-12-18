#!/bin/bash
# SAM 3 on every dataset, or on those in CROSSCROP_DATASETS.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
check_env sam3

GPU=${1:-0}
MODEL_ID=SAM3
FINETUNED="$WEIGHTS_DIR/SAM3/seed123/SAM3_seed123.pt"
TEXT_PROMPT=${SAM3_TEXT_PROMPT:-stomata}
SCORE_THRESHOLD=${SCORE_THRESHOLD:-0.001}
MAX_DET=${MAX_DET:-300}

require_path "fine-tuned checkpoint" "$FINETUNED"
require_path "base weights" "$SAM3_BASE_WEIGHTS"
require_path "BPE vocabulary" "$SAM3_BPE_PATH"

for DS in "${DATASETS[@]}"; do
  require_path "dataset" "$(dataset_coco "$DS")"
  banner "$MODEL_ID on $DS"

  CUDA_VISIBLE_DEVICES=$GPU python "$SCRIPTS_DIR/infer_sam3_is.py" \
    --model-id "$MODEL_ID" \
    --base-weights "$SAM3_BASE_WEIGHTS" \
    --finetuned-checkpoint "$FINETUNED" \
    --bpe-path "$SAM3_BPE_PATH" \
    --text-prompt "$TEXT_PROMPT" \
    --image-dir "$(dataset_images "$DS")" \
    --coco-json "$(dataset_coco "$DS")" \
    --out-json "$(prediction_json "$MODEL_ID" "$DS")" \
    --score-threshold "$SCORE_THRESHOLD" \
    --max-det "$MAX_DET" \
    --device cuda:0
done

echo ""
echo "SAM 3 predictions complete."
