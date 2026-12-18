#!/bin/bash
# Mask R-CNN and CMRCNN (Detectron2) on every dataset, or on those in CROSSCROP_DATASETS.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
check_env stomata_d2

GPU=${1:-0}
SCORE_THRESHOLD=${SCORE_THRESHOLD:-0.001}
MAX_DET=${MAX_DET:-300}

run_model () {
  local model_id="$1" config="$2" weights="$3" dataset="$4"

  wanted_model "$model_id" || return 0

  require_path "config"  "$config"
  require_path "weights" "$weights"
  require_path "dataset" "$(dataset_coco "$dataset")"

  banner "$model_id on $dataset"

  CUDA_VISIBLE_DEVICES=$GPU python "$SCRIPTS_DIR/infer_detectron2_seg.py" \
    --model-id "$model_id" \
    --config "$config" \
    --weights "$weights" \
    --image-dir "$(dataset_images "$dataset")" \
    --coco-json "$(dataset_coco "$dataset")" \
    --out-json "$(prediction_json "$model_id" "$dataset")" \
    --score-threshold "$SCORE_THRESHOLD" \
    --max-det "$MAX_DET" \
    --device cuda:0
}

for DS in "${DATASETS[@]}"; do
  run_model "M-R-CNN" \
    "$WEIGHTS_DIR/M-R-CNN/seed42/training/run_config/config.yaml" \
    "$WEIGHTS_DIR/M-R-CNN/seed42/M-R-CNN_seed42.pth" \
    "$DS"

  run_model "C-M-R-CNN" \
    "$WEIGHTS_DIR/C-M-R-CNN/seed42/training/run_config/config.yaml" \
    "$WEIGHTS_DIR/C-M-R-CNN/seed42/C-M-R-CNN_seed42.pth" \
    "$DS"
done

echo ""
echo "Detectron2 predictions complete."
