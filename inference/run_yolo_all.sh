#!/bin/bash
# YOLO26x-Seg on every dataset, or on those in CROSSCROP_DATASETS.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
check_env stomata_yolo

GPU=${1:-0}
MODEL_ID=YOLO26-Seg
WEIGHTS="$WEIGHTS_DIR/YOLO26-Seg/seed0/YOLO26-Seg_seed0.pt"
SCORE_THRESHOLD=${SCORE_THRESHOLD:-0.001}
MAX_DET=${MAX_DET:-300}
NMS_IOU=${NMS_IOU:-0.7}

require_path "weights" "$WEIGHTS"

for DS in "${DATASETS[@]}"; do
  require_path "dataset" "$(dataset_coco "$DS")"
  banner "$MODEL_ID on $DS"

  CUDA_VISIBLE_DEVICES=$GPU python "$SCRIPTS_DIR/infer_yolo_seg.py" \
    --model-id "$MODEL_ID" \
    --weights "$WEIGHTS" \
    --image-dir "$(dataset_images "$DS")" \
    --coco-json "$(dataset_coco "$DS")" \
    --out-json "$(prediction_json "$MODEL_ID" "$DS")" \
    --score-threshold "$SCORE_THRESHOLD" \
    --max-det "$MAX_DET" \
    --nms-iou "$NMS_IOU" \
    ${IMGSZ:+--imgsz "$IMGSZ"} \
    --device cuda:0
done

echo ""
echo "YOLO26-Seg predictions complete."
