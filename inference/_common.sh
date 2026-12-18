#!/bin/bash
# Paths, dataset list and helpers shared by the run_*_all.sh scripts.
SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPTS_DIR/.." && pwd)"
from_repo () { case "$1" in /*) echo "$1" ;; *) echo "$REPO_DIR/$1" ;; esac; }
CROSSCROP_DATA="$(from_repo "${CROSSCROP_DATA:-data}")"
CROSSCROP_WEIGHTS="$(from_repo "${CROSSCROP_WEIGHTS:-weights}")"
CROSSCROP_OUT="$(from_repo "${CROSSCROP_OUT:-outputs}")"
WEIGHTS_DIR="$CROSSCROP_WEIGHTS/native_aug"

SAM2_REPO="${SAM2_REPO:-}"
SAM2_CONFIG="${SAM2_CONFIG:-configs/sam2.1/sam2.1_hiera_l.yaml}"
SAM3_BASE_WEIGHTS="${SAM3_BASE_WEIGHTS:-}"
SAM3_BPE_PATH="${SAM3_BPE_PATH:-}"

ALL_DATASETS=(
  IS-Train IS-Valid IS-Test-2024 IS-Test-2026
  T-ICSHB T-ICLSB T-DCSTW T-DFDW400 T-ICSHP T-DSSS400 T-DFDW200
)

if [ -n "${CROSSCROP_DATASETS:-}" ]; then
  IFS=, read -r -a DATASETS <<< "$CROSSCROP_DATASETS"
else
  DATASETS=("${ALL_DATASETS[@]}")
fi

wanted_model () {
  [ -z "${MODELS:-}" ] && return 0
  case ",${MODELS//[[:space:]]/}," in *,"$1",*) return 0 ;; *) return 1 ;; esac
}

check_env () {
  local expected="$1"
  if [ -n "${CROSSCROP_ENV_CHECK:-}" ] && [ "${CONDA_DEFAULT_ENV:-}" != "$expected" ]; then
    echo "WARNING: expected conda environment '$expected', current is '${CONDA_DEFAULT_ENV:-none}'." >&2
  fi
}

require_path () {
  local label="$1" path="$2"
  if [ -z "$path" ] || [ ! -e "$path" ]; then
    echo "ERROR: $label not found: ${path:-<unset>}" >&2
    exit 1
  fi
}

banner () {
  echo ""
  echo "=============================================================="
  echo "$*"
  echo "=============================================================="
}

dataset_images () { echo "$CROSSCROP_DATA/images/$1"; }
dataset_coco ()   { echo "$CROSSCROP_DATA/annotations/$1.coco.json"; }
prediction_json () {
  local d="$CROSSCROP_OUT/predictions/rerun/$1/run"
  mkdir -p "$d"
  [ -f "$d/system.json" ] || printf '{"system": "%s", "group": "rerun"}\n' "$1" > "$d/system.json"
  echo "$d/$2.json"
}
