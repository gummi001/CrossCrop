#!/usr/bin/env bash
# The analyses of the paper (error and box decomposition, density, threshold calibration, scale correction, zoom). Run after run_scoring.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CROSSCROP_DATA:=data}"
: "${CROSSCROP_OUT:=outputs}"
export CROSSCROP_DATA CROSSCROP_OUT
PY="${PYTHON:-python}"
echo "== 1/8 analysis/prepare.py"
"$PY" analysis/prepare.py
echo "== 2/8 analysis/error_decomposition.py"
"$PY" analysis/error_decomposition.py
echo "== 3/8 analysis/threshold_calibration.py"
"$PY" analysis/threshold_calibration.py
echo "== 4/8 analysis/scale_correction.py"
"$PY" analysis/scale_correction.py
echo "== 5/8 analysis/guard_counts.py"
"$PY" analysis/guard_counts.py
echo "== 6/8 analysis/density.py"
"$PY" analysis/density.py
echo "== 7/8 analysis/box_decomposition.py"
"$PY" analysis/box_decomposition.py
echo "== 8/8 analysis/zoom.py"
"$PY" analysis/zoom.py
