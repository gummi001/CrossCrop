#!/usr/bin/env bash
# Score every system on every dataset and write the result tables. CPU only; needs python scripts/download.py eval.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CROSSCROP_DATA:=data}"
: "${CROSSCROP_OUT:=outputs}"
export CROSSCROP_DATA CROSSCROP_OUT
PY="${PYTHON:-python}"
echo "== 1/2 scoring/score.py"
"$PY" scoring/score.py --data "$CROSSCROP_DATA" --out "$CROSSCROP_OUT/scoring" --jobs "${JOBS:-4}"
echo "== 2/2 paper/build_numbers.py"
"$PY" paper/build_numbers.py --results "$CROSSCROP_OUT/scoring" --out "$CROSSCROP_OUT/paper"
