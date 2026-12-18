#!/bin/bash
set -o pipefail
RID="$1"; MODE="${2:-full}"
[ -n "$RID" ] || { echo "!!! usage: cr_run.sh <run id> [full|smoke|check|infer]"; exit 1; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/.." || exit 1
source "$HERE/cr_site.env" || { echo "!!! cannot source $HERE/cr_site.env (copy cr_site.example.env)"; exit 1; }
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
source "$CONDA_SH" || { echo "!!! cannot source $CONDA_SH"; exit 1; }

ENV=$(python3 "$HERE/cr_registry.py" field "$RID" env) || exit 1
TRAINER=$(python3 "$HERE/cr_registry.py" field "$RID" trainer) || exit 1
case "$MODE" in
  full) FLAG="" ;; smoke) FLAG="--smoke" ;; check) FLAG="--check" ;; infer) FLAG="--infer-only" ;;
  *) echo "!!! unknown mode $MODE"; exit 1 ;;
esac
conda activate "$ENV" || { echo "!!! cannot activate $ENV"; exit 1; }
echo "=== $(date '+%F %T') $RID: $TRAINER in $ENV, mode $MODE, GPUs ${CUDA_VISIBLE_DEVICES:-none}"
python "$HERE/$TRAINER" --run-id "$RID" $FLAG
rc=$?
echo "=== $(date '+%F %T') $RID: exit $rc"
exit $rc
