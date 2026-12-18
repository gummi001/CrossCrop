#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1

[ -n "$1" ] || { echo "!!! pass the run id"; exit 1; }
cd "$SLURM_SUBMIT_DIR" || exit 1
echo "=== $(date '+%F %T') job $SLURM_JOB_ID on $(hostname), GPUs $CUDA_VISIBLE_DEVICES, run $1"

busy () { nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1024' | wc -l; }
for i in $(seq 1 12); do
  [ "$(busy)" -eq 0 ] && break
  echo "!!! $(date '+%T') an assigned GPU on $(hostname) holds > 1 GB; waiting 5 min ($i/12)"
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
  sleep 300
done
[ "$(busy)" -eq 0 ] || { echo "!!! still busy after 1 h; resubmit this run with SBATCH_EXCLUDE=$(hostname)"; exit 1; }
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
bash trainer/cr_run.sh "$1" "${2:-full}"
