#!/bin/bash
# Test trained ipc2023_* configs on the 90 problems of their domain. Problems
# that already have a result are skipped: submit again after a time limit.
#   sbatch -p dgx2 --gres=gpu:1 -c 16 --mem=120G -t 1-00:00:00 campaign/jobs/ipc2023_eval.sh --epoch 500 configs/ipc2023_gabar_ferry.yaml ...
# JOBS=N processes at a time (default cores/4), BANDS=easy,medium.
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}" || exit 1
source "${CONDA_SH:-/nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh}" && conda activate "${CAMPAIGN_ENV:-di_ltp_1}"
[ -n "${SLURM_JOB_ID:-}" ] || { echo "refusing outside SLURM"; exit 1; }
python tools/ipc2023_eval.py --bands "${BANDS:-easy,medium,hard}" ${JOBS:+--jobs $JOBS} "$@"
