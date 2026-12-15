#!/bin/bash
# LAMA on one domain's new-split candidates (tools/solve_split_candidates.py).
#   solve.sh <domain> [splits] [extra args]
set -u
cd /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp || exit 1
source /nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh && conda activate di_ltp_1
echo "solve $1 ${2:-all} on $(hostname), job ${SLURM_JOB_ID:-?}, $(date '+%F %T')"
python tools/solve_split_candidates.py --build /nfs/hpc/share/mangannr/di_ltp/splits_build --domain "$1" --timeout 600 --retry-failed ${2:+--splits "$2"}
echo "rc=$? $(date '+%F %T')"
