#!/bin/bash
# LAMA plans and GABAR graphs of the ten ipc2023_* domains (training + the two
# validation sets), once, before training. CPU only; el9 only (Fast Downward).
#   sbatch -p share -c 12 --mem=120G -t 12:00:00 --constraint=el9 campaign/jobs/ipc2023_collect.sh [domain ...]
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}" || exit 1
source "${CONDA_SH:-/nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh}" && conda activate "${CAMPAIGN_ENV:-di_ltp_1}"
[ -n "${SLURM_JOB_ID:-}" ] || { echo "refusing outside SLURM"; exit 1; }
grep -q "release 9" /etc/redhat-release || { echo "refusing on $(hostname): not el9 (Fast Downward does not run)"; exit 1; }
[ -d data/ipc2023 ] || { echo "run python tools/install_ipc2023.py first"; exit 1; }
[ $# -gt 0 ] || set -- blocksworld childsnack ferry floortile miconic rovers satellite sokoban spanner transport
export GABAR_PLAN_TIMEOUT=${GABAR_PLAN_TIMEOUT:-300} OMP_NUM_THREADS=1
mkdir -p logs/ipc2023
for d in "$@"; do
    python main.py --config configs/ipc2023_gabar_$d.yaml --mode collect --device cpu > logs/ipc2023/collect_$d.log 2>&1 &
done
wait
rc=0
for d in "$@"; do
    log=logs/ipc2023/collect_$d.log
    printf '%-12s %s  (no plan: %s)\n' "$d" "$(grep -h '\[collect\]' "$log" | tail -1)" "$(grep -c 'Planning failed' "$log")"
    grep -q '\[collect\]' "$log" || { echo "  FAILED, see $log"; rc=1; }
done
exit $rc
