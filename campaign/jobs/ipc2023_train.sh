#!/bin/bash
# Train ipc2023_* configs one after another on one GPU (C1), after
# campaign/jobs/ipc2023_collect.sh has made their plans and graphs.
#   sbatch -p dgx2 --gres=gpu:1 -c 4 --mem=64G -t 2-00:00:00 campaign/jobs/ipc2023_train.sh configs/ipc2023_gabar_ferry.yaml ...
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}" || exit 1
source "${CONDA_SH:-/nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh}" && conda activate "${CAMPAIGN_ENV:-di_ltp_1}"
[ -n "${SLURM_JOB_ID:-}" ] || { echo "refusing outside SLURM"; exit 1; }
# Problems LAMA could not solve are not cached: fail them at once, do not re-plan.
export GABAR_PLAN_TIMEOUT=1
./train_test_scripts/train_queue.sh cuda:0 "$@"
rc=0
for c in "$@"; do
    n=$(basename "$c" .yaml)
    [ "$(cat logs/${n}_mode_train.exit 2>/dev/null)" = 0 ] || { echo "NOT TRAINED: $n (logs/${n}_mode_train.log)"; rc=1; }
done
exit $rc
