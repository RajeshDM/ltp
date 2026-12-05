#!/bin/bash
# Bigger-data pilot (C1): train one p4 fold on ONE dgxh GPU for the whole
# 2-day limit (user, 2026-12-04). 200 epochs may not fit; SLURM then stops the
# run at the limit, which is EXPECTED: snapshots every 20 epochs are on disk,
# and campaign/jobs/p4_eval.sh (queued afterany) evaluates what exists.
#   sbatch -p dgxh --gres=gpu:1 -c 8 --mem=<G> -t 2-00:00:00 campaign/jobs/p4_train.sh p4_loo_jcbig_no_visitall
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}" || exit 1
CFG=${1:?config name}
# conda as in campaign/worker_entry.sh (account 2: CAMPAIGN_ENV=ltp_3, CONDA_SH,
# PYTHONPATH=<its pddlgym> exported by the submitter)
CONDA_SH=${CONDA_SH:-/nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh}
[ -f "$CONDA_SH" ] && source "$CONDA_SH" && conda activate "${CAMPAIGN_ENV:-di_ltp_1}"
python -c "import torch, pddlgym" || { echo "REFUSING: env ${CAMPAIGN_ENV:-di_ltp_1} lacks torch/pddlgym"; exit 1; }
[ -n "${SLURM_JOB_ID:-}" ] || { echo "refusing outside SLURM"; exit 1; }
# the collection (p4_collect.sh) is complete: unsolved problems fail fast
# instead of re-planning at 900 s each (failures are not cached)
export GABAR_PLAN_TIMEOUT=1
echo "p4_train $CFG on $(hostname -s) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) job $SLURM_JOB_ID $(date)"
./train_test_scripts/train_queue.sh cuda:0 configs/$CFG.yaml
