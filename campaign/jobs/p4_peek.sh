#!/bin/bash
# Interim look at a running p4 fold (C1; analysis only - no selection, no
# test bands): the given snapshot epochs on the HELD-OUT domain's Val-ID and
# Val-OOD, with goal progress -> logs/zs_progress/<cfg>_peek.jsonl.
#   sbatch -p dgx2 -c 32 --mem=96G -t 2:00:00 --constraint=el9 campaign/jobs/p4_peek.sh p4_loo_jcbig_no_spanner 20,40
# Account 2: export CAMPAIGN_ENV=ltp_3 CONDA_SH=... PYTHONPATH=<its pddlgym> before sbatch.
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}" || exit 1
CONDA_SH=${CONDA_SH:-/nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh}
source "$CONDA_SH" && conda activate "${CAMPAIGN_ENV:-di_ltp_1}"
CFG=${1:?config}; EPOCHS=${2:?comma-separated epochs}
n=$(echo "$EPOCHS" | tr ',' '\n' | wc -l)
env=$(python tools/zeroshot_domains.py configs/$CFG.yaml | cut -d, -f1 | cut -d@ -f1)
export GABAR_CONSTRAINED_DECODE=1 GABAR_BATCH_EVAL=1
export GABAR_FEATURIZE_WORKERS=$(( $(python -c "import os;print(len(os.sched_getaffinity(0)))") - 1 ))
mkdir -p logs/zs_progress
export GABAR_GOAL_PROGRESS=logs/zs_progress/${CFG}_peek.jsonl
python main.py --config configs/$CFG.yaml --mode test --device cpu \
  --test-model-metrics periodic --test-epochs "$EPOCHS" --num-models-to-test $n --num-test-problems 50 \
  --test-domains "${env}@val_id,${env}@val_ood" --expid ${CFG}_peek \
  > logs/zs_progress/${CFG}_peek_$(date +%Y%m%d_%H%M).log 2>&1
echo "rc=$? ($CFG epochs $EPOCHS on $env)"
