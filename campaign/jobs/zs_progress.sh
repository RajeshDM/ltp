#!/bin/bash
# Zero-shot failure analysis (C1; analysis only, feeds no table cell).
# For a leave-one-out GADAR fold, on the HELD-OUT domain:
#   1. every periodic snapshot on @val_id (training-size problems) and
#      @val_ood (~1.5x): does any checkpoint solve the domain at small size?
#   2. the selected snapshot on the easy/medium/hard test bands (already
#      reported) again, now with goal progress recorded.
# GABAR_GOAL_PROGRESS logs per problem the most goal atoms ever true at once
# (near miss vs no progress) -> logs/zs_progress/<cfg>.jsonl
#   sbatch ... campaign/jobs/zs_progress.sh p2_loo_jc_no_manyblocks [NPROB]
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}" || exit 1
CONDA_SH=${CONDA_SH:-/nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh}
[ -f "$CONDA_SH" ] && source "$CONDA_SH" && conda activate "${CAMPAIGN_ENV:-di_ltp_1}"
CFG=${1:?config name}; NPROB=${2:-50}
export GABAR_CONSTRAINED_DECODE=1 GABAR_BATCH_EVAL=1
export GABAR_FEATURIZE_WORKERS=$(( $(python -c "import os;print(len(os.sched_getaffinity(0)))") - 1 ))
mkdir -p logs/zs_progress
export GABAR_GOAL_PROGRESS=logs/zs_progress/${CFG}.jsonl
bands=$(python tools/zeroshot_domains.py configs/${CFG}.yaml)
env=$(echo "$bands" | cut -d, -f1 | cut -d@ -f1)
[ -n "$env" ] || { echo "no held-out domain for $CFG"; exit 1; }
echo "[$CFG] held out: $env"
python main.py --config configs/${CFG}.yaml --mode test --device cpu \
    --test-model-metrics periodic --num-models-to-test 10 --num-test-problems $NPROB \
    --test-domains "${env}@val_id,${env}@val_ood" --expid "${CFG}_zsprog_val" \
    > logs/zs_progress/${CFG}_val.log 2>&1 || echo "FAIL val rc=$?"
EPOCH=$(python tools/select_checkpoint.py --config configs/${CFG}.yaml --print-epoch --min-epochs ${MIN_SNAPSHOTS:-10})
python main.py --config configs/${CFG}.yaml --mode test --device cpu \
    --test-model-metrics periodic --test-epochs "$EPOCH" --num-models-to-test 1 \
    --num-test-problems $NPROB --test-domains "$bands" --expid "${CFG}_zsprog_bands" \
    > logs/zs_progress/${CFG}_bands.log 2>&1 || echo "FAIL bands rc=$?"
grep -ah "No models found\|Traceback" logs/zs_progress/${CFG}_*.log | head -3
echo "[$CFG] done: $(wc -l < $GABAR_GOAL_PROGRESS) problem records"
