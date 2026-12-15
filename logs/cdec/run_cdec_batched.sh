#!/bin/bash
# Constrained decoding on the BATCHED evaluator (beam_search_parallel_constrained)
# with rollout workers: the outcome-parity and speed check against the
# sequential runs in logs/cdec/run_cdec.sh (same checkpoints, same problems).
#   sbatch ... logs/cdec/run_cdec_batched.sh <config> <domain:count>
set -u
cd /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp || exit 1
source /nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh && conda activate di_ltp_1
CFG=$1; TD=$2
W=$(( $(nproc) - 1 )); [ "$W" -lt 1 ] && W=1
echo "batched cdec eval $CFG on $TD, workers=$W, $(hostname), job ${SLURM_JOB_ID:-?}, $(date '+%F %T')"
T0=$SECONDS
GABAR_CONSTRAINED_DECODE=1 GABAR_BATCH_EVAL=1 GABAR_FEATURIZE_WORKERS=$W PYTHONHASHSEED=42 \
    python main.py --config "configs/$CFG.yaml" --mode test --device cuda:0 \
    --test-domains "$TD" --test-model-metrics combined --num-models-to-test 1 \
    --expid "${CFG}_cdecb"
rc=$?
echo "rc=$rc elapsed=$((SECONDS - T0))s $(date '+%F %T')"
exit $rc
