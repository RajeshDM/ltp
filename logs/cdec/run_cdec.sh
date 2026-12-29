#!/bin/bash
# Constrained-decoding re-evaluation (RUNS_STATUS 2026-11-26, Rovers entry).
# Sequential evaluator on purpose: GABAR_CONSTRAINED_DECODE is implemented on
# that path only, and GABAR_BATCH_EVAL=1 would silently ignore it.
# Needs a GPU node: ModelManager.load_best_models maps checkpoints to cuda:0,
# so on a CPU-only node nothing loads and main.py reports "No models" rc=0.
#   sbatch ... logs/cdec/run_cdec.sh <config-basename> <domain:count>
set -u
cd /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp || exit 1
source /nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh && conda activate di_ltp_1
CFG=$1; TD=$2
echo "cdec eval $CFG on $TD, $(hostname), job ${SLURM_JOB_ID:-?}, $(date '+%F %T')"
unset GABAR_BATCH_EVAL
GABAR_CONSTRAINED_DECODE=1 PYTHONHASHSEED=42 python main.py --config "configs/$CFG.yaml" \
    --mode test --device cuda:0 --test-domains "$TD" --test-model-metrics combined \
    --num-models-to-test 1 --expid "${CFG}_cdec"
rc=$?
echo "rc=$rc $(date '+%F %T')"
exit $rc
