#!/bin/bash
# Beam-width test (RUNS_STATUS 2026-11-26): unconstrained decoding with more
# candidates. Candidates per step = A schemas x K^arity objects (the beam is
# an unpruned tree), suite default A=2 K=3.
#   sbatch ... logs/beam/run_beam.sh <config> <domain:count> <A> <K>
set -u
cd /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp || exit 1
source /nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh && conda activate di_ltp_1
CFG=$1; TD=$2; A=$3; K=$4
echo "beam eval $CFG on $TD, A=$A K=$K, $(hostname), job ${SLURM_JOB_ID:-?}, $(date '+%F %T')"
unset GABAR_CONSTRAINED_DECODE
GABAR_BATCH_EVAL=1 GABAR_FEATURIZE_WORKERS=3 PYTHONHASHSEED=42 python main.py --config "configs/$CFG.yaml" \
    --mode test --device cuda:0 --test-domains "$TD" --test-model-metrics combined \
    --num-models-to-test 1 --action-options "$A" --object-options "$K" --expid "${CFG}_a${A}k${K}"
rc=$?
echo "rc=$rc $(date '+%F %T')"
exit $rc
