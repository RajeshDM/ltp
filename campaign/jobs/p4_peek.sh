#!/bin/bash
# Interim look at a running p4 fold (C1; analysis only - no selection, no
# test bands): the given snapshot epochs on the HELD-OUT domain's Val-ID and
# Val-OOD, with goal progress -> logs/zs_progress/<cfg>_peek.jsonl.
#   sbatch -p dgx2 -c 64 --mem=200G -t 2:00:00 --constraint=el9 campaign/jobs/p4_peek.sh p4_loo_jcbig_no_spanner 20,40
# Account 2: export CAMPAIGN_ENV=ltp_3 CONDA_SH=... PYTHONPATH=<its pddlgym> before sbatch.
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}" || exit 1
CONDA_SH=${CONDA_SH:-/nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh}
source "$CONDA_SH" && conda activate "${CAMPAIGN_ENV:-di_ltp_1}"
CFG=${1:?config}; EPOCHS=${2:?comma-separated epochs}
n=$(echo "$EPOCHS" | tr ',' '\n' | wc -l)
env=$(python tools/zeroshot_domains.py configs/$CFG.yaml | cut -d, -f1 | cut -d@ -f1)
export GABAR_CONSTRAINED_DECODE=1 GABAR_BATCH_EVAL=1
mkdir -p logs/zs_progress
export GABAR_GOAL_PROGRESS=logs/zs_progress/${CFG}_peek.jsonl
# Sharded (CLAUDE.md hazard 16): SHARDS concurrent processes, ~3 cores each,
# no rollout workers - the forward pass dominates long rollouts on CPU.
cores=$(python -c "import os;print(len(os.sched_getaffinity(0)))")
SHARDS=${SHARDS:-$(( cores / 4 > 1 ? cores / 4 : 1 ))}; N=50; per=$(( (N + SHARDS - 1) / SHARDS ))
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3} MKL_NUM_THREADS=${OMP_NUM_THREADS:-3} GABAR_FEATURIZE_WORKERS=0
stamp=$(date +%Y%m%d_%H%M); start=$(date +%s)
for i in $(seq 0 $((SHARDS-1))); do
  s=$(( i * per )); k=$(( N - s < per ? N - s : per )); [ $k -le 0 ] && continue
  python main.py --config configs/$CFG.yaml --mode test --device cpu \
    --test-model-metrics periodic --test-epochs "$EPOCHS" --num-models-to-test $n \
    --starting-test-number $s --num-test-problems $k \
    --test-domains "${env}@val_id,${env}@val_ood" --expid ${CFG}_peek \
    > logs/zs_progress/${CFG}_peek_${stamp}_s$i.log 2>&1 &
done
wait
echo "done ($CFG epochs $EPOCHS on $env, $SHARDS shards, $(( $(date +%s) - start )) s)"
grep -l "Traceback" logs/zs_progress/${CFG}_peek_${stamp}_s*.log 2>/dev/null | head -3
