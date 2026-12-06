#!/bin/bash
# Evaluation regression test (C1 infrastructure): do the execution modes
# agree, and do they still match the pinned golden outcomes?
#
# Fixtures (pinned checkpoints, small problem sets, chosen to cover a domain
# that is solved, one with long multi-step plans, and one that loops to the
# step limit and so exercises the revisit-fallback RNG):
#   visitall  p2_loo_jc_no_visitall  epoch 100  visitall_ipcc@val_ood   8 problems
#   logistics p2_sd_jc_logistics     epoch 50   logistics_ipcc@easy     8 problems
#   rovers    p2_loo_jc_no_rovers    epoch 100  rovers_ipcc@val_ood     4 problems
# Modes, all on CPU with constrained decoding:
#   seq   one problem at a time (the reference implementation; traced)
#   batch GABAR_BATCH_EVAL=1 (traced, goal progress)
#   pool  batch + 4 rollout workers (goal progress; tracing is refused there)
#   shard batch, problems split over 4 concurrent processes via
#         tools/shard_plan.py (traced, goal progress)
# Checks (tools/eval_regression_check.py): score traces seq/shard vs batch and
# golden vs batch, per-problem outcomes shard/pool/golden vs batch. TIE-AWARE:
# a difference that starts at a near-tie (scores within REGR_TOL, default
# 1e-2) is floating-point drift between machines/CPU vs GPU/thread counts and
# is reported as an excused fork, not a failure. Safe on any node, CPU or GPU
# (on a GPU node the forward pass runs on the GPU, CLAUDE.md hazard 15).
# Exit 1 only on a difference no near-tie explains.
#   sbatch -p dgx2 -c 32 --mem=96G -t 3:00:00 --constraint=el9 tools/eval_regression.sh
#   UPDATE_GOLDEN=1 ...   rewrite tests/golden/eval_regression.json (known-good code only)
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}" || exit 1
source /nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh && conda activate di_ltp_1
OUT=${OUT:-logs/eval_regression_$(date +%Y%m%d_%H%M%S)}; mkdir -p $OUT
GOLD=tests/golden/eval_regression.json
FIXTURES="visitall:p2_loo_jc_no_visitall:100:visitall_ipcc@val_ood:8 logistics:p2_sd_jc_logistics:50:logistics_ipcc@easy:8 rovers:p2_loo_jc_no_rovers:100:rovers_ipcc@val_ood:4"
export GABAR_CONSTRAINED_DECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
status=0
python -c "import sys; sys.path.insert(0,'tools'); import json, eval_regression_check as c; json.dump(c.host_info(), open('$OUT/host.json','w'))"
head -c 300 $OUT/host.json; echo
ev() {  # name cfg epoch dom start count extra-env...
  local name=$1 cfg=$2 ep=$3 dom=$4 s=$5 n=$6; shift 6
  env "$@" python main.py --config configs/$cfg.yaml --mode test --device cpu \
    --test-model-metrics periodic --test-epochs $ep --num-models-to-test 1 \
    --starting-test-number $s --num-test-problems $n --test-domains "$dom" \
    --expid regr_$name > $OUT/$name.log 2>&1 || echo "FAIL run $name (see $OUT/$name.log)"
}
for fx in $FIXTURES; do
  IFS=: read F CFG EP DOM N <<< "$fx"
  echo "=== $F ($CFG epoch $EP, $DOM, $N problems)"
  ev ${F}_seq   $CFG $EP $DOM 0 $N GABAR_TRACE_SCORES=$OUT/${F}_seq.trace GABAR_FEATURIZE_WORKERS=0 &
  ev ${F}_batch $CFG $EP $DOM 0 $N GABAR_BATCH_EVAL=1 GABAR_FEATURIZE_WORKERS=0 GABAR_TRACE_SCORES=$OUT/${F}_batch.trace GABAR_GOAL_PROGRESS=$OUT/${F}_batch.jsonl &
  ev ${F}_pool  $CFG $EP $DOM 0 $N GABAR_BATCH_EVAL=1 GABAR_FEATURIZE_WORKERS=4 GABAR_GOAL_PROGRESS=$OUT/${F}_pool.jsonl &
  i=0; while read s c; do
    ev ${F}_shard$i $CFG $EP $DOM $s $c GABAR_BATCH_EVAL=1 GABAR_FEATURIZE_WORKERS=0 GABAR_TRACE_SCORES=$OUT/${F}_shard$i.trace GABAR_GOAL_PROGRESS=$OUT/${F}_shard.jsonl &
    i=$((i+1)); done < <(python tools/shard_plan.py $N 4)
  wait
  cat $OUT/${F}_shard*.trace > $OUT/${F}_shardall.trace 2>/dev/null
  if [ "${UPDATE_GOLDEN:-0}" = 1 ]; then python tools/eval_regression_check.py $OUT $F --update
  else python tools/eval_regression_check.py $OUT $F || status=1; fi
done
[ $status = 0 ] && echo "EVAL REGRESSION: PASS" || echo "EVAL REGRESSION: FAIL"
exit $status
