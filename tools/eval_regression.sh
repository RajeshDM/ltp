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
# Checks: actions seq==batch==shard (compare_score_traces.py --action-only);
# per-problem outcomes batch==pool==shard and batch==golden
# (tools/compare_progress.py). Exit 1 on any mismatch.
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
  for pair in "seq batch" "batch shardall"; do
    set -- $pair
    f=$(python compare_score_traces.py $OUT/${F}_$1.trace $OUT/${F}_$2.trace --action-only 2>&1 | grep -aoE "[0-9]+ forked" | head -1 | awk '{print $1}')
    if [ "${f:-x}" = "0" ]; then echo "  actions $1 vs $2: SAME"; else echo "  actions $1 vs $2: ${f:-?} FORKED"; status=1; fi
  done
  for m in pool shard; do
    r=$(python tools/compare_progress.py $OUT/${F}_batch.jsonl $OUT/${F}_$m.jsonl) || status=1
    echo "  outcomes batch vs $m: $(echo "$r" | head -1)"; echo "$r" | tail -n +2 | head -5
  done
  if [ "${UPDATE_GOLDEN:-0}" = 1 ]; then python tools/compare_progress.py --golden $GOLD --fixture $F $OUT/${F}_batch.jsonl --update
  else r=$(python tools/compare_progress.py --golden $GOLD --fixture $F $OUT/${F}_batch.jsonl) || status=1
       echo "  outcomes vs golden: $(echo "$r" | head -1)"; echo "$r" | tail -n +2 | head -5; fi
done
[ $status = 0 ] && echo "EVAL REGRESSION: PASS" || echo "EVAL REGRESSION: FAIL"
exit $status
