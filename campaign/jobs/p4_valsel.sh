#!/bin/bash
# Both checkpoint-selection signals of a p4 (bigger-data) fold on the NEW
# validation split, val_band (tools/install_val_band.py; 2026-12-06, user:
# "do both loss and coverage to find out which is a better metric"). C1.
#   1. --mode valloss: per training domain, teacher-forced loss + top-1 action
#      accuracy of every periodic snapshot on <d>_xl@val_band
#      -> cache/results/<cfg>_valloss/valloss_val_band.json
#   2. coverage: every snapshot (or EPOCHS=a,b,...) rolled out on each training
#      domain's val_band, sharded per domain (CLAUDE.md hazard 16)
#      -> logs/valsel/<cfg>_valband.jsonl (GABAR_GOAL_PROGRESS rows, appended)
# The held-out domain never enters. tools/valsel_compare.py reads both.
#   sbatch -p dgx2 --gres=gpu:1 -c 64 --mem=200G -t 12:00:00 --constraint=el9 campaign/jobs/p4_valsel.sh p4_loo_jcbig_no_spanner
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}" || exit 1
CONDA_SH=${CONDA_SH:-/nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh}
source "$CONDA_SH" && conda activate "${CAMPAIGN_ENV:-di_ltp_1}"
CFG=${1:?config}
mkdir -p logs/valsel
stamp=$(date +%Y%m%d_%H%M); start=$(date +%s)
dev=$(python -c "import torch;print('cuda:0' if torch.cuda.is_available() else 'cpu')")

if [ -z "${SKIP_LOSS:-}" ]; then
  python main.py --config configs/$CFG.yaml --mode valloss --val-split val_band --device $dev \
    > logs/valsel/${CFG}_valloss_${stamp}.log 2>&1 || { echo "valloss FAILED"; tail -5 logs/valsel/${CFG}_valloss_${stamp}.log; }
  grep "^\[valloss\]" logs/valsel/${CFG}_valloss_${stamp}.log
  echo "valloss: $(( $(date +%s) - start )) s"
fi

[ -n "${SKIP_COVERAGE:-}" ] && exit 0
export GABAR_CONSTRAINED_DECODE=1 GABAR_BATCH_EVAL=1 GABAR_FEATURIZE_WORKERS=0
export GABAR_GOAL_PROGRESS=logs/valsel/${CFG}_valband.jsonl
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3} MKL_NUM_THREADS=${OMP_NUM_THREADS:-3}
cores=$(python -c "import os;print(len(os.sched_getaffinity(0)))")
SHARDS=${SHARDS:-$(( cores / 4 > 1 ? cores / 4 : 1 ))}
if [ -n "${EPOCHS:-}" ]; then
  EP="--test-epochs $EPOCHS --num-models-to-test $(echo "$EPOCHS" | tr ',' '\n' | wc -l)"
else
  EP="--num-models-to-test 20"
fi
doms=$(python -c "
import yaml; print(' '.join(d.strip() for d in yaml.safe_load(open('configs/$CFG.yaml'))['domains'].split(',')))")
PDDL=$(python -c "import pddlgym,os;print(os.path.join(os.path.dirname(pddlgym.__file__),'pddl'))")
# one task per (domain, shard): ~4 problems each, SHARDS at a time
tasks=$(for d in $doms; do n=$(ls $PDDL/${d}_val_band/*.pddl | wc -l)
          python tools/shard_plan.py $n $(( (n + 3) / 4 )) | sed "s/^/$d /"; done)
echo "$tasks" | wc -l | xargs echo "coverage tasks:"
echo "$tasks" | xargs -P $SHARDS -L 1 bash -c '
  python main.py --config configs/'$CFG'.yaml --mode test --device cpu \
    --test-model-metrics periodic '"$EP"' \
    --starting-test-number $1 --num-test-problems $2 \
    --test-domains "$0@val_band" --expid '$CFG'_valsel \
    > logs/valsel/'$CFG'_cov_'$stamp'_$0_s$1.log 2>&1'
echo "done ($CFG, $SHARDS concurrent, $(( $(date +%s) - start )) s)"
grep -l "Traceback\|NO MODELS" logs/valsel/${CFG}_cov_${stamp}_*.log 2>/dev/null | head -3
