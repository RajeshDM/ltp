#!/bin/bash
# Blocks deep dive: rollouts with per-step dumps (GABAR_ROLLOUT_DUMP=1).
#   sbatch -p dgx2 -c 24 --mem=96G -t 2:00:00 logs/blocks_dive/run_dump.sh CFG EPOCH SPLITS TAG [N]
set -u
export PYTHONHASHSEED=0   # --relaxed-plan: deterministic relaxed plans
cd /nfs/hpc/share/dugarp/rajesh/gadar/2_full_repo/ltp || exit 1
source /nfs/hpc/share/dugarp/miniconda3/etc/profile.d/conda.sh && conda activate ltp_3; export PYTHONPATH=/nfs/hpc/share/dugarp/rajesh/gadar/p2/pddlgym
CFG=$1; EP=$2; SPLITS=$3; TAG=$4; N=${5:-50}
dom=$(python -c "import yaml;c=yaml.safe_load(open('configs/$CFG.yaml'));print(c['test_domains'].split(',')[0].split('@')[0])")
export GABAR_CONSTRAINED_DECODE=1 GABAR_BATCH_EVAL=1 GABAR_ROLLOUT_DUMP=1 GABAR_FEATURIZE_WORKERS=0
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export GABAR_GOAL_PROGRESS=logs/blocks_dive/$TAG.jsonl
cores=$(python -c "import os;print(len(os.sched_getaffinity(0)))"); SHARDS=$(( cores / 4 > 1 ? cores / 4 : 1 ))
i=0; while read s k; do i=$((i+1))
  python main.py --config configs/$CFG.yaml --mode test --device cpu \
    --test-model-metrics periodic --test-epochs "$EP" --num-models-to-test 1 \
    --starting-test-number $s --num-test-problems $k ${EXTRA_ARGS:-} \
    --test-domains "$(echo $SPLITS | tr ',' '\n' | sed "s/^/${dom}@/" | paste -sd,)" --expid blocksdive_$TAG \
    > logs/blocks_dive/${TAG}_s$i.log 2>&1 &
done < <(python tools/shard_plan.py $N $SHARDS)
wait; echo "done $TAG"; grep -l Traceback logs/blocks_dive/${TAG}_s*.log | head -3
