#!/bin/bash
# After a dive training finishes: evaluate its snapshots on val_ood + easy + medium.
cd /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp; source /etc/profile.d/z99_slurm.sh
CFG=$1; TAG=$2; JOB=$3; shift 3
until sacct -n -X -j $JOB -o State | grep -q -E "COMPLETED|FAILED|TIMEOUT|CANCELLED"; do sleep 60; done
EXTRA_ARGS="--num-models-to-test 10 $*" sbatch -p dgx2 -c 32 --mem=128G -t 6:00:00 -J gadar-blocksdive -o logs/blocks_dive/eval_${TAG}_%j.out \
  logs/blocks_dive/run_dump.sh $CFG 50,100,150,200,250,300,350,400,450,500 val_ood,easy,medium eval_$TAG
