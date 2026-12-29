#!/bin/bash
# After a training job: evaluate its loss-rule snapshot (tools/select_checkpoint.py on the
# training log) on easy/medium/hard, via run_dump.sh, with the given main.py flags (e.g. --seed 11).
#   sbatch --dependency=afterok:<train> -p preempt --requeue -c 32 --mem=96G -t 4:00:00 \
#     logs/blocks_dive/eval_losspick.sh CFG TRAINLOG TAG [main.py flags]
set -u
cd /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp || exit 1
source /nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh && conda activate di_ltp_1
CFG=$1; LOG=$2; TAG=$3; shift 3
EP=$(python tools/select_checkpoint.py --config configs/$CFG.yaml --expid $CFG --rule loss --log $LOG --min-epochs 1 --print-epoch) || exit 1
echo "$CFG loss pick e$EP ($*) $(date)"
EXTRA_ARGS="$*" exec bash logs/blocks_dive/run_dump.sh $CFG $EP easy,medium,hard $TAG
