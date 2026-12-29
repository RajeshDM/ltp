#!/bin/bash
# Blocks deep dive: retrain a single-domain config with extra flags.
#   sbatch -p gpu --gres=gpu:1 -c 4 --mem=48G -t 8:00:00 logs/blocks_dive/train_sd.sh CFG TAG <extra main.py flags>
set -u
export PYTHONHASHSEED=0   # --relaxed-plan: deterministic relaxed plans
cd /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp || exit 1
source /nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh && conda activate di_ltp_1
CFG=$1; TAG=$2; shift 2
echo "train $CFG $* on $(hostname -s) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) $(date)"
python main.py --config configs/$CFG.yaml --mode train "$@" >> logs/blocks_dive/train_${TAG}.log 2>&1   # append: a requeued (resumed) run keeps the earlier epochs for the loss rule
rc=$?; echo "rc=$rc $(date)"; exit $rc
