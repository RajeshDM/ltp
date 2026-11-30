#!/bin/bash
# Size the p3_loo_jcx_* jobs (C1): 10 epochs of the fold with the most training
# data (Gripper held out: 12 domains + ... = 13 training domains minus the
# smallest), --seed 999 so no checkpoint can be mistaken for the real run's.
# Writes peak host RSS, featurization time and seconds/epoch to
# campaign/reports/p3_smoke.txt. Needs the p3 collection done first.
cd /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp || exit 1
source /nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh && conda activate di_ltp_1
[ -s campaign/reports/p3_collect.txt ] || { echo "p3 collection not done"; exit 1; }
CFG=configs/p3_loo_jcx_no_gripper.yaml
# Training re-plans every problem the collection could not solve (failures
# are not cached), at 900 s each; the collection is complete, so fail fast.
export GABAR_PLAN_TIMEOUT=1
[ -f logs/protocol/p3_smoke.log ] && mv logs/protocol/p3_smoke.log logs/protocol/p3_smoke.$(date +%Y%m%d_%H%M%S).log
LOG=logs/protocol/p3_smoke.log
start=$(date +%s)
/usr/bin/time -v python main.py --config $CFG --mode train --device cuda:0 --seed 999 --epochs 10 > $LOG 2>&1
rc=$?
end=$(date +%s)
rss=$(grep "Maximum resident set size" $LOG | awk '{print $NF}')
{
  echo "p3 smoke, $(date +%F) ($(hostname -s), $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)): $CFG --seed 999 --epochs 10, rc=$rc"
  echo "peak RSS: $((rss / 1024 / 1024)) GB; wall: $(( (end - start) / 60 )) min"
  grep -a "time(" $LOG | tail -3
  grep -a "graphs\|Epoch 10/" $LOG | tail -6
} > campaign/reports/p3_smoke.txt.new
[ $rc -eq 0 ] && mv campaign/reports/p3_smoke.txt.new campaign/reports/p3_smoke.txt
cat campaign/reports/p3_smoke.txt* 
exit $rc
