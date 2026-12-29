#!/bin/bash
# rule_run.sh POLICY DOM [CAP]: non-learned baseline on the test bands; CAP != 500 tags the outputs _cap<CAP>
cd /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp
source /nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh && conda activate di_ltp_1
export PYTHONHASHSEED=0
POL=$1; DOM=$2; CAP=${3:-500}; T=""; [ "$CAP" != 500 ] && T="_cap$CAP"
python tools/random_policy_baseline.py --policy $POL --domains ${DOM}@easy:50,${DOM}@medium:50,${DOM}@hard:50 \
  --max-plan-length $CAP --rollouts 1 --output logs/blocks_dive/rule_${POL}_${DOM}${T}.json --summary logs/blocks_dive/rule_${POL}_${DOM}${T}.txt
