#!/bin/bash
# rule_shard.sh POLICY DOM SPLIT CAP K/N: one shard of a non-learned baseline band
cd /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp
source /nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh && conda activate di_ltp_1
export PYTHONHASHSEED=0 GABAR_RULE_SHARD=$5
T=$(echo $5 | tr / of)
python tools/random_policy_baseline.py --policy $1 --domains $2@$3:50 --max-plan-length $4 --rollouts 1 \
  --output logs/blocks_dive/shards/rule_$1_$2_$3_cap$4_$T.json --summary logs/blocks_dive/shards/rule_$1_$2_$3_cap$4_$T.txt
