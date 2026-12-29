#!/bin/bash
# Random baseline on the rebuilt (single-robot, 2026-12-09) Gripper bands, 3 rollouts as in the paper.
cd /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp
source /nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh && conda activate di_ltp_1
export PYTHONHASHSEED=0
python tools/random_policy_baseline.py --policy random --domains gripper_ipcc@easy:50,gripper_ipcc@medium:50,gripper_ipcc@hard:50 \
  --max-plan-length 500 --rollouts 3 --output logs/blocks_dive/rule_random_gripper_ipcc.json --summary logs/blocks_dive/rule_random_gripper_ipcc.txt
