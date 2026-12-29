#!/bin/bash
#SBATCH -J p2_e0_baselines
#SBATCH -A eecs -p share -c 16 --mem=64G -t 0-12:00:00 --constraint=el9 --exclude=cn-e41
#SBATCH -o /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp/logs/protocol/e0_p2_%j.out
# Non-learned baselines on the 2026-11 test bands (Table 1's Random and Rule
# columns): random choice among applicable actions, and the goal-feature rule,
# under the learned policy's executor (500 steps, revisit monitor), 3 rollouts
# for random, 1 for the deterministic rule. One process per (policy, domain).
# Output: cache/results/e0_p2/<policy>_<domain>.json, keyed by domain@band.
cd /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp || exit 1
source /nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh && conda activate di_ltp_1
mkdir -p cache/results/e0_p2
for pol in random features; do
  for d in manyblocks_ipcc_big gripper_ipcc miconic_ipcc visitall_ipcc grid_ipcc logistics_ipcc spanner_ipcc rovers_ipcc; do
    n=${d%%_ipcc*}; r=$([ $pol = random ] && echo 3 || echo 1)
    python tools/random_policy_baseline.py --policy $pol --rollouts $r \
        --domains "$d@easy,$d@medium,$d@hard" \
        --output cache/results/e0_p2/${pol}_${n}.json --summary cache/results/e0_p2/${pol}_${n}.txt \
        > logs/protocol/e0_p2_${pol}_${n}.log 2>&1 &
  done
done
wait; echo "e0_p2 done $(date)"; ls cache/results/e0_p2/*.json | wc -l
