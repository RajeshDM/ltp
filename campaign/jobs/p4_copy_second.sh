#!/bin/bash
# Bigger-data pilot (C1): copy the Blocks-held-out fold's training data (the
# seven OTHER _xl domains: graph sidecars, Val-ID/Val-OOD, plan caches) to the
# second account, whose user cannot read /nfs/hpc/share/mangannr (mode 700;
# the user chose copying over opening it, 2026-12-05). Then submit the fold
# there: one dgxh GPU for the 2-day limit + its afterany evaluation.
# Light (one tar stream): nohup it on the claude host, not the login node.
#   nohup campaign/jobs/p4_copy_second.sh > logs/p4_copy_second.log 2>&1 &
set -u
cd /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp || exit 1
H=dugarp@submit-a.hpc.engr.oregonstate.edu
R2=/nfs/hpc/share/dugarp/rajesh/gadar/2_full_repo/ltp
CFG=p4_loo_jcbig_no_manyblocks
files=$(ls cache/results/{Gripper,Miconic,Visitall,Grid,Logistics,Spanner,Rovers}_xl*.pkl | grep -v '\.tmp\.')
echo "$(date) copying $(echo "$files" | wc -l) files, $(du -cb $files | tail -1 | awk '{printf "%.1f GB", $1/1e9}')"
tar -cf - $files | ssh -o BatchMode=yes -o ConnectTimeout=20 "$H" "cd $R2 && tar -xf -" || { echo "COPY FAILED rc=$?"; exit 1; }
echo "$(date) copied; verifying sizes"
want=$(du -cb $files | tail -1 | awk '{print $1}')
have=$(ssh -o BatchMode=yes "$H" "cd $R2 && du -cb $(echo $files) | tail -1 | awk '{print \$1}'")
[ "$want" = "$have" ] || { echo "SIZE MISMATCH: $want here vs $have there"; exit 1; }
echo "$(date) sizes match ($want bytes); submitting $CFG on account 2"
ssh -o BatchMode=yes "$H" "cd $R2 && git pull -q --ff-only && export CAMPAIGN_ENV=ltp_3 CONDA_SH=/nfs/hpc/share/dugarp/miniconda3/etc/profile.d/conda.sh PYTHONPATH=/nfs/hpc/share/dugarp/rajesh/gadar/p2/pddlgym && \
  T=\$(/apps/slurm/25.11/bin/sbatch --parsable -J gadar-p4train-manyblocks -p dgxh --gres=gpu:1 -c 8 --mem=250G -t 2-00:00:00 -o logs/p4train_manyblocks_%j.out campaign/jobs/p4_train.sh $CFG) && echo train=\$T && \
  /apps/slurm/25.11/bin/sbatch --parsable -J gadar-p4eval-manyblocks -p dgx2 -c 8 --mem=96G -t 18:00:00 --constraint=el9 --dependency=afterany:\$T -o logs/p4eval_manyblocks_%j.out campaign/jobs/p4_eval.sh $CFG | sed 's/^/eval=/'"
