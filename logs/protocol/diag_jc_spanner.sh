#!/bin/bash
#SBATCH -J p2_diag_jc_spanner
#SBATCH -A eecs -p dgx2 --gres=gpu:1 -c 4 --mem=32G -t 0-03:00:00 --constraint=el9
#SBATCH -o /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp/logs/protocol/diag_jc_spanner_%j.out
# Diagnostic (not a reported number): does any snapshot of p2_sd_jc_spanner solve
# Spanner? Coverage sweep of all 10 snapshots on Val-OOD, then the best one on
# the test bands - into cache/results/p2_diag_jc_spanner*, never the real dirs.
cd /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp
source /nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh && conda activate di_ltp_1
SELECT_RULE=coverage EXPID=p2_diag_jc_spanner CAMPAIGN_WORKERS=3 campaign/jobs/protocol_eval.sh configs/p2_sd_jc_spanner.yaml
python tools/select_checkpoint.py --config configs/p2_sd_jc_spanner.yaml --expid p2_diag_jc_spanner --rule coverage
