#!/bin/bash
cd /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp
source /nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh && conda activate di_ltp_1
export CAMPAIGN_DEV=cpu CAMPAIGN_WORKERS=16
bash campaign/jobs/protocol_eval.sh configs/${1:-dive_sd_jcs_manyblocks}.yaml
