#!/bin/bash
# Bigger-data pilot (C1): evaluate one p4 fold after its training job ended,
# however it ended (queued afterany on the training job; CPU only). Records
# where training stopped (campaign/reports/p4_trained/<cfg>.txt: the training
# done-check), then the p2 protocol on the snapshots that exist - select by the
# loss rule, test that epoch on the held-out domain's bands - and the zero-shot
# failure analysis (Val-ID/Val-OOD of the held-out domain, goal progress).
# A run stopped by the time limit has fewer than 10 snapshots: MIN_SNAPSHOTS=3.
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}" || exit 1
CFG=${1:?config name}
# conda as in campaign/worker_entry.sh (account 2: CAMPAIGN_ENV=ltp_3, CONDA_SH,
# PYTHONPATH=<its pddlgym> exported by the submitter)
CONDA_SH=${CONDA_SH:-/nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh}
[ -f "$CONDA_SH" ] && source "$CONDA_SH" && conda activate "${CAMPAIGN_ENV:-di_ltp_1}"
python -c "import torch, pddlgym" || { echo "REFUSING: env ${CAMPAIGN_ENV:-di_ltp_1} lacks torch/pddlgym"; exit 1; }
LOG=$(ls -t logs/${CFG}_mode_train*.log 2>/dev/null | head -1)
[ -n "$LOG" ] || { echo "no training log for $CFG"; exit 1; }
mkdir -p campaign/reports/p4_trained
last=$(grep -ao "Epoch [0-9]*/[0-9]*" "$LOG" | tail -1)
{ echo "$CFG training ended $(date +%F' '%T): last '$last' ($LOG)"; } > campaign/reports/p4_trained/$CFG.txt
cat campaign/reports/p4_trained/$CFG.txt
export MIN_SNAPSHOTS=3 CAMPAIGN_DEV=cpu
export CAMPAIGN_WORKERS=$(( $(python3 -c "import os;print(len(os.sched_getaffinity(0)))") - 1 ))
campaign/jobs/protocol_eval.sh configs/$CFG.yaml || exit 1
campaign/jobs/zs_progress.sh $CFG
