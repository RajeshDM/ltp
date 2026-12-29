#!/bin/bash
# Bigger-data pilot (C1): evaluate one p4 fold after its training job ended,
# however it ended (queued afterany on the training job; CPU only). Records
# where training stopped (campaign/reports/p4_trained/<cfg>.txt: the training
# done-check), then (2026-12-06, user: the old Val-OOD sits inside the xl
# training range, and the selection metric is undecided):
#   1. campaign/jobs/p4_valsel.sh - BOTH selection signals on the training
#      domains' val_band (loss/accuracy of every snapshot; coverage of the
#      snapshots not yet covered)
#   2. the held-out domain on Val-ID, Val-OOD and the 3 bands for every
#      snapshot not yet tested (campaign/jobs/p4_peek.sh), to judge the rules
#   3. tools/valsel_compare.py -> campaign/reports/p4_valsel/<cfg>.txt
# Nothing is SELECTED here: which rule is reported is the user's decision.
# SYNC_FROM=<user@host:repo> first pulls the fold's model dir and training log
# (SYNC_MODEL_DIR) from another account (the Blocks fold trains on account 2).
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}" || exit 1
CFG=${1:?config name}
# conda as in campaign/worker_entry.sh (account 2: CAMPAIGN_ENV=ltp_3, CONDA_SH,
# PYTHONPATH=<its pddlgym> exported by the submitter)
CONDA_SH=${CONDA_SH:-/nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh}
[ -f "$CONDA_SH" ] && source "$CONDA_SH" && conda activate "${CAMPAIGN_ENV:-di_ltp_1}"
python -c "import torch, pddlgym" || { echo "REFUSING: env ${CAMPAIGN_ENV:-di_ltp_1} lacks torch/pddlgym"; exit 1; }
if [ -n "${SYNC_FROM:-}" ]; then
  MD=models/${SYNC_MODEL_DIR:?set SYNC_MODEL_DIR}
  rsync -a -e "ssh -o BatchMode=yes" "$SYNC_FROM/$MD/" "$MD/" && \
  rsync -a -e "ssh -o BatchMode=yes" "$SYNC_FROM/logs/${CFG}_mode_train.log" logs/ || { echo "SYNC FAILED"; exit 1; }
fi
LOG=$(ls -t logs/${CFG}_mode_train*.log 2>/dev/null | head -1)
[ -n "$LOG" ] || { echo "no training log for $CFG"; exit 1; }
mkdir -p campaign/reports/p4_trained
last=$(grep -ao "Epoch [0-9]*/[0-9]*" "$LOG" | tail -1)
{ echo "$CFG training ended $(date +%F' '%T): last '$last' ($LOG)"; } > campaign/reports/p4_trained/$CFG.txt
cat campaign/reports/p4_trained/$CFG.txt
cores=$(python3 -c "import os;print(len(os.sched_getaffinity(0)))")
EPOCHS=$(python tools/p4_missing_epochs.py $CFG valband)
if [ -n "$EPOCHS" ]; then EPOCHS=$EPOCHS bash campaign/jobs/p4_valsel.sh $CFG
else SKIP_COVERAGE=1 bash campaign/jobs/p4_valsel.sh $CFG; fi
E=$(python tools/p4_missing_epochs.py $CFG heldout)
[ -n "$E" ] && SPLITS=val_id,val_ood,easy,medium,hard bash campaign/jobs/p4_peek.sh $CFG $E
mkdir -p campaign/reports/p4_valsel
python tools/valsel_compare.py $CFG | tee campaign/reports/p4_valsel/$CFG.txt
