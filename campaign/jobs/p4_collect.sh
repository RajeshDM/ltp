#!/bin/bash
# Fill the plan + joint_chain graph caches of one _xl env (bigger-data pilot,
# C1; tools/install_big_domains.py): training problems + test bands + Val-ID +
# Val-OOD, LAMA plans (120 s budget; unsolved are skipped), featurized at the
# folds' canonical arities (kp3, ka6) so both p4 folds read the same sidecars.
#   sbatch -p dgx2 -c 2 --mem=96G -t 12:00:00 campaign/jobs/p4_collect.sh gripper
# Appends its [collect] line to campaign/reports/p4_collect/<x>.txt.
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}" || exit 1
# conda as in p4_train.sh (account 2: CAMPAIGN_ENV, CONDA_SH, PYTHONPATH from the submitter)
source "${CONDA_SH:-/nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh}" && conda activate "${CAMPAIGN_ENV:-di_ltp_1}"
[ -n "${SLURM_JOB_ID:-}" ] || { echo "refusing outside SLURM"; exit 1; }
grep -q "release 9" /etc/redhat-release || { echo "refusing on $(hostname): not el9 (FD does not run)"; exit 1; }
X=${1:?short domain name, e.g. gripper}
export GABAR_PLAN_TIMEOUT=${GABAR_PLAN_TIMEOUT:-120}
mkdir -p logs/protocol campaign/reports/p4_collect
LOG=logs/protocol/collect_p4_$X.log
[ -f "$LOG" ] && mv "$LOG" "${LOG%.log}.$(date +%Y%m%d_%H%M%S).log"
start=$(date +%s)
/usr/bin/time -v python main.py --config configs/p4_collect_$X.yaml --mode collect --device cpu > "$LOG" 2>&1
rc=$?
{
  echo "p4 collect $X, $(date +%F) ($(hostname -s)), rc=$rc, wall $(( ($(date +%s) - start) / 60 )) min, peak RSS $(( $(grep 'Maximum resident' "$LOG" | awk '{print $NF}') / 1024 / 1024 )) GB"
  grep -a "\[collect\]\|Planning failed" "$LOG" | sort | uniq -c | sort -rn | head -5
} > campaign/reports/p4_collect/$X.txt
grep -q Traceback "$LOG" && rc=1
cat campaign/reports/p4_collect/$X.txt
exit $rc
