#!/bin/bash
# Re-test a p2 config's SELECTED epoch on the rebuilt single-robot Gripper bands
# (2026-12-09, user; tools/rebuild_gripper_bands.py) (C1). Writes a Gripper-only
# dump into cache/results/<expid>_final/; the table tools take each cell from
# the newest dump that has it, so every other domain's cell is untouched.
#   sbatch -p preempt --requeue -c 16 --mem=64G -t 8:00:00 campaign/jobs/regripper.sh p2_sd_jc_gripper
# Account 2: export CAMPAIGN_ENV CONDA_SH PYTHONPATH first (as for p4_peek.sh).
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}" || exit 1
CONDA_SH=${CONDA_SH:-/nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh}
source "$CONDA_SH" && conda activate "${CAMPAIGN_ENV:-di_ltp_1}"
BASE=${1:?usage: regripper.sh <p2 config name>}; CFG=configs/$BASE.yaml
RULE=$(awk 'NR==1{print $1}' campaign/SELECTION_RULE 2>/dev/null || echo loss)
EPOCH=${EPOCH:-$(python tools/select_checkpoint.py --config "$CFG" --expid "$BASE" --rule "$RULE" --print-epoch)} || exit 1
DOM=$(python - "$CFG" <<'PY'
import sys, yaml
def load(p):
    c = yaml.safe_load(open(p)) or {}; b = c.pop("base", None)
    if b:
        m = load("configs/" + (b if b.endswith(".yaml") else b + ".yaml")); m.update(c); return m
    return c
t = [d for d in str(load(sys.argv[1])["test_domains"]).split(",") if "gripper" in d.lower()]
print(t[0].split("@")[0])
PY
)
grep -qE "^relaxed_plan: *true" "$CFG" && export PYTHONHASHSEED=0
cores=$(python -c "import os;print(len(os.sched_getaffinity(0)))")
export GABAR_CONSTRAINED_DECODE=1 GABAR_BATCH_EVAL=1 GABAR_FEATURIZE_WORKERS=$(( cores > 16 ? 16 : cores - 1 ))
mkdir -p logs/regripper
LOG=logs/regripper/${BASE}_e${EPOCH}.log
echo "[$BASE] epoch $EPOCH on $DOM@easy,medium,hard (rule $RULE)"
python main.py --config "$CFG" --mode test --device cpu --test-model-metrics periodic \
    --test-epochs "$EPOCH" --num-models-to-test 1 \
    --test-domains "$DOM@easy,$DOM@medium,$DOM@hard" --expid "${BASE}_final" > "$LOG" 2>&1
rc=$?
grep -aq "No models found\|has no checkpoint" "$LOG" && { echo "NO MODELS for $BASE"; exit 3; }
[ $rc -eq 0 ] || { echo "FAIL rc=$rc"; tail -5 "$LOG"; exit $rc; }
grep -a "Results written to" "$LOG"
