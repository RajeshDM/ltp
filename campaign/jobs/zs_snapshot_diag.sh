#!/bin/bash
# Zero-shot snapshot diagnostic (C1, analysis only - feeds no table cell).
# Rolls out EVERY periodic snapshot of a leave-one-out GADAR model on the
# HELD-OUT domain's Val-OOD split (never used for selection or testing), to
# tell "the selected checkpoint does not transfer" from "no checkpoint
# transfers". Test bands are not touched, so nothing here can leak into a
# reported number.
#   sbatch ... campaign/jobs/zs_snapshot_diag.sh spanner miconic rovers
#   -> cache/results/p2_loo_jc_no_<d>_zsdiag/
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}" || exit 1
source /nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh && conda activate di_ltp_1
export GABAR_CONSTRAINED_DECODE=1 GABAR_BATCH_EVAL=1
export GABAR_FEATURIZE_WORKERS=$(( $(python -c "import os;print(len(os.sched_getaffinity(0)))") - 1 ))
mkdir -p logs/protocol
for d in "$@"; do
    cfg=configs/p2_loo_jc_no_${d}.yaml
    env=$(awk '/^test_domains:/{split($2,a,"@"); print a[1]}' "$cfg")
    [ -n "$env" ] || { echo "no test_domains in $cfg"; exit 1; }
    log=logs/protocol/p2_loo_jc_no_${d}_zsdiag.log
    [ -f "$log" ] && mv "$log" "${log%.log}.$(date +%Y%m%d_%H%M%S).log"
    echo "[$d] all snapshots on ${env}@val_ood"
    python main.py --config "$cfg" --mode test --device cpu \
        --test-model-metrics periodic --num-models-to-test 10 \
        --test-domains "${env}@val_ood" --expid "p2_loo_jc_no_${d}_zsdiag" > "$log" 2>&1
    rc=$?
    grep -aq "No models found" "$log" && echo "NO MODELS for $d"
    [ $rc -eq 0 ] || { echo "FAIL rc=$rc $d"; tail -5 "$log"; }
done
