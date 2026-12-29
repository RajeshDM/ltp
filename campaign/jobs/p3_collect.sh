#!/bin/bash
# Fill the plan/graph caches of the six IPC-2023 extra training domains (C1):
# training set + Val-ID + Val-OOD, LAMA plans, once, before the p3_loo_jcx_*
# training jobs (which would otherwise each re-plan them). el9 only (FD).
cd /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp || exit 1
source /nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh && conda activate di_ltp_1
[ -n "${SLURM_JOB_ID:-}" ] || { echo "refusing outside SLURM"; exit 1; }
grep -q "release 9" /etc/redhat-release || { echo "refusing on $(hostname): not el9 (FD does not run)"; exit 1; }
mkdir -p logs/protocol
# LAMA fails SLOWLY on the hard childsnack/floortile instances (each burns the
# whole budget), so the extra domains get 120 s; unsolved problems are skipped.
export GABAR_PLAN_TIMEOUT=${GABAR_PLAN_TIMEOUT:-120}
for f in logs/protocol/collect_p3_*.log; do [ -f "$f" ] && mv "$f" "${f%.log}.$(date +%Y%m%d_%H%M%S).log"; done
pids=()
for e in childsnack ferry floortile satellite sokoban transport; do
    python main.py --config configs/p3_collect_$e.yaml --mode collect --device cpu > logs/protocol/collect_p3_$e.log 2>&1 &
    pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
grep -h "\[collect\]" logs/protocol/collect_p3_*.log
grep -l "Traceback" logs/protocol/collect_p3_*.log && rc=1
[ $rc -eq 0 ] && grep -h "\[collect\]" logs/protocol/collect_p3_*.log > campaign/reports/p3_collect.txt
exit $rc
