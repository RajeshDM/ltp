#!/bin/bash
# Once campaign/jobs/p3_collect.sh has written campaign/reports/p3_collect.txt,
# copy the six IPC-2023 domains' plan caches (training, Val-ID, Val-OOD) and the
# report to the second account, so its p3_loo_jcx_* jobs neither re-plan nor
# wait on a gate that cannot release there (C1). The pddlgym files themselves
# were copied by hand on 2026-11-29 (campaign/pddl_checksums.sh agrees).
# Light (a sleep loop + one tar): run with nohup on the claude host.
cd /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp || exit 1
H=dugarp@submit-a.hpc.engr.oregonstate.edu
R2=/nfs/hpc/share/dugarp/rajesh/gadar/2_full_repo/ltp
until [ -s campaign/reports/p3_collect.txt ]; do sleep 300; done
echo "$(date) p3 collection done; copying caches"
tar -cf - cache/results/*_ipc23*_unified_cache_*.pkl cache/results/planner_data/*ipc23* campaign/reports/p3_collect.txt \
  | ssh -o BatchMode=yes -o ConnectTimeout=20 "$H" "cd $R2 && tar -xf - && ls cache/results/*_ipc23*_unified_cache_*.pkl" || exit 1
echo "$(date) copied"
