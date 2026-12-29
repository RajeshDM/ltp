#!/bin/bash
# Pull the second account's share of the protocol campaign into this repo, so
# the dashboard and the done-checks see it: its job status (JSON), the ladder
# runs' training logs, and their result dumps (text only - no models, no
# caches). Read-only on the other side. Run before tools/campaign_dashboard.py.
#   SECOND_HOST=dugarp@submit-a.hpc.engr.oregonstate.edu
#   SECOND_REPO=/nfs/hpc/share/dugarp/rajesh/gadar/2_full_repo/ltp
cd "$(dirname "$0")/.." || exit 1
H=${SECOND_HOST:-dugarp@submit-a.hpc.engr.oregonstate.edu}
R=${SECOND_REPO:-/nfs/hpc/share/dugarp/rajesh/gadar/2_full_repo/ltp}
PY=${SECOND_PY:-/nfs/hpc/share/dugarp/miniconda3/envs/ltp_3/bin/python}
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 "$H")
clean() { grep -v -E 'Oregon State|Unauthorized|Consent to|Expectation of|^=+$|bind: warning|^$'; }
# Same code on both accounts, always: fast-forward the second clone to our
# branch head (git replaces files by new inode, so a job reading a script
# mid-run keeps the old one), then record both heads for the dashboard.
MINE=$(git rev-parse --short HEAD)
THEIRS=$("${SSH[@]}" "cd $R && git pull -q --ff-only origin auto/campaign >/dev/null 2>&1; git rev-parse --short HEAD" 2>/dev/null | clean | tail -1)
echo "{\"mine\": \"$MINE\", \"second\": \"$THEIRS\", \"checked\": \"$(date '+%F %T')\"}" > campaign/reports/code_sync.json
# The problem data lives in each account's pddlgym copy, outside git.
D1=$(bash campaign/pddl_checksums.sh /nfs/hpc/share/mangannr/PLOI_full_repos/pddlgym | md5sum | cut -c1-12)
D2=$("${SSH[@]}" "bash -s ${SECOND_PDDLGYM:-/nfs/hpc/share/dugarp/rajesh/gadar/p2/pddlgym}" \
      < campaign/pddl_checksums.sh 2>/dev/null | clean | md5sum | cut -c1-12)
python - "$D1" "$D2" <<'PY'
import json, sys
p = "campaign/reports/code_sync.json"; d = json.load(open(p))
d.update(data_mine=sys.argv[1], data_second=sys.argv[2]); json.dump(d, open(p, "w"))
PY
[ "$D1" = "$D2" ] || echo "sync_second: DATA MISMATCH - problem folders differ between accounts"
[ "$MINE" = "$THEIRS" ] || echo "sync_second: CODE MISMATCH - this account $MINE, second account ${THEIRS:-unreachable} (push first?)"
"${SSH[@]}" "cd $R && CAMPAIGN_MANIFEST=campaign/manifest_second.yaml $PY campaign/worker.py status --all --json" \
    2>/dev/null > campaign/reports/second_status.json.tmp \
  && python -c "import json; json.load(open('campaign/reports/second_status.json.tmp'))" 2>/dev/null \
  && mv campaign/reports/second_status.json.tmp campaign/reports/second_status.json \
  || { echo "sync_second: status unavailable"; rm -f campaign/reports/second_status.json.tmp; }
# and the p3 folds manifest_second.yaml holds (13 training domains, C1)
P3=$(python -c "import yaml; print(' '.join(f'logs/{c}_* logs/protocol/{c}_* cache/results/{c}*' for c in sorted({j['id'].split('_', 1)[1] for j in yaml.safe_load(open('campaign/manifest_second.yaml'))['jobs'] if j['id'].startswith(('p2train_p3_', 'p2train_p4_'))})))")
"${SSH[@]}" "cd $R && tar -cf - --ignore-failed-read \$(ls -d logs/p2_lad_* logs/protocol/p2_lad_* cache/results/p2_lad_* $P3 campaign/reports/p4_trained campaign/reports/p4_collect 2>/dev/null) 2>/dev/null" \
    2> >(clean >&2) | tar -xf - 2>/dev/null
echo "sync_second: $(ls -d cache/results/p2_lad_*_final 2>/dev/null | wc -l) final dumps, $(ls logs/p2_lad_*_mode_train*.log 2>/dev/null | wc -l) train logs"
