#!/bin/bash
# Copy account 2's full-representation-study files into logs/blocks_dive/acct2/
# (training logs; result jsonl with the per-step traces stripped) so
# tools/all3_status.py and the dashboard see both accounts. Run on a compute
# node (cn-e03), never the login node.
cd "$(dirname "$0")/.." || exit 1
H=${SECOND_HOST:-dugarp@submit-b.hpc.engr.oregonstate.edu}
R=${SECOND_REPO:-/nfs/hpc/share/dugarp/rajesh/gadar/2_full_repo/ltp}
mkdir -p logs/blocks_dive/acct2
ssh -o BatchMode=yes -o ConnectTimeout=20 "$H" "cd $R && python3 - <<'PY'
import glob, json, os, tarfile, io, sys
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode='w') as t:
    for p in glob.glob('logs/blocks_dive/train_*all3*.log'):
        t.add(p, arcname=os.path.basename(p))
    pats = ['logs/blocks_dive/zs_*all3*.jsonl', 'logs/blocks_dive/eval_*all3*.jsonl',
            'logs/zs_progress/dive_loo_all3*_no_*_peek.jsonl',
            'logs/zs_progress/dive_loo_all3*_no_*_final.jsonl']
    for p in [q for pat in pats for q in glob.glob(pat)]:
        out = []
        for line in open(p, errors='replace'):
            try:
                r = json.loads(line); r.pop('trace', None); out.append(json.dumps(r))
            except ValueError:
                pass
        data = ('\n'.join(out) + '\n').encode()
        ti = tarfile.TarInfo(os.path.basename(p)); ti.size = len(data)
        t.addfile(ti, io.BytesIO(data))
sys.stdout.buffer.write(buf.getvalue())
PY" 2>/dev/null | tar -xf - -C logs/blocks_dive/acct2 2>/dev/null
echo "all3_sync: $(ls logs/blocks_dive/acct2 | wc -l) files from account 2"
