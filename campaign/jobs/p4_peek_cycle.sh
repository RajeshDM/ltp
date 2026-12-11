#!/bin/bash
# Every INTERVAL (default 2 h, user 2026-12-07): for each given p4 fold, test
# its NEWEST snapshot on the held-out domain (Val-ID/Val-OOD and the test
# bands, via p4_peek.sh) unless that epoch was already queued; then queue
# itself again. Interim numbers only - no selection (C1).
# Stops at UNTIL (default 2026-12-14T00:00) or when campaign/STOP_PEEK exists.
# Per account, for the folds whose models live there:
#   sbatch -p share -c 1 --mem=2G -t 0:10:00 -J gadar-p4peekcycle -o logs/p4peekcycle_%j.out \
#     campaign/jobs/p4_peek_cycle.sh p4_loo_jcbig_no_grid p4_loo_jcbig_no_logistics
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}" || exit 1
[ -f /etc/profile.d/z99_slurm.sh ] && source /etc/profile.d/z99_slurm.sh
CONDA_SH=${CONDA_SH:-/nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh}
source "$CONDA_SH" && conda activate "${CAMPAIGN_ENV:-di_ltp_1}"
# PART: share's partition-wide CPU cap (1350, all users) left peeks pending
# 30+ min on 2026-12-07; dgx2 started them at once (per-user cap 100 CPUs).
PART=${PART:-dgx2}
RQ=""; [ "$PART" = preempt ] && RQ="--requeue"   # preempted peeks rerun
INTERVAL=${INTERVAL:-2hours}; UNTIL=${UNTIL:-2026-12-14T00:00}
[ -e campaign/STOP_PEEK ] && { echo "STOP_PEEK present, not continuing"; exit 0; }
[ "$(date +%Y-%m-%dT%H:%M)" \> "$UNTIL" ] && { echo "past $UNTIL, not continuing"; exit 0; }
mkdir -p logs/zs_progress
for CFG in "$@"; do
  # newest snapshot of this config's model directory (training domain set = dir name)
  ep=$(python - "$CFG" <<'PY'
import sys, os, re, glob, yaml
def load(name):   # follow the config's base: chain (e.g. _protocol -> _common)
    c = yaml.safe_load(open(f"configs/{name}.yaml")) or {}
    b = c.pop("base", None)
    if b:
        merged = load(b[:-5] if b.endswith(".yaml") else b); merged.update(c); return merged
    return c
cfg = load(sys.argv[1])
seed_tag = f"_seed{cfg.get('seed', 10)}_"
doms = {d.split(":")[0].lower() for d in (cfg["domains"] if isinstance(cfg["domains"], list) else cfg["domains"].split(","))}
best = None
for d in glob.glob("models/MULTI-*"):
    names = {n.lower() for n in os.path.basename(d)[6:].split("_seed")[0].split("-")}
    if names != doms or seed_tag not in os.path.basename(d): continue
    # MODEL_REQUIRE=a,b: only model directories whose names contain these (a
    # variant sharing the domain set and seed, e.g. _rpe1_); without it, skip them
    req = [x for x in os.environ.get("MODEL_REQUIRE", "").split(",") if x]
    if not all(x in os.path.basename(d) for x in req) or ("_rpe1_" in d and "_rpe1_" not in req): continue
    # only the 'periodic' snapshots (every checkpoint_every epochs) are testable
    eps = [e for f in os.listdir(d) for m in [re.match(r"model_e(\d+)", f)] if m
           for e in [int(m.group(1))] if e > 0 and e % int(cfg.get("checkpoint_every", 10)) == 0]
    if eps and (best is None or os.path.getmtime(d) > best[0]): best = (os.path.getmtime(d), max(eps))
print(best[1] if best else "")
PY
)
  [ -n "$ep" ] || { echo "$CFG: no model directory"; continue; }
  done_f=logs/zs_progress/${CFG}_peek_queued.txt
  if grep -qx "$ep" "$done_f" 2>/dev/null; then echo "$CFG: e$ep already queued"; continue; fi
  sbatch $RQ -p $PART -c ${PEEK_CPUS:-24} --mem=${PEEK_MEM:-96G} -t 2:00:00 -J gadar-p4peek -o logs/p4peek_%j.out \
    campaign/jobs/p4_peek.sh "$CFG" "$ep" \
  && SPLITS=easy,medium,hard sbatch $RQ -p $PART -c ${PEEK_CPUS:-24} --mem=${PEEK_MEM:-96G} -t 3:00:00 -J gadar-p4peek -o logs/p4peek_%j.out \
    campaign/jobs/p4_peek.sh "$CFG" "$ep" \
  && echo "$ep" >> "$done_f" && echo "$CFG: queued e$ep"
done
sbatch -p $PART -c 1 --mem=2G -t 0:10:00 --begin=now+$INTERVAL -J gadar-p4peekcycle \
  -o logs/p4peekcycle_%j.out campaign/jobs/p4_peek_cycle.sh "$@"
