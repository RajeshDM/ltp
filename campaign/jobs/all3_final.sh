#!/bin/bash
# After a full-representation held-out fold finishes training (C1): queue the
# held-out evaluation of its CANDIDATE checkpoints only - the final periodic
# snapshot and the loss rule's pick (tools/select_checkpoint.py, test-blind:
# training domains' Val-OOD loss from the training log) - on Val-ID/Val-OOD and
# the test bands, via p4_peek.sh (PEEK_TAG=final) on preempt. Replaces the
# 10-snapshot sweeps, which at the 1000-step cap would exceed their 12 h limit.
# Writes logs/zs_progress/<cfg>[_s<seed>]_final_epochs.txt (which epoch is which).
#   sbatch -p share -c 1 --mem=2G -t 0:15:00 --dependency=afterany:<train job> \
#     campaign/jobs/all3_final.sh dive_loo_all3_no_grid 11 logs/blocks_dive/train_all3_grid_s11.log
# Account 2: export CAMPAIGN_ENV CONDA_SH PYTHONPATH first (as for p4_peek.sh).
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}" || exit 1
[ -f /etc/profile.d/z99_slurm.sh ] && source /etc/profile.d/z99_slurm.sh
CONDA_SH=${CONDA_SH:-/nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh}
source "$CONDA_SH" && conda activate "${CAMPAIGN_ENV:-di_ltp_1}"
CFG=${1:?config}; SEED=${2:?seed}; LOG=${3:?training log}
final=$(python - "$CFG" "$SEED" <<'PY'
import sys, os, re, glob, yaml, hashlib
def load(name):
    c = yaml.safe_load(open(f"configs/{name}.yaml")) or {}
    b = c.pop("base", None)
    if b:
        m = load(b[:-5] if b.endswith(".yaml") else b); m.update(c); return m
    return c
REQ = tuple(x for x in os.environ.get("MODEL_REQUIRE", "").split(",") if x)
cfg = load(sys.argv[1]); tag = f"_seed{sys.argv[2]}_"; every = int(cfg.get("checkpoint_every", 10))
doms = {d.split(":")[0].lower() for d in (cfg["domains"] if isinstance(cfg["domains"], list) else cfg["domains"].split(","))}
dl = [d.split(":")[0] for d in (cfg["domains"] if isinstance(cfg["domains"], list) else cfg["domains"].split(","))]
env = "MULTI-" + "-".join(x[0].upper() + x[1:] for x in dl)   # ModelManager hashes names past 255 bytes
hashed = f"MULTI{env.count('-')}-" + hashlib.sha1(env.encode()).hexdigest()[:12] + "_seed"
best = None
for d in glob.glob("models/MULTI*"):
    b = os.path.basename(d)
    if not b.startswith(hashed) and {n.lower() for n in b[6:].split("_seed")[0].split("-")} != doms or tag not in b \
            or not all(k in b for k in ("featjoint_chain_settle", "_gr1_", "_rp1_") + REQ) \
            or ("_rpe1_" in b and "_rpe1_" not in REQ):   # edges-only runs only when asked (MODEL_REQUIRE)
        continue
    eps = [int(m.group(1)) for f in os.listdir(d) for m in [re.match(r"model_e(\d+)", f)] if m]
    eps = [e for e in eps if e > 0 and e % every == 0]
    if eps and (best is None or os.path.getmtime(d) > best[0]):
        best = (os.path.getmtime(d), max(eps))
print(best[1] if best else "")
PY
)
pick=$(python tools/select_checkpoint.py --config configs/$CFG.yaml --expid $CFG --rule loss --log "$LOG" --min-epochs 1 --print-epoch 2>/dev/null | tail -1)
[ -n "$final" ] || { echo "$CFG seed $SEED: no model directory"; exit 1; }
EPOCHS=$(printf "%s\n%s\n" "$final" "$pick" | grep -E '^[0-9]+$' | sort -nu | paste -sd,)
SFX=""; [ "$SEED" != 10 ] && SFX="_s$SEED"
[ -n "${DRY:-}" ] || echo "final=$final loss_rule=$pick ($(date '+%F %H:%M'))" > logs/zs_progress/${CFG}${SFX}_final_epochs.txt
PS=""; [ "$SEED" != 10 ] && PS=$SEED
export PEEK_TAG=final PEEK_SEED=$PS
[ -n "${DRY:-}" ] && { echo "DRY $CFG seed $SEED: epochs $EPOCHS (final=$final loss_rule=$pick)"; exit 0; }
sbatch --requeue -p preempt -c 32 --mem=96G -t 8:00:00 -J gadar-all3-final -o logs/zs_progress/${CFG}${SFX}_final_%j.out \
  campaign/jobs/p4_peek.sh "$CFG" "$EPOCHS"
SPLITS=easy,medium,hard sbatch --requeue -p preempt -c 32 --mem=96G -t 12:00:00 -J gadar-all3-final \
  -o logs/zs_progress/${CFG}${SFX}_final_%j.out campaign/jobs/p4_peek.sh "$CFG" "$EPOCHS"
echo "$CFG seed $SEED: queued epochs $EPOCHS (final=$final loss_rule=$pick)"
