#!/usr/bin/env python3
"""Snapshot epochs of a p4 fold that still lack a complete result (C1).

    python tools/p4_missing_epochs.py <cfg> valband   # training domains' val_band coverage
    python tools/p4_missing_epochs.py <cfg> heldout   # held-out val_id,val_ood + 3 bands

Snapshots = multiples of the config's checkpoint_every up to the last
`Epoch N/` line of its newest training log (logs/<cfg>_mode_train*.log, or
TRAIN_LOG=path). An epoch is complete when the goal-progress jsonl
(logs/valsel/<cfg>_valband.jsonl | logs/zs_progress/<cfg>_peek.jsonl) has a
row for every problem of every split it covers. Prints a comma list (empty if
nothing is missing), for campaign/jobs/p4_eval.sh.
"""
import glob
import json
import os
import re
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pddl_dir():
    import pddlgym
    return os.path.join(os.path.dirname(pddlgym.__file__), "pddl")


def main():
    cfg, what = sys.argv[1], sys.argv[2]
    c = yaml.safe_load(open(os.path.join(ROOT, "configs", f"{cfg}.yaml")))
    every = int(c.get("checkpoint_every", 50))
    log = os.environ.get("TRAIN_LOG") or max(
        glob.glob(os.path.join(ROOT, "logs", f"{cfg}_mode_train*.log")), key=os.path.getmtime)
    last = max(int(m) for m in re.findall(r"Epoch (\d+)/\d+", open(log, errors="replace").read()))
    snaps = [e for e in range(every, last + 1, every)]
    P = pddl_dir()
    if what == "valband":
        doms = [d.strip() for d in c["domains"].split(",")]
        need = sum(len(glob.glob(os.path.join(P, f"{d}_val_band", "*.pddl"))) for d in doms)
        path = os.path.join(ROOT, "logs", "valsel", f"{cfg}_valband.jsonl")
    else:
        env = [t for t in c["test_domains"].split(",")][0].split("@")[0]
        need = sum(min(50, len(glob.glob(os.path.join(P, f"{env}_{s}", "*.pddl"))))
                   for s in ("val_id", "val_ood", "test_easy", "test_medium", "test_hard"))
        path = os.path.join(ROOT, "logs", "zs_progress", f"{cfg}_peek.jsonl")
    seen = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if what == "heldout" and not any(s in (r.get("fname") or "") for s in
                                             ("_val_id/", "_val_ood/", "_test_easy/", "_test_medium/", "_test_hard/")):
                continue
            seen.setdefault(r["epoch"], set()).add(re.sub(r"\.pddl_\d+$", "", r.get("fname") or ""))
    print(",".join(str(e) for e in snaps if len(seen.get(e, ())) < need))


if __name__ == "__main__":
    main()
