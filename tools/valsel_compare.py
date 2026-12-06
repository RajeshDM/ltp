#!/usr/bin/env python3
"""Which validation signal picks the checkpoint that transfers? (C1)

Per p4 (bigger-data) fold, per periodic snapshot, side by side:
  loss   mean over training domains of Val-band loss relative to that
         domain's best snapshot (tools/select_checkpoint.py's scale-free score;
         lower = better)                      <- campaign/jobs/p4_valsel.sh step 1
  acc    mean teacher-forced top-1 whole-action accuracy on Val-band
  cov    mean Val-band coverage over training domains   <- p4_valsel.sh step 2
and the HELD-OUT domain's zero-shot results at that snapshot (every split
found in logs/zs_progress/<cfg>_peek.jsonl and <cfg>.jsonl): coverage and the
mean best goal fraction. Then each rule's pick (loss: lowest, ties earliest;
acc and cov: highest, ties LATEST) and the Spearman correlation of each signal
with held-out goal fraction across snapshots. The held-out numbers are for
judging the rules only - no rule reads them.

    python tools/valsel_compare.py p4_loo_jcbig_no_spanner [more configs...]
"""
import collections
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from select_checkpoint import relative_loss_scores  # noqa: E402


def rank(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r, i = [0.0] * len(x), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b):
    if len(a) < 3:
        return float("nan")
    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else float("nan")


def split_of(fname):
    folder = (fname or "").split("/")[0]
    for s in ("val_band", "val_id", "val_ood", "test_easy", "test_medium", "test_hard"):
        if folder.endswith(s):
            return folder[: -len(s) - 1], s.replace("test_", "")
    return folder, "train"


def progress(path):
    """{(folder, split): {epoch: [(success, goal fraction)]}}, last row per problem wins."""
    rows = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            fname = re.sub(r"\.pddl_\d+$", ".pddl", r.get("fname") or "")
            rows[(fname, r["epoch"])] = r
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    for (fname, ep), r in rows.items():
        out[split_of(fname)][ep].append((bool(r["success"]), r["max_sat"] / max(1, r["n_goal"])))
    return out


def main():
    for cfg in sys.argv[1:]:
        vl = os.path.join(ROOT, "cache", "results", f"{cfg}_valloss", "valloss_val_band.json")
        loss, acc = {}, {}
        if os.path.exists(vl):
            d = json.load(open(vl))
            per = {int(e): {k: v["loss"] for k, v in dv.items()} for e, dv in d["epochs"].items()}
            loss = relative_loss_scores(per, d["domains"])
            acc = {int(e): sum(v["acc"] for v in dv.values()) / len(dv) for e, dv in d["epochs"].items()}
        vb = progress(os.path.join(ROOT, "logs", "valsel", f"{cfg}_valband.jsonl"))
        doms = [k for k in vb if k[1] == "val_band"]
        n_need = {k: max(len(v) for v in vb[k].values()) for k in doms}
        cov = {}
        for ep in sorted({e for k in doms for e in vb[k]}):
            if all(len(vb[k].get(ep, [])) == n_need[k] for k in doms):
                cov[ep] = 100 * sum(sum(s for s, _ in vb[k][ep]) / n_need[k] for k in doms) / len(doms)
        held = collections.defaultdict(dict)
        for f in (f"{cfg}_peek.jsonl", f"{cfg}.jsonl"):
            for (folder, sp), byep in progress(os.path.join(ROOT, "logs", "zs_progress", f)).items():
                for ep, v in byep.items():
                    held[sp][ep] = (100 * sum(s for s, _ in v) / len(v), sum(g for _, g in v) / len(v), len(v))
        splits = [s for s in ("train", "val_id", "val_ood", "easy", "medium", "hard") if s in held]
        epochs = sorted(set(loss) | set(cov) | {e for s in splits for e in held[s]})
        print(f"\n== {cfg}   (validation: training domains' val_band; held-out: % solved (goal fraction))")
        print("epoch   loss    acc    cov | " + " ".join(f"{s:>13s}" for s in splits))
        for e in epochs:
            f = lambda m, fmt: (fmt % m[e]) if e in m else "-"
            cells = [f"{held[s][e][0]:3.0f} ({held[s][e][1]:.2f})" if e in held[s] else "-" for s in splits]
            print(f"{e:5d} {f(loss, '%6.3f'):>6s} {f(acc, '%6.3f'):>6s} {f(cov, '%5.1f'):>6s} | "
                  + " ".join(f"{c:>13s}" for c in cells))
        picks = {}
        if loss:
            picks["loss"] = min(loss, key=lambda e: (loss[e], e))
        if acc:
            picks["acc"] = max(acc, key=lambda e: (acc[e], e))
        if cov:
            picks["cov"] = max(cov, key=lambda e: (cov[e], e))
        for rule, e in picks.items():
            got = ", ".join(f"{s} {held[s][e][0]:.0f}%" for s in splits if e in held[s]) or "no held-out result yet"
            print(f"  {rule:4s} picks epoch {e}: {got}")
        ref = next((s for s in ("val_ood", "val_id", "easy") if s in held), None)
        if ref:
            for name, m, sign in (("loss", loss, -1), ("acc", acc, 1), ("cov", cov, 1)):
                es = [e for e in sorted(m) if e in held[ref]]
                if len(es) >= 3:
                    print(f"  spearman({name}, held-out {ref} goal fraction) = "
                          f"{spearman([sign * m[e] for e in es], [held[ref][e][1] for e in es]):+.2f} over {len(es)} snapshots")


if __name__ == "__main__":
    main()
