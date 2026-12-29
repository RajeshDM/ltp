#!/usr/bin/env python3
"""Status of the full-representation study (settled flag + relaxed plan + goal
regression; 2026-12-09, user): training progress and held-out / in-domain
results, for the dashboard (tools/campaign_dashboard.py embeds study_data())
and as a text table (python tools/all3_status.py).

Reads local files only. Account 2's logs and result jsonl are copied into
logs/blocks_dive/acct2/ by tools/all3_sync.sh (traces stripped).
"""
import collections
import json
import sys
import os
import re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DIVE = os.path.join(ROOT, "logs", "blocks_dive")
ACCT2 = os.path.join(DIVE, "acct2")
ZSP = os.path.join(ROOT, "logs", "zs_progress")
FOLDS = ["grid", "logistics", "gripper", "manyblocks", "visitall", "miconic", "spanner", "rovers"]
SPLITS = ["val_id", "val_ood", "easy", "medium", "hard"]
# plain GADAR (small data), held out: best of its 10 checkpoints on val_id /
# val_ood, and the bands at its loss-selected checkpoint (ICAPS27/tables)
PLAIN = {"grid": "0/0/0", "logistics": "0/0/0", "gripper": "0/0/0", "manyblocks": "0/0/0",
         "visitall": "98/76/48", "miconic": "0/0/0", "spanner": "2/0/0", "rovers": "0/0/0"}


def _first(*paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return None


def _train(tag):
    p = _first(os.path.join(DIVE, f"train_{tag}.log"), os.path.join(ACCT2, f"train_{tag}.log"))
    if not p:
        return {"state": "not started"}
    ep, tb = None, False
    for line in open(p, errors="replace"):
        m = re.match(r"Epoch (\d+)/(\d+)", line)
        if m:
            ep = (int(m.group(1)), int(m.group(2)))
        if "Traceback" in line or "OutOfMemoryError" in line:
            tb = True
    age = (os.path.getmtime(p) and (__import__("time").time() - os.path.getmtime(p)) / 60)
    state = "failed" if tb else ("done" if ep and ep[0] >= ep[1] else
                                 "preparing data" if not ep else "training")
    if state == "training" and age > 90:
        state = "stalled?"
    return {"state": state, "epoch": ep[0] if ep else None, "total": ep[1] if ep else None,
            "log_age_min": round(age)}


_BANDS = None


def _current_band_files():
    """{'<dir>_test_<band>': {problem files}} from campaign/reports/splits_manifest.json."""
    global _BANDS
    if _BANDS is None:
        _BANDS = {}
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from build_splits import SPLITS as _SP
            man = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                              "campaign", "reports", "splits_manifest.json")))
            for dom, splits in man.items():
                for band in ("easy", "medium", "hard"):
                    if dom in _SP and band in splits:
                        _BANDS[f"{_SP[dom]['dir']}_test_{band}"] = {r["file"] for r in splits[band]}
        except (OSError, ValueError, ImportError):
            pass
    return _BANDS


def _results(paths, min_n=1):
    """{epoch: {split: % solved}} from GABAR_GOAL_PROGRESS jsonl files. A split with
    fewer than min_n problems (a band still being evaluated) is left out."""
    # [n, solved within 500 steps, solved at all, any rollout ran past 500]. Since
    # 2026-12-10 the all3 configs run to 1000 steps; their first 500 are identical
    # to a 500-step run, so the primary number stays the 500-step one.
    agg = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, 0, 0]))
    recs = {}   # one record per (snapshot, problem): peeks, finals and requeued jobs overlap
    for p in paths:
        if not p or not os.path.exists(p):
            continue
        for line in open(p, errors="replace"):
            if not line.startswith("{"):
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            recs[(r.get("epoch"), r.get("fname"))] = r
    current = _current_band_files()
    for r in recs.values():
        head, _, fn = r.get("fname", "").partition("/")
        sp = next((s for s in SPLITS if head.endswith(s)), None)
        if sp is None:
            continue
        if head in current and fn.rsplit(".pddl", 1)[0] + ".pddl" not in current[head]:
            continue   # a band since rebuilt (Gripper, 2026-12-09): not the current problem set
        c = agg[r["epoch"]][sp]
        ok, steps = bool(r.get("success")), r.get("steps", 0)
        c[0] += 1
        c[1] += ok and steps <= 500
        c[2] += ok
        c[3] = c[3] or steps > 501
    out = {}
    for e, d in agg.items():
        out[e] = {s: round(100 * v[1] / v[0]) for s, v in d.items() if v[0] >= min_n}
        long = {s: round(100 * v[2] / v[0]) for s, v in d.items() if v[0] >= min_n and v[3]}
        if long:
            out[e]["cap1000"] = long
    return out


def _best(res, keys=("easy", "medium", "hard")):
    """Snapshot with the best mean over `keys` (ties -> earlier)."""
    cand = [(sum(r.get(k, 0) for k in keys), -e, e) for e, r in res.items() if any(k in r for k in keys)]
    if not cand:
        return None
    e = max(cand)[2]
    return {"epoch": e, **res[e]}


def study_data():
    rows = []
    for d in FOLDS:
        for seed, sfx in ((10, ""), (11, "_s11")):
            tag = f"all3_{d}{sfx}"
            sweep = [os.path.join(DIVE, f"zs_{tag}.jsonl"), os.path.join(ACCT2, f"zs_{tag}.jsonl")]
            # hourly peeks (seed 10) and the post-training candidates (all3_final.sh)
            files = ([f"dive_loo_all3_no_{d}_peek.jsonl"] if seed == 10 else []) + \
                [f"dive_loo_all3_no_{d}{sfx}_final.jsonl"]
            peek = [os.path.join(b, f) for f in files for b in (ZSP, ACCT2)]
            res = _results(sweep + peek)
            last = max(res) if res else None
            rows.append({"kind": "held-out", "domain": d, "seed": seed, "train": _train(tag),
                         "latest": ({"epoch": last, **res[last]} if last is not None else None),
                         "best": _best(res), "plain": PLAIN[d], "n_snapshots": len(res)})
    for d in FOLDS:
        tag = f"sd_all3_{d}"
        files = [os.path.join(DIVE, f"eval_{tag}.jsonl"), os.path.join(ACCT2, f"eval_{tag}.jsonl")]
        v2 = [f.replace(".jsonl", "_v2.jsonl") for f in files]   # Gripper: single-robot bands (2026-12-09)
        res = _results(v2 if d == "gripper" else files)
        last = max(res) if res else None
        rows.append({"kind": "single-domain", "domain": d, "seed": 10, "train": _train(tag),
                     "latest": ({"epoch": last, **res[last]} if last is not None else None),
                     "best": _best(res), "n_snapshots": len(res)})
    allres = {}
    for d in FOLDS:
        dom = "manyblocks_ipcc_big" if d == "manyblocks" else f"{d}_ipcc"
        r = _results([os.path.join(DIVE, f"eval_all8_all3_{dom}.jsonl")])
        if r:
            allres[d] = _best(r)
    rows.append({"kind": "all-8", "domain": "all", "seed": 10, "train": _train("all8_all3"),
                 "per_domain": allres})
    rules = {}
    for f in sorted(os.listdir(DIVE)) if os.path.isdir(DIVE) else []:
        m = re.match(r"rule_(features|regress|helpful)_(\w+?)_ipcc(?:_big)?\.txt$", f)
        if not m:
            continue
        cells = {}
        for line in open(os.path.join(DIVE, f)):
            p = line.split()
            if len(p) >= 5 and p[1] in ("easy", "medium", "hard"):
                cells[p[1]] = round(float(p[4]))
        rules.setdefault(m.group(2), {})[m.group(1)] = "/".join(
            str(cells.get(b, "-")) for b in ("easy", "medium", "hard"))
    return {"rows": rows, "rules": rules}


def _fmt(r):
    if not r:
        return "-"
    c = r.get("cap1000", {})
    return f"e{r['epoch']}: " + " ".join(f"{s}={r[s]}" + (f"({c[s]}@1k)" if s in c else "")
                                         for s in SPLITS if s in r)


if __name__ == "__main__":
    D = study_data()
    for row in D["rows"]:
        t = row["train"]
        ep = f"{t.get('epoch')}/{t.get('total')}" if t.get("epoch") is not None else ""
        if row["kind"] == "all-8":
            print(f"all-8 model: {t['state']} {ep}  " + "; ".join(
                f"{k} {_fmt(v)}" for k, v in row["per_domain"].items()))
            continue
        print(f"{row['kind']:13s} {row['domain']:10s} s{row['seed']}  {t['state']:14s} {ep:8s} "
              f"latest {_fmt(row['latest'])} | best {_fmt(row['best'])}"
              + (f" | plain {row['plain']}" if row.get("plain") else ""))
    print("rules:", json.dumps(D["rules"]))
