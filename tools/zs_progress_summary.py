#!/usr/bin/env python3
"""Summarize GABAR_GOAL_PROGRESS records (campaign/jobs/zs_progress.sh) (C1).

    python tools/zs_progress_summary.py [logs/zs_progress/*.jsonl]

Per fold, split and epoch: coverage, mean best goal fraction (most goal atoms
true at once / goal size), share of problems that came within one goal atom
or reached >= half the goal, and mean steps. A zero coverage with a high
best fraction is a near miss; with a low one, the policy makes no progress.
"""
import collections
import glob
import json
import re
import sys


def split_of(fname):
    m = re.search(r"_(val_id|val_ood|test_easy|test_medium|test_hard)/", fname or "")
    return m.group(1) if m else "train"  # the base env: the domain's training problems


def main():
    paths = sys.argv[1:] or sorted(glob.glob("logs/zs_progress/p*_loo_*.jsonl"))
    for path in paths:
        rows = collections.defaultdict(list)
        for line in open(path):
            r = json.loads(line)
            rows[(split_of(r["fname"]), r["epoch"])].append(r)
        print(f"== {path}")
        print(f"{'split':12s} {'epoch':>5s} {'n':>3s} {'cov%':>5s} {'bestfrac':>8s} "
              f"{'<=1 left':>8s} {'>=half':>6s} {'steps':>6s}")
        for (split, epoch), rs in sorted(rows.items()):
            n = len(rs)
            frac = [r["max_sat"] / r["n_goal"] for r in rs if r["n_goal"]]
            print(f"{split:12s} {epoch:>5} {n:>3d} {100*sum(r['success'] for r in rs)/n:5.0f} "
                  f"{sum(frac)/max(len(frac),1):8.2f} "
                  f"{100*sum(r['n_goal'] - r['max_sat'] <= 1 for r in rs)/n:7.0f}% "
                  f"{100*sum(f >= 0.5 for f in frac)/n:5.0f}% "
                  f"{sum(r['steps'] for r in rs)/n:6.0f}")


if __name__ == "__main__":
    main()
