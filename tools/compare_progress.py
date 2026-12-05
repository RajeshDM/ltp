#!/usr/bin/env python3
"""Compare per-problem evaluation OUTCOMES between two GABAR_GOAL_PROGRESS
files (or one against a golden file) - the outcome half of
tools/eval_regression.sh (C1 infrastructure).

    python tools/compare_progress.py REF.jsonl OTHER.jsonl
    python tools/compare_progress.py --golden tests/golden/eval_regression.json --fixture NAME RUN.jsonl [--update]

Per problem (domain, epoch, problem file) it compares: solved, steps taken,
most goal atoms true at once, goal atoms at the end, and states revisited.
Any difference is printed and the exit code is 1. Problems present in one
file only are differences too (a shard that silently skipped problems).
"""
import argparse
import json
import os
import re
import sys

FIELDS = ("success", "steps", "max_sat", "final_sat", "repeated")


def load(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        fname = re.sub(r"\.pddl_\d+$", ".pddl", r.get("fname") or "")
        out[f"{r['domain']}|{r['epoch']}|{fname}"] = {k: r[k] for k in FIELDS}
    return out


def diff(ref, other, a="ref", b="other"):
    bad = []
    for k in sorted(set(ref) | set(other)):
        if k not in other:
            bad.append(f"  {k}: only in {a}")
        elif k not in ref:
            bad.append(f"  {k}: only in {b}")
        elif ref[k] != other[k]:
            bad.append(f"  {k}: {a} {ref[k]} != {b} {other[k]}")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--golden"); ap.add_argument("--fixture"); ap.add_argument("--update", action="store_true")
    args = ap.parse_args()
    if args.golden:
        run = load(args.files[0])
        gold = json.load(open(args.golden)) if os.path.exists(args.golden) else {}
        if args.update:
            gold[args.fixture] = run
            json.dump(gold, open(args.golden, "w"), indent=1, sort_keys=True)
            print(f"golden {args.fixture}: wrote {len(run)} problems -> {args.golden}")
            return 0
        if args.fixture not in gold:
            print(f"golden {args.fixture}: MISSING in {args.golden} (run with --update once, on known-good code)")
            return 1
        bad = diff(gold[args.fixture], run, "golden", "run")
    else:
        bad = diff(load(args.files[0]), load(args.files[1]), os.path.basename(args.files[0]), os.path.basename(args.files[1]))
    n = len(load(args.files[-1]))
    if bad:
        print(f"MISMATCH ({len(bad)} of {n} problems):"); print("\n".join(bad[:20]))
        return 1
    print(f"SAME ({n} problems)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
