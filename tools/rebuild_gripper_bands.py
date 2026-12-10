#!/usr/bin/env python3
"""Single-robot Gripper test bands (2026-12-09, user) (C1).

The 2026-11 bands drew from gripper_ipcc/complex_traning_data, whose problems
have 5-13 robots; every training, validation and original test problem has
ONE. 12 of 50 easy and 25 of 50 medium problems were multi-robot, so the
bands measured agent count, not size (GABAR and GADAR: 1-robot 100%,
multi-robot ~0%). install_splits.select now skips multi-robot Gripper
candidates; easy keeps enough, medium needs more. This writes extra
single-robot medium candidates (51-75 balls, rooms 10-24: the generator
settings of every other generated test problem) next to the existing ones:

    python tools/rebuild_gripper_bands.py --build /nfs/hpc/share/mangannr/di_ltp/splits_build --n 60

and the same for easy at --sizes 46-50 (only multi-robot candidates there),
then tools/solve_split_candidates.py --domain gripper --splits medium and
tools/install_splits.py --domains gripper --replace --skip-typed.
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_splits import PDDL, SPLITS, content_hash, generate, problems_in  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", required=True)
    ap.add_argument("--split", default="medium")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--sizes", default="", help="lo-hi balls; default the split's range")
    args = ap.parse_args()
    lo, hi = SPLITS["gripper"][args.split]
    if args.sizes:   # easy: 46-50 had only multi-robot candidates
        lo, hi = map(int, args.sizes.split("-"))
    out = os.path.join(args.build, "gripper", args.split)
    base = os.path.join(PDDL, SPLITS["gripper"]["dir"])
    taken = {content_hash(p) for d in (base, base + "_test", out) for p in problems_in(d)}
    rng, sizes, made, tries = random.Random(args.seed), list(range(lo, hi + 1)), 0, 0
    while made < args.n and tries < 10 * args.n:
        name, text = generate("gripper", args.split, sizes[tries % len(sizes)], rng)
        tries += 1
        path = os.path.join(out, name) if name else None
        if not text or os.path.exists(path):
            continue
        with open(path, "w") as f:
            f.write(text)
        h = content_hash(path)
        if h in taken:
            os.remove(path)
            continue
        taken.add(h)
        made += 1
    print(f"wrote {made} single-robot gripper {args.split} candidates ({lo}-{hi} balls) to {out}")


if __name__ == "__main__":
    main()
