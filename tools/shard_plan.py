#!/usr/bin/env python3
"""Split N test problems into contiguous shards for concurrent evaluation
processes (CLAUDE.md hazard 16). Prints one "<start> <count>" line per
non-empty shard; every problem 0..N-1 appears exactly once and no shard runs
past N (2026-12-05: a fixed 4-per-shard loop asked for problems 48-51 of 50
and every domain's last shard crashed with IndexError).

    python tools/shard_plan.py 50 16      # -> 16 lines, sizes 4 or 3
"""
import sys


def shards(n, k):
    """[(start, count)] covering range(n) in k near-equal contiguous parts."""
    if n <= 0:
        return []
    k = max(1, min(k, n))
    base, extra = divmod(n, k)
    out, start = [], 0
    for i in range(k):
        count = base + (1 if i < extra else 0)
        out.append((start, count))
        start += count
    return out


if __name__ == "__main__":
    for s, c in shards(int(sys.argv[1]), int(sys.argv[2])):
        print(s, c)
