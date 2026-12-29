"""Dependency-free: tools/shard_plan.shards covers every problem exactly once."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from shard_plan import shards  # noqa: E402


def check(n, k):
    plan = shards(n, k)
    covered = [i for s, c in plan for i in range(s, s + c)]
    assert covered == list(range(n)), (n, k, plan)
    assert all(c > 0 for _, c in plan), (n, k, plan)
    assert len(plan) == min(max(k, 1), n) if n else plan == [], (n, k, plan)
    if plan:
        sizes = [c for _, c in plan]
        assert max(sizes) - min(sizes) <= 1, (n, k, plan)


def main():
    for n in range(0, 120):
        for k in range(1, 40):
            check(n, k)
    assert shards(50, 16)[-1] == (47, 3)        # the case that crashed (48+4 > 50)
    assert shards(4, 16) == [(0, 1), (1, 1), (2, 1), (3, 1)]
    print("ok  shards cover 0..N-1 exactly once, near-equal, never past N")
    print("\nall passed")


if __name__ == "__main__":
    main()
