#!/usr/bin/env python3
"""The recorded rollouts are reproduced exactly, and a wrong step is noticed.

    python tests/test_golden_rollouts.py       (skipped without pddlgym or torch)

Runs the smaller recordings (about a minute). All of them:
    python tools/golden_rollouts.py check
"""
import logging
import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0" and __name__ == "__main__":
    os.execve(sys.executable, [sys.executable] + sys.argv, dict(os.environ, PYTHONHASHSEED="0"))
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE, os.path.join(HERE, "tools")]


def _path(name):
    from golden_rollouts import GOLDEN
    return os.path.join(GOLDEN, name + ".json.xz")


def test_small_recordings_are_reproduced_by_every_arm():
    from golden_rollouts import ARMS, check_file
    # negative preconditions; two-argument stacking; FF ties and dead ends
    for name in ("ferry", "blocksworld", "spanner"):
        assert check_file(_path(name), list(ARMS)) == 0


def _broken(arm, owner, attribute, wrong, name="spanner"):
    from golden_rollouts import check_file
    right = getattr(owner, attribute)
    setattr(owner, attribute, wrong(right))
    try:
        print("     (broken on purpose:)")
        assert check_file(_path(name), [arm]) > 0
    finally:
        setattr(owner, attribute, right)


def test_a_missing_action_is_noticed():
    from ploi.fast_actions import ActionEngine
    _broken("actions", ActionEngine, "applicable", lambda right: lambda self, s: list(right(self, s))[1:])


def test_a_missing_edge_is_noticed():
    from ploi import fast_graph

    def wrong(right):
        def rows(a, b, f, *rest):
            return right(a[:-1], b[:-1], f[:-1], *rest)
        return rows
    _broken("graph", fast_graph, "_edge_rows", wrong)


def test_another_relaxed_plan_of_equal_cost_is_noticed():
    """Same distances, other ties: what a merely correct FF would return."""
    from ploi import fast_relaxed

    def wrong(right):
        def relevant(operators, goals):
            return right(operators, goals)[::-1]
        return relevant
    if _comparable("spanner"):
        _broken("relaxed", fast_relaxed, "_relevant", wrong)


def _comparable(name):
    import json
    import lzma
    from golden_rollouts import hashing
    with lzma.open(_path(name), "rt") as f:
        return json.load(f)["hashing"] == hashing()


if __name__ == "__main__":
    try:
        import pddlgym  # noqa: F401
        import ploi.datautils_ltp  # noqa: F401
    except ImportError as e:
        print(f"SKIPPED: {e}")
        sys.exit(0)
    logging.disable(logging.INFO)
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception as e:  # noqa: BLE001
                failures += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    print("\nall passed" if not failures else f"\n{failures} FAILED")
    sys.exit(1 if failures else 0)
