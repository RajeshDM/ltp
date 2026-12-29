"""Dependency-free tests for tools/eval_regression_check.py: floating-point
near-ties are excused, real changes are not (C1 infrastructure).

    python tests/test_eval_regression_check.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from eval_regression_check import walk, near_tie, outcome_check  # noqa: E402

TOL = 1e-2
A, B, C = (0, 1, 2), (0, 1, 3), (1, 4, 5)


def tr(*steps):
    return {i: list(c) for i, c in enumerate(steps)}


def test_identical_is_same():
    t = tr([(30.0, A), (29.0, B)], [(31.0, B), (12.0, C)])
    assert walk(t, t, TOL) == ("same",)


def test_hardware_drift_below_tol_is_same():
    ref = tr([(30.0, A), (29.0, B)])
    run = tr([(30.0004, A), (28.9997, B)])
    assert walk(ref, run, TOL) == ("same",)


def test_near_tie_swap_is_fork_and_later_steps_ignored():
    ref = tr([(30.00005, A), (30.0, B)], [(5.0, C)])
    run = tr([(30.00002, B), (30.00001, A)], [(40.0, A)], [(1.0, B)])  # forked: anything goes after
    v = walk(ref, run, TOL)
    assert v[0] == "fork" and v[1] == 0 and v[2] == 0, v


def test_reorder_between_separated_scores_diverges():
    ref = tr([(30.0, A), (25.0, B)])
    run = tr([(30.0, B), (25.0, A)])
    assert walk(ref, run, TOL)[0] == "DIVERGE"


def test_score_drift_beyond_tol_diverges_even_with_same_actions():
    ref = tr([(30.0, A), (25.0, B)])
    run = tr([(30.5, A), (25.0, B)])
    assert walk(ref, run, TOL)[0] == "DIVERGE"


def test_rollout_length_change_without_tie_diverges():
    ref = tr([(30.0, A), (25.0, B)], [(30.0, A), (25.0, B)])
    run = tr([(30.0, A), (25.0, B)])
    assert walk(ref, run, TOL)[0] == "DIVERGE"


def test_beam_edge_drop_near_tie_is_fork_far_is_diverge():
    ref = tr([(30.0, A), (20.0, B), (10.000001, C)])
    near = tr([(30.0, A), (20.0, B)])
    assert walk(ref, near, TOL)[0] == "DIVERGE"  # dropped a candidate 10 below the last kept one
    ref2 = tr([(30.0, A), (20.0, B), (19.999, C)])
    assert walk(ref2, near, TOL)[0] == "fork"


def test_near_tie_detector():
    assert near_tie([(30.0, A), (29.995, B)], TOL)
    assert not near_tie([(30.0, A), (29.0, B)], TOL)


def test_outcome_mismatch_fails_unless_excused():
    ref = {"p1": {"success": True, "steps": 10}, "p2": {"success": True, "steps": 12}}
    run = {"p1": {"success": True, "steps": 10}, "p2": {"success": False, "steps": 500}}
    bad, exc = outcome_check(ref, run, set())
    assert len(bad) == 1 and not exc
    bad, exc = outcome_check(ref, run, {"p2"})
    assert not bad and len(exc) == 1
    bad, _ = outcome_check(ref, {"p1": ref["p1"]}, set())  # a shard that skipped p2
    assert len(bad) == 1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all passed")
