#!/usr/bin/env python3
"""The ipc2023_* benchmark: no test problem in training or validation, lazy
loading, the loop detector's compact keys, and resuming an evaluation.

    python tests/test_ipc2023.py     (parts skip without pddlgym / data/ipc2023)
"""
import copy
import json
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE, os.path.join(HERE, "tools")]


def test_training_split_is_disjoint_and_keeps_the_largest_problems():
    from install_ipc2023 import split_training
    for n in (89, 99):
        files = [f"p{i:02d}.pddl" for i in range(1, n + 1)]
        random.Random(n).shuffle(files)
        train, val_id, val_ood = split_training(files)
        assert sorted(train + val_id + val_ood) == sorted(files)
        assert len(val_id) == len(val_ood) == 10 and f"p{n}.pddl" in train
        assert min(val_ood) > f"p{n - 30}.pddl"


def test_the_manifest_has_every_problem_of_the_benchmark():
    from install_ipc2023 import MANIFEST
    from ploi.ipc2023 import DOMAINS
    folders = json.load(open(MANIFEST))["folders"]
    for d in DOMAINS:
        for band in ("easy", "medium", "hard"):
            assert folders[f"ipc2023_{d}_test_{band}"][0] == 30
        assert os.path.exists(os.path.join(HERE, "configs", f"ipc2023_gabar_{d}.yaml"))


def test_a_problem_is_parsed_only_when_needed_and_survives_copying():
    from ploi.ipc2023 import LazyProblem
    parsed = []

    class Parsed:
        goal = "g"
    p = LazyProblem("a/p1.pddl", lambda: parsed.append(1) or Parsed())
    q = copy.deepcopy(p)
    assert q.problem_fname == "a/p1.pddl" and not parsed
    assert p.goal == p.goal == "g" and len(parsed) == 1
    assert q.goal == "g" and len(parsed) == 2


def test_an_evaluation_continues_where_it_stopped():
    import ipc2023_eval as E
    assert E.groups(range(5), 2) == [(0, 2), (2, 2), (4, 1)]
    assert E.groups([1, 2, 5, 6, 7], 10) == [(1, 2), (5, 3)]
    folder, E.folder = E.folder, lambda name: d
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "hard_00-01.jsonl"), "w") as f:
            f.write(json.dumps({"epoch": 50, "problem": 0}) + "\n")
            f.write(json.dumps({"epoch": 100, "problem": 1}) + "\n")
            f.write('{"epoch": 50, "prob')          # killed while writing
        assert list(E.records("x", 50)) == [("hard", 0)]
    E.folder = folder


def test_the_loop_detector_still_tells_states_apart():
    from ploi.run_planner_with_ltp_v2 import StateMonitor

    class S:
        def __init__(self, facts):
            self.literals = frozenset(facts)
    rng, monitor, seen = random.Random(0), StateMonitor(), set()
    for _ in range(2000):
        s = S(x for x in range(9) if rng.random() < 0.5)
        assert monitor.has_visited(s) == (s.literals in seen)
        monitor.add_state(s)
        seen.add(s.literals)
        if rng.random() < 0.3:
            monitor.remove_state(s)
            seen.discard(s.literals)


def test_every_installed_domain_loads_by_name():
    from ploi import ipc2023
    if not os.path.isdir(ipc2023.data_dir()):
        return print("     (not installed here: python tools/install_ipc2023.py)")
    import pddlgym
    for d in ipc2023.DOMAINS:
        for split, count in (("", 60), ("ValId", 10), ("ValOod", 10), ("Easy", 30), ("Medium", 30), ("Hard", 30)):
            env = pddlgym.make(f"PDDLEnvIpc2023_{d}{split}-v0").unwrapped
            assert len(env.problems) >= count, (d, split)
            if split in ("Easy", "Medium", "Hard"):
                assert all(ipc2023.reference_steps(p.problem_fname) > 0 for p in env.problems)
            if split != "Hard":
                env.fix_problem_index(0)
                assert env.reset()[0].literals


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except ImportError as e:
                print(f"SKIP {name}: {e}")
            except Exception as e:  # noqa: BLE001
                failures += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    print("\nall passed" if not failures else f"\n{failures} FAILED")
    sys.exit(1 if failures else 0)
