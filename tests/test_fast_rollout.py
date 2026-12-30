#!/usr/bin/env python3
"""The rollout speedups change nothing but the time, on real pddlgym domains.

    python tests/test_fast_rollout.py        (skipped without pddlgym or torch)

Three small domains that together cover what the engine and the builder have to
get right: negative and zero-argument preconditions, one-effect operators, an
operator that switches another one off (neg); types and a parameter that no
precondition mentions (gripper); a zero-argument fact that comes and goes, and
two-argument operators over one type (blocks). tools/check_fast_rollout.py runs
the same comparison on the installed suite domains.
"""
import logging
import os
import sys
import tempfile

# ploi/relaxed_plan.py insists on it so that training and test PROCESSES agree;
# here both graphs come from this one process.
os.environ["PYTHONHASHSEED"] = "0"

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))

DOMAINS = {
    "neg": ("""(define (domain negd) (:requirements :strips :negative-preconditions)
 (:predicates (lit ?x) (adj ?x ?y) (at ?x) (wet ?x) (power))
 (:action light :parameters (?x) :precondition (and (power) (at ?x) (not (lit ?x)) (not (wet ?x))) :effect (lit ?x))
 (:action douse :parameters (?x) :precondition (and (at ?x) (lit ?x)) :effect (and (not (lit ?x)) (wet ?x)))
 (:action dry :parameters (?x) :precondition (and (at ?x) (wet ?x)) :effect (and (not (wet ?x))))
 (:action off :parameters (?x) :precondition (and (power) (at ?x)) :effect (and (not (power))))
 (:action on :parameters (?x) :precondition (and (at ?x) (not (power))) :effect (and (power)))
 (:action go :parameters (?x ?y) :precondition (and (at ?x) (adj ?x ?y)) :effect (and (at ?y) (not (at ?x)))))""",
"""(define (problem n) (:domain negd) (:objects a b c)
 (:init (at a) (power) (adj a b) (adj b c) (adj b a) (adj c b) (lit b) (wet c)) (:goal (and (lit a) (lit c) (wet b) (wet a))))"""),
    "gripper": ("""(define (domain gripper) (:requirements :strips :typing) (:types room ball gripper)
 (:predicates (at-robby ?r - room) (at ?b - ball ?r - room) (free ?g - gripper) (carry ?o - ball ?g - gripper))
 (:action move :parameters (?from - room ?to - room) :precondition (and (at-robby ?from)) :effect (and (at-robby ?to) (not (at-robby ?from))))
 (:action pick :parameters (?obj - ball ?room - room ?gripper - gripper) :precondition (and (at ?obj ?room) (at-robby ?room) (free ?gripper)) :effect (and (carry ?obj ?gripper) (not (at ?obj ?room)) (not (free ?gripper))))
 (:action drop :parameters (?obj - ball ?room - room ?gripper - gripper) :precondition (and (carry ?obj ?gripper) (at-robby ?room)) :effect (and (at ?obj ?room) (free ?gripper) (not (carry ?obj ?gripper)))))""",
"""(define (problem g) (:domain gripper) (:objects rooma roomb roomc - room b1 b2 b3 b4 - ball left right - gripper)
 (:init (at-robby rooma) (free left) (free right) (at b1 rooma) (at b2 rooma) (at b3 roomb) (at b4 roomc)) (:goal (and (at b1 roomb) (at b2 roomc) (at b3 rooma) (at b4 rooma))))"""),
    "blocks": ("""(define (domain blocks) (:requirements :strips :typing) (:types block)
 (:predicates (on ?x - block ?y - block) (ontable ?x - block) (clear ?x - block) (handempty) (holding ?x - block))
 (:action pick-up :parameters (?x - block) :precondition (and (clear ?x) (ontable ?x) (handempty)) :effect (and (not (ontable ?x)) (not (clear ?x)) (not (handempty)) (holding ?x)))
 (:action put-down :parameters (?x - block) :precondition (and (holding ?x)) :effect (and (not (holding ?x)) (clear ?x) (handempty) (ontable ?x)))
 (:action stack :parameters (?x - block ?y - block) :precondition (and (holding ?x) (clear ?y)) :effect (and (not (holding ?x)) (not (clear ?y)) (clear ?x) (handempty) (on ?x ?y)))
 (:action unstack :parameters (?x - block ?y - block) :precondition (and (on ?x ?y) (clear ?x) (handempty)) :effect (and (holding ?x) (clear ?y) (not (clear ?x)) (not (handempty)) (not (on ?x ?y)))))""",
"""(define (problem b) (:domain blocks) (:objects a b c d e - block)
 (:init (ontable a) (on b a) (clear b) (ontable c) (on d c) (clear d) (ontable e) (clear e) (handempty)) (:goal (and (on a b) (on b c) (on c d) (on d e))))"""),
}


def _env(name):
    from pddlgym.core import PDDLEnv
    d = tempfile.mkdtemp()
    os.mkdir(os.path.join(d, "p"))
    for path, text in zip(("domain.pddl", "p/p1.pddl"), DOMAINS[name]):
        with open(os.path.join(d, path), "w") as f:
            f.write(text)
    return PDDLEnv(os.path.join(d, "domain.pddl"), os.path.join(d, "p"),
                   operators_as_actions=True, dynamic_action_space=True)


def test_actions_states_and_graphs_equal_the_reference():
    from check_fast_rollout import compare
    for name in DOMAINS:
        assert compare(lambda: _env(name), name, 1, 40, seed=0) == 0


def test_the_comparison_notices_a_wrong_graph():
    from check_fast_rollout import compare
    from ploi.fast_graph import GraphBuilder

    class Wrong(GraphBuilder):
        def build(self, state, groundings):
            return super().build(state, groundings[1:])      # one action missing
    assert compare(lambda: _env("gripper"), "gripper (broken on purpose)", 1, 10,
                   seed=0, builder_class=Wrong) > 0

    class NoPlanning(GraphBuilder):
        def _planning_features(self, *args):
            return []                                        # columns left empty
    assert compare(lambda: _env("blocks"), "blocks (no planning columns, on purpose)", 1, 10,
                   seed=0, builder_class=NoPlanning) > 0


def test_successor_sets_iterate_in_pddlgyms_order():
    """Equal states are not enough: pyperplan breaks ties in set order."""
    import random
    from ploi.fast_actions import install
    for name in DOMAINS:
        envs = [_env(name), _env(name)]
        install(envs[1])
        for env in envs:
            env.fix_problem_index(0)
        states, rng = [env.reset()[0] for env in envs], random.Random(0)
        for _ in range(60):
            assert list(states[0].literals) == list(states[1].literals), name
            action = rng.choice(sorted(envs[0].action_space.all_ground_literals(states[0]), key=repr))
            states = [env.step(action)[0] for env in envs]


def test_relaxed_plans_equal_pyperplan():
    import random
    from ploi import relaxed_plan as rp
    for name in ("gripper", "blocks"):
        env = _env(name)
        env.fix_problem_index(0)
        rp.register_env(env)
        space = env.action_space._action_predicate_to_operators
        state, _ = env.reset()
        rng, states = random.Random(0), []
        for _ in range(40):
            states.append(state)
            actions = sorted(env.action_space.all_ground_literals(state), key=repr)
            state = env.step(rng.choice(actions))[0]
        states += rng.sample(states, len(states))       # jumps, not only steps
        results = []
        for switch in ("", "1"):
            os.environ["GABAR_FAST_RELAXED"] = switch
            results.append([rp.state_info(s, s.goal, space) for s in states])
        os.environ["GABAR_FAST_RELAXED"] = ""
        assert results[0] == results[1], name


def test_too_many_actions_is_reported_and_the_engine_recovers():
    from ploi.fast_actions import ActionEngine, TooManyActions
    env = _env("gripper")
    env.fix_problem_index(0)
    state, _ = env.reset()
    space = env.action_space._action_predicate_to_operators
    engine = ActionEngine(space, max_actions=2)
    for _ in range(2):
        try:
            engine.applicable(state)
            raise AssertionError("limit not enforced")
        except TooManyActions:
            pass
    engine.max_actions = None
    assert set(engine.applicable(state)) == set(env.action_space.all_ground_literals(state))


def test_a_problem_with_the_same_objects_and_other_static_facts():
    """The sequential evaluator keeps one engine for all problems."""
    from ploi.fast_actions import ActionEngine
    env = _env("neg")
    env.fix_problem_index(0)
    state, _ = env.reset()
    space = env.action_space._action_predicate_to_operators
    engine = ActionEngine(space)
    fewer = state.with_literals(frozenset(
        l for l in state.literals
        if (l.predicate.name, [v.name for v in l.variables]) != ("adj", ["a", "b"])))
    assert len(fewer.literals) == len(state.literals) - 1
    for s in (state, fewer, state):
        assert set(engine.applicable(s)) == set(ActionEngine(space).applicable(s))


def test_an_inapplicable_action_leaves_the_state_unchanged():
    from ploi.fast_actions import install
    env = _env("blocks")
    install(env)
    env.fix_problem_index(0)
    state, _ = env.reset()
    b = {o.name: o for o in state.objects}
    stack = next(p for p in env.action_space._action_predicate_to_operators if p.name == "stack")
    assert env.step(stack(b["a"], b["b"]))[0] == state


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
