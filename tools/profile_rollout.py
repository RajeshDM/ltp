#!/usr/bin/env python3
"""Where a rollout step spends its time, and what each speedup is worth (C1).

    python tools/profile_rollout.py --domain Logistics_ipcc --problem 95
    python tools/profile_rollout.py --domain-file d/domain.pddl --problem-file d/testing/hard/p30.pddl

Five arms walk the SAME recorded states and actions:

    reference   pddlgym grounding/stepping, _state_to_graph_ltp
    +actions    GABAR_FAST_ACTIONS only (ploi/fast_actions.py)
    +graph      GABAR_FAST_GRAPH only   (ploi/fast_graph.py)
    +relaxed    GABAR_FAST_RELAXED only (ploi/fast_relaxed.py)
    all         what an evaluation with the three switches runs

for GABAR's features (per_domain) and GADAR's: joint_chain (GADAR-CHAIN) and
joint_chain_settle+rp+gr (the full representation; +rp / +gr / +gp append the
--relaxed-plan / --goal-regression / --goal-protect columns to any). `relaxed`
is FF's relaxed plan. Columns are
milliseconds per step, except `once` (seconds per problem, before the first
action). `convert` turns the arrays into tensors on --device; `network` is an
UNTRAINED model of the suite's size: right for timing, meaningless as a policy.
Both need torch (--no-network skips them). Time the network on the GPU that
will run the evaluation: on a CPU it dwarfs everything else. An arm that
exceeds --limit seconds prints as such.

A new speedup should add an arm here, so its effect is measured alone and in
combination before it is believed.
"""
import argparse
import os
import random
import signal
import sys
import tempfile
import time
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ARMS = [("reference", False, False, False), ("+actions", True, False, False),
        ("+graph", False, True, False), ("+relaxed", False, False, True),
        ("all", True, True, True)]
COLUMNS = ["actions", "relaxed", "graph", "allowed", "convert", "network", "step"]


class _Limit(Exception):
    pass


def _alarm(*_):
    raise _Limit


def make_env(args):
    if args.domain:
        import pddlgym
        return pddlgym.make(f"PDDLEnv{args.domain}{'Test' if args.split == 'test' else ''}-v0")
    from pddlgym.core import PDDLEnv
    tmp = tempfile.mkdtemp()
    os.symlink(os.path.abspath(args.problem_file), os.path.join(tmp, "p.pddl"))
    return PDDLEnv(args.domain_file, tmp, operators_as_actions=True, dynamic_action_space=True)


def record_walk(args):
    """A seeded walk: [(state, action taken)]. Uses the action engine, so it
    exists even where pddlgym cannot ground the problem."""
    from ploi.fast_actions import install
    env = make_env(args)
    install(env)
    env.fix_problem_index(args.problem)
    state, _ = env.reset()
    rng, walk = random.Random(args.seed), []
    for _ in range(args.steps):
        actions = sorted(env.action_space.all_ground_literals(state), key=repr)
        if not actions:
            break
        action = rng.choice(actions)
        walk.append((state, action))
        state = env.step(action)[0]
    return walk, env.action_space._action_predicate_to_operators


def metadata(featurization, space, walk):
    from ploi import relaxed_plan as rp
    base, *columns = featurization.split("+")
    md = _base_metadata(base, space, walk)
    for c in columns:
        {"rp": rp.add_rp_columns, "gr": rp.add_gr_columns, "gp": rp.add_gp_columns}[c](md)
    return md


def _base_metadata(featurization, space, walk):
    if featurization == "per_domain":
        from ploi.datautils_ltp import _create_graph_structure_ltp
        out = _create_graph_structure_ltp(
            [[[s for s, _ in walk]], None, None, space],
            args=types.SimpleNamespace(cheating_input=False, model_version=0))
        return next(x for x in (out if isinstance(out, tuple) else [out]) if isinstance(x, dict))
    from ploi.lifted_layer import build_lifted_metadata
    kp = max(len(p.var_types or ()) for p in {l.predicate for s, _ in walk[:1] for l in s.literals})
    ka = max(len(op.params) for op in space.values())
    return build_lifted_metadata(space, max(kp, 2), ka, featurization)


def untrained_model(md, space, device):
    """A model of the suite's size, or None without torch."""
    try:
        import torch
        from ploi.argparsers import get_ploi_argument_parser
        from ploi.modelutils_ltp import GNN_GRU
        d = get_ploi_argument_parser().parse_args([])
        return GNN_GRU(
            n_features=md['num_node_features'], n_edge_features=md['num_edge_features'],
            n_global_features=md['num_node_features'], n_hidden=d.representation_size,
            gnn_rounds=9, num_decoder_layers=d.gru_layers, dropout=0.0, attn_dropout=0.0,
            action_space=space, batch_size=1, n_heads=1, g_node=True,
            num_mlp_layers_gnn=d.num_mlp_layers_gnn, device=device,
            action_options=d.action_options, object_options=d.object_options,
            ablation="main").to(device).eval()
    except ImportError as e:
        if not getattr(untrained_model, "told", False):
            untrained_model.told = True
            print(f"(no network column: {e})")
        return None


def run_arm(args, walk, space, md, fast_actions, fast_graph, fast_relaxed, model):
    from ploi.datautils_ltp import state_to_graph_wrapper
    from ploi.run_planner_with_ltp_v2 import (StateMonitor, build_grounding_prefix_map,
                                              convert_graph_to_model_input_v2)
    clock, spent = time.perf_counter, dict.fromkeys(COLUMNS, 0.0)
    env = make_env(args)
    if fast_actions:
        from ploi.fast_actions import install
        install(env)
    env.fix_problem_index(args.problem)
    state, _ = env.reset()
    from ploi import relaxed_plan as rp
    rp.register_env(env)
    os.environ["GABAR_FAST_RELAXED"] = "1" if fast_relaxed else ""
    rp._TASKS.clear(); rp._FAST.clear(); rp._LAST.clear(); rp._PFILES.clear()       # every arm pays for its own grounding
    relaxed, original = [0.0], getattr(rp.state_info, "original", rp.state_info)

    def timed(*a):
        t = clock()
        try:
            return original(*a)
        finally:
            relaxed[0] += clock() - t
    timed.original = original
    rp.state_info = timed
    begin = clock()
    if md.get('relaxed_plan') or md.get('goal_regression'):
        rp.state_info(state, state.goal, space)
    env.action_space.all_ground_literals(state)
    builder = None
    if fast_graph:
        from ploi.fast_graph import GraphBuilder
        builder = GraphBuilder(state.objects, state.goal, space, md)
        builder.build(state, [])
    once = clock() - begin
    order, monitor = list(space), StateMonitor()
    relaxed[0] = 0.0
    for state, action in walk:
        t0 = clock()
        groundings = list(env.action_space.all_ground_literals(state))
        t1 = clock()
        if builder:
            graph, table = builder.build(state, groundings)
        else:
            graph, _, table = state_to_graph_wrapper(
                state, space, groundings, None, None, md, None, None, state.goal)
        t2 = clock()
        allowed = build_grounding_prefix_map(groundings, order, table)
        t3 = clock()
        if model is not None:
            import torch
            model._decode_allowed_batch = [allowed]
            data = convert_graph_to_model_input_v2([graph], args.device)
            if "cuda" in args.device:
                torch.cuda.synchronize()
            tc = clock()
            with torch.inference_mode():
                model.forward_with_parallel_beam_search(data)
            if "cuda" in args.device:
                torch.cuda.synchronize()
        else:
            tc = t3
        t4 = clock()
        # The executor's half of a step: legality check, next state, revisit
        # check. set_state: the recorded walk is replayed, not a new one.
        {(g.predicate, tuple(g.variables)) for g in groundings}
        env.unwrapped.set_state(state)
        following = env.step(action)[0]
        monitor.has_visited(following)
        monitor.add_state(following)
        t5 = clock()
        for name, dt in zip(COLUMNS, (t1 - t0, relaxed[0], t2 - t1 - relaxed[0], t3 - t2, tc - t3,
                                      t4 - tc, t5 - t4)):
            spent[name] += dt
        relaxed[0] = 0.0
    return once, {k: 1000 * v / len(walk) for k, v in spent.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", help="pddlgym name, e.g. Logistics_ipcc")
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--problem", type=int, default=0, help="problem index (default 0)")
    ap.add_argument("--domain-file")
    ap.add_argument("--problem-file")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=60, help="seconds per arm")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-network", action="store_true")
    ap.add_argument("--features", default="per_domain,joint_chain_settle+rp+gr")
    ap.add_argument("--arms", default=",".join(a for a, *_ in ARMS))
    args = ap.parse_args()
    if bool(args.domain) == bool(args.domain_file):
        ap.error("give --domain, or --domain-file with --problem-file")

    if os.environ.get("PYTHONHASHSEED") != "0":     # ploi/relaxed_plan.py requires it
        os.execve(sys.executable, [sys.executable] + sys.argv, dict(os.environ, PYTHONHASHSEED="0"))

    signal.signal(signal.SIGALRM, _alarm)
    walk, space = record_walk(args)
    if not walk:
        sys.exit("no applicable action in the first state")
    state = walk[0][0]
    label = args.domain or os.path.basename(os.path.dirname(os.path.abspath(args.domain_file)))
    print(f"== {label}: {len(state.objects)} objects, {len(state.literals)} facts, "
          f"{len(walk)} steps")
    print(f"{'features':<26}{'arm':<11}{'once s':>8}" + "".join(f"{c:>9}" for c in COLUMNS)
          + f"{'total ms':>10}")
    for features in args.features.split(","):
        md = metadata(features, space, walk)
        model = None if args.no_network else untrained_model(md, space, args.device)
        for name, *switches in ARMS:
            if name not in args.arms.split(","):
                continue
            signal.alarm(args.limit)
            try:
                once, ms = run_arm(args, walk, space, md, *switches, model)
                signal.alarm(0)
                print(f"{features:<26}{name:<11}{once:>8.2f}"
                      + "".join(f"{ms[c]:>9.2f}" for c in COLUMNS)
                      + f"{sum(ms.values()):>10.2f}", flush=True)
            except _Limit:
                print(f"{features:<26}{name:<11}  over {args.limit} s", flush=True)
            finally:
                signal.alarm(0)


if __name__ == "__main__":
    main()
