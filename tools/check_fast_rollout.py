#!/usr/bin/env python3
"""The rollout speedups must change nothing but the time (C1, C2).

    python tools/check_fast_rollout.py                          # the eight suite domains
    python tools/check_fast_rollout.py --domain Rovers_ipcc --problems 4 --steps 60
    python tools/check_fast_rollout.py --domain-file d/domain.pddl --problem-dir d/training/easy

Walks seeded random rollouts, reverting to an earlier state every seventh step
as the executor's revisit check does, and compares with the reference code:

  - GABAR_FAST_ACTIONS (ploi/fast_actions.py): the set of applicable actions
    and the next state, against pddlgym;
  - GABAR_FAST_GRAPH (ploi/fast_graph.py): every array of every graph (values,
    dtype, shape) and the node -> entity table, against state_to_graph_wrapper,
    for GABAR's features and every structural/lifted featurization.

Exit 1 on any difference. Run it on the machine that will evaluate: the
installed pddlgym fork is what the engine has to agree with.
"""
import argparse
import logging
import os
import random
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SUITE = ["Manyblocks_ipcc_big", "Gripper_ipcc", "Miconic_ipcc", "Visitall_ipcc",
         "Grid_ipcc", "Logistics_ipcc", "Spanner_ipcc", "Rovers_ipcc"]


def featurizations(space, states, kp, ka):
    """{name: graph_metadata}: per-domain, structural, every lifted mode, and a
    vocabulary with holes (a union model on a domain it never saw)."""
    from ploi.datautils_ltp import _create_graph_structure_ltp
    from ploi.lifted_layer import LIFTED_MODES, build_lifted_metadata
    from ploi.structural import build_structural_metadata
    out = _create_graph_structure_ltp(
        [[states], None, None, space],
        args=types.SimpleNamespace(cheating_input=False, model_version=0))
    own = next(x for x in (out if isinstance(out, tuple) else [out]) if isinstance(x, dict))
    holes = dict(own, allow_unknown_symbols=True)
    keep = ("agent", "action_node", "object_node", "predicate_node", "goal_pred", "action_object")
    for table in ("node_feature_to_index", "edge_feature_to_index"):
        holes[table] = {k: v for i, (k, v) in enumerate(own[table].items())
                        if (isinstance(k, str) and k in keep) or i % 3}
    mds = {"per_domain": own, "union_unseen": holes,
           "structural": build_structural_metadata(space, kp, ka)}
    mds.update({m: build_lifted_metadata(space, kp, ka, m) for m in LIFTED_MODES})
    # The planning columns (ploi/relaxed_plan.py), appended to a featurization:
    # the full GADAR representation, its variants, and GABAR with them.
    from ploi import relaxed_plan as rp
    add = {"rp": rp.add_rp_columns, "gr": rp.add_gr_columns, "gp": rp.add_gp_columns}
    for base, columns in (("joint_chain_settle", ("rp", "gr")), ("joint_chain_settle", ("rp", "gr", "gp")),
                          ("per_domain", ("rp", "gr", "gp")), ("union_unseen", ("rp", "gr", "gp"))):
        # The columns are appended in place. A lifted table is a StructuralMap,
        # which a plain copy breaks, so that one is built again.
        md = (build_lifted_metadata(space, kp, ka, base) if base in LIFTED_MODES else
              dict(mds[base], node_feature_to_index=dict(mds[base]["node_feature_to_index"]),
                   edge_feature_to_index=dict(mds[base]["edge_feature_to_index"])))
        for c in columns:
            add[c](md)
        mds["+".join((base,) + columns)] = md
    mds["joint_chain_settle+rp+gr edges only"] = dict(mds["joint_chain_settle+rp+gr"], rp_edges_only=True)
    return mds


def differing_arrays(reference, table, graph, nodes):
    """Names of what differs between a reference graph and a fast one."""
    names = sorted(set(reference) ^ set(graph))
    for k in set(reference) & set(graph):
        a, b = reference[k], graph[k]
        if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
            names.append(k)
    if dict(nodes.items()) != table or len(nodes) != len(table):
        names.append("node table")
    return names


def compare(make_env, label, n_problems, n_steps, seed, kp=3, ka=6, builder_class=None):
    """Prints one line; returns the number of differences."""
    from ploi.datautils_ltp import state_to_graph_wrapper
    from ploi.fast_actions import install
    from ploi.fast_graph import GraphBuilder
    builder_class = builder_class or GraphBuilder
    ref, fast = make_env(), make_env()
    install(fast)
    from ploi.relaxed_plan import register_env, state_info
    register_env(ref)
    space = ref.action_space._action_predicate_to_operators
    n_states = n_graphs = 0
    bad, unreadable = [], None
    for p in range(min(n_problems, len(ref.problems))):
        ref.fix_problem_index(p)
        fast.fix_problem_index(p)
        state, _ = ref.reset()
        fast.reset()
        rng, history, visited = random.Random(seed + p), [state], []
        for k in range(n_steps):
            want = list(ref.action_space.all_ground_literals(state))
            got = fast.action_space.all_ground_literals(state)
            n_states += 1
            if len(got) != len(set(got)) or set(got) != set(want):
                bad.append(f"problem {p} step {k}: applicable actions differ: "
                           f"{sorted(set(got) ^ set(want), key=repr)[:4]}")
            visited.append((state, want))
            if not want:
                break
            if k % 7 == 6:
                state = rng.choice(history)
                ref.unwrapped.set_state(state)
                fast.unwrapped.set_state(state)
                continue
            action = rng.choice(sorted(want, key=repr))
            a, b = ref.step(action), fast.step(action)
            if a[0] != b[0] or a[2] != b[2]:
                bad.append(f"problem {p} step {k}: next state differs after {action}")
            state = a[0]
            history.append(state)
        mds = featurizations(space, [s for s, _ in visited], kp, ka)
        try:
            state_info(visited[0][0], visited[0][0].goal, space)
        except Exception as e:      # e.g. a negative precondition: pyperplan reads STRIPS only
            unreadable = f"{type(e).__name__}: {str(e)[:80]}"
            mds = {n: md for n, md in mds.items() if not (md.get('relaxed_plan'))}
        for name, md in mds.items():
            builder = builder_class(visited[0][0].objects, visited[0][0].goal, space, md)
            for k, (s, groundings) in enumerate(visited):
                want, _, table = state_to_graph_wrapper(
                    s, space, groundings, None, None, md, None, None, s.goal)
                wrong = differing_arrays(want, table, *builder.build(s, groundings))
                n_graphs += 1
                if wrong:
                    bad.append(f"problem {p} step {k} {name}: {wrong}")
    print(f"{'ok  ' if not bad else 'DIFF'} {label}: {n_states} states, {n_graphs} graphs, "
          f"{len(bad)} differences", flush=True)
    if unreadable:
        print(f"     NOT compared here: the relaxed-plan columns, pyperplan cannot read the domain ({unreadable})")
    for line in bad[:5]:
        print("     " + line)
    return len(bad)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", action="append", help="pddlgym name (repeatable); default: the suite")
    ap.add_argument("--domain-file")
    ap.add_argument("--problem-dir")
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--problems", type=int, default=2)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.disable(logging.INFO)
    if os.environ.get("PYTHONHASHSEED") != "0":     # ploi/relaxed_plan.py requires it
        os.execve(sys.executable, [sys.executable] + sys.argv, dict(os.environ, PYTHONHASHSEED="0"))

    if args.domain_file:
        from pddlgym.core import PDDLEnv
        jobs = [(args.domain_file, lambda: PDDLEnv(
            args.domain_file, args.problem_dir, operators_as_actions=True,
            dynamic_action_space=True))]
    else:
        import pddlgym
        suffix = "Test" if args.split == "test" else ""
        jobs = [(n, lambda n=n: pddlgym.make(f"PDDLEnv{n}{suffix}-v0"))
                for n in args.domain or SUITE]
    total = sum(compare(make, label, args.problems, args.steps, args.seed)
                for label, make in jobs)
    print("PASSED" if not total else f"FAILED: {total} differences")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
