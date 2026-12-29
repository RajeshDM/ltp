#!/usr/bin/env python3
"""Recorded rollouts that every later version of the code must reproduce (C1, C2).

    python tools/golden_rollouts.py check                     # tests/golden/rollouts/*
    python tools/golden_rollouts.py check --files tests/golden/rollouts/ferry.json.xz
    python tools/golden_rollouts.py record --domain Rovers_ipcc --out <dir> --repo <old checkout>
    python tools/golden_rollouts.py record --domain-file d/domain.pddl --problem-dir d/easy --out <dir>

Everything between two network calls is deterministic, so for a fixed action
sequence it must not change when the code does. A recording holds, per domain,
the PDDL text and 20 action sequences (half random, half following FF's
relaxed plan so that goals are reached), and for every state on them:

  - all its facts, the reward and whether the goal is reached,
  - all applicable actions,
  - the relaxed-plan information (helpful actions, goal distances, enabling
    actions), where pyperplan can read the domain,
  - a hash of every graph array for GABAR's and GADAR's features.

`record` calls only the reference code (pddlgym, _state_to_graph_ltp,
pyperplan) of the checkout given by --repo. The recordings in the repo come
from commit a39fc06, the last one before the rollout speedups. Do NOT record
again to make a failing check pass: a difference is a change in what trained
models see. Record anew only for a new domain, from the oldest code that
supports it.

`check` replays every sequence once per arm - the reference and each GABAR_FAST_*
switch, alone and together - and then revisits the states in shuffled order,
each as an equal set that iterates in another order: that is what the
incremental code could get wrong. pyperplan itself may answer another order
with another, equally good relaxed plan (Newspapers: 7 of 780); then the
switches must equal pyperplan on that same set, and a note counts the states. Exit 1 on any difference.

The PDDL is inside the file, so one recording checks any pddlgym (stock or the
project's fork). FF's relaxed plan breaks ties in Python's string-hash order;
under another hash algorithm (Python before 3.11) the relaxed plans and the
graphs with +rp columns are reported as NOT compared, everything else still is.
To cover them there, record on that machine with --repo <checkout of a39fc06>.
"""
import argparse
import contextlib
import glob
import hashlib
import io
import json
import logging
import lzma
import multiprocessing
import os
import random
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLDEN = os.path.join(HERE, "tests", "golden", "rollouts")
FEATURES = ["per_domain", "joint_chain", "joint_chain_settle+rp+gr", "joint_chain_settle+rp+gr+gp"]
SWITCHES = ["GABAR_FAST_ACTIONS", "GABAR_FAST_GRAPH", "GABAR_FAST_RELAXED"]
ARMS = {"reference": [], "actions": SWITCHES[:1], "graph": SWITCHES[1:2],
        "relaxed": SWITCHES[2:], "all": SWITCHES}


def hashing():
    return f"{sys.hash_info.algorithm}/{os.environ.get('PYTHONHASHSEED')}"


def make_env(domain_text, problem_text):
    from pddlgym.core import PDDLEnv
    d = tempfile.mkdtemp(prefix="golden_")
    os.mkdir(os.path.join(d, "p"))
    for name, text in (("domain.pddl", domain_text), ("p/p.pddl", problem_text)):
        with open(os.path.join(d, name), "w") as f:
            f.write(text)
    env = PDDLEnv(os.path.join(d, "domain.pddl"), os.path.join(d, "p"),
                  operators_as_actions=True, dynamic_action_space=True)
    env.fix_problem_index(0)
    return env


def metadata(features, space, states):
    base, *columns = features.split("+")
    if base == "per_domain":
        from ploi.datautils_ltp import _create_graph_structure_ltp
        out = _create_graph_structure_ltp(
            [[states], None, None, space],
            args=types.SimpleNamespace(cheating_input=False, model_version=0))
        md = next(x for x in (out if isinstance(out, tuple) else [out]) if isinstance(x, dict))
    else:
        from ploi.lifted_layer import build_lifted_metadata
        arity = max(l.predicate.arity for s in states for l in s.literals | set(goals(s)))
        md = build_lifted_metadata(space, max(arity, 2), max(len(op.params) for op in space.values()), base)
    if columns:
        from ploi import relaxed_plan as rp
        for c in columns:
            {"rp": rp.add_rp_columns, "gr": rp.add_gr_columns, "gp": rp.add_gp_columns}[c](md)
    return md


def goals(state):
    return getattr(state.goal, "literals", [state.goal])


def facts(literals):
    return sorted(str(l) for l in literals)


def relaxed(state, space):
    """The relaxed-plan information as plain sorted lists."""
    from ploi import relaxed_plan as rp
    helpful, distance, enables = rp.state_info(state, state.goal, space)
    return [sorted(map(" ".join, helpful)),
            sorted((" ".join(k), "inf" if v == float("inf") else v) for k, v in distance.items()),
            sorted(map(" ".join, enables))]


def relaxed_works(env, state, space):
    try:
        from ploi import relaxed_plan as rp
        rp.register_env(env)
        rp.state_info(state, state.goal, space)
        return None
    except Exception as e:      # pyperplan reads STRIPS with types, nothing more
        return f"{type(e).__name__}: {str(e)[:80]}"


def graph_hash(graph):
    h = hashlib.sha1()
    for k in sorted(graph):
        a = graph[k]
        h.update(f"{k} {a.dtype} {a.shape} ".encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


def reference_graph(state, space, actions, md):
    from ploi.datautils_ltp import state_to_graph_wrapper
    return state_to_graph_wrapper(state, space, actions, None, None, md, None, None, state.goal)[0]


# ── record ──────────────────────────────────────────────────────────────────

def record_sequence(domain_text, problem_text, seed, follow_plan, steps):
    env = make_env(domain_text, problem_text)
    space = env.action_space._action_predicate_to_operators
    state, _ = env.reset()
    no_relaxed = relaxed_works(env, state, space)
    rng = random.Random(seed)
    states, applicable, taken, outcomes, plans = [state], [], [], [], []
    while True:
        actions = sorted(env.action_space.all_ground_literals(state), key=repr)
        applicable.append(actions)
        plans.append(None if no_relaxed else relaxed(state, space))
        if len(taken) == steps or not actions or (outcomes and outcomes[-1][1]):
            break
        choice = actions
        if follow_plan and not no_relaxed and rng.random() < 0.85:
            from ploi.relaxed_plan import grounding_key
            helpful = set(plans[-1][0])
            choice = [a for a in actions if " ".join(grounding_key(a)) in helpful] or actions
        action = rng.choice(choice)
        state, reward, done, _ = env.step(action)
        taken.append(str(action))
        outcomes.append([float(reward), bool(done)])
        states.append(state)
    graphs = {}
    for f in FEATURES:
        if no_relaxed and "+rp" in f:
            continue
        md = metadata(f, space, states)
        graphs[f] = [graph_hash(reference_graph(s, space, a, md)) for s, a in zip(states, applicable)]
    return {"states": [facts(s.literals) for s in states], "objects": facts(states[0].objects),
            "goal": facts(goals(states[0])), "actions": taken, "outcomes": outcomes,
            "applicable": [facts(a) for a in applicable], "relaxed": plans, "graphs": graphs}, no_relaxed


def pack(sequence, table):
    """Facts and actions as indices into one table: the lists stay complete
    and the file stays small."""
    index = {t: i for i, t in enumerate(table)}
    def put(t):
        if t not in index:
            index[t] = len(table)
            table.append(t)
        return index[t]
    for k in ("states", "applicable"):
        sequence[k] = [[put(t) for t in row] for row in sequence[k]]
    return sequence


def problem_files(args):
    """10 problems (fewer if there are fewer), spread over sizes up to the cap."""
    if args.domain:
        import pddlgym
        env = pddlgym.make(f"PDDLEnv{args.domain}{'' if args.split == 'train' else 'Test'}-v0").unwrapped
        domain_file, files = env._domain_file, [p.problem_fname for p in env.problems]
    else:
        domain_file, files = args.domain_file, glob.glob(os.path.join(args.problem_dir, "*.pddl"))
    files = sorted(files, key=lambda f: (os.path.getsize(f), f))
    small = [f for f in files if os.path.getsize(f) <= args.max_bytes] or files[:1]
    n = min(len(small), args.sequences // 2)
    return domain_file, [small[round(i * (len(small) - 1) / max(n - 1, 1))] for i in range(n)]


def record(args):
    domain_file, files = problem_files(args)
    domain_text = open(domain_file).read()
    commit = subprocess.run(["git", "-C", args.repo, "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    out = {"recorded_with": commit, "hashing": hashing(), "domain": domain_text, "problems": {},
           "table": [], "sequences": []}
    for i in range(args.sequences):
        path = files[i % len(files)]
        name = os.path.basename(path)
        out["problems"][name] = open(path).read()
        sequence, no_relaxed = record_sequence(domain_text, out["problems"][name], args.seed + i,
                                               i >= args.sequences // 2, args.steps)
        out["sequences"].append(dict(pack(sequence, out["table"]), problem=name))
        out["no_relaxed"] = no_relaxed
    label = args.name or args.domain or os.path.basename(os.path.dirname(os.path.abspath(domain_file)))
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, label + ".json.xz")
    with lzma.open(path, "wt") as f:
        json.dump(out, f)
    n = sum(len(s["states"]) for s in out["sequences"])
    solved = sum(bool(s["outcomes"] and s["outcomes"][-1][1]) for s in out["sequences"])
    print(f"recorded {label}: {len(out['sequences'])} sequences, {n} states, {solved} reach the goal, "
          f"{sum(len(a) for s in out['sequences'] for a in s['applicable'])} applicable actions, "
          f"{os.path.getsize(path) // 1024} KB" + (f"; no relaxed plan ({no_relaxed})" if no_relaxed else ""))


# ── check ───────────────────────────────────────────────────────────────────

def without_fast_relaxed(compute):
    before, os.environ["GABAR_FAST_RELAXED"] = os.environ["GABAR_FAST_RELAXED"], ""
    try:
        return compute()
    finally:
        os.environ["GABAR_FAST_RELAXED"] = before


def replay(golden, sequence, switches, same_hashing, differ, note):
    """Replays one sequence with `switches` on; calls differ(what) per
    difference and note(what) where the reference depends on set order."""
    for s in SWITCHES:
        os.environ[s] = "1" if s in switches else ""
    env = make_env(golden["domain"], golden["problems"][sequence["problem"]])
    space = env.action_space._action_predicate_to_operators
    if "GABAR_FAST_ACTIONS" in switches:
        from ploi.fast_actions import install
        install(env)
    row = lambda key, k: sorted(golden["table"][i] for i in sequence[key][k])
    state, _ = env.reset()
    states, applicable = [state], []
    if facts(state.objects) != sequence["objects"] or facts(goals(state)) != sequence["goal"]:
        differ("objects or goal")
    for k in range(len(sequence["states"])):
        if facts(state.literals) != row("states", k):
            return differ(f"state {k}")
        actions = list(env.action_space.all_ground_literals(state))
        applicable.append(actions)
        if facts(actions) != row("applicable", k):
            return differ(f"applicable actions in state {k}")
        if k == len(sequence["actions"]):
            break
        action = next(a for a in actions if str(a) == sequence["actions"][k])
        state, reward, done, _ = env.step(action)
        if [float(reward), bool(done)] != sequence["outcomes"][k]:
            differ(f"reward / goal reached after action {k}")
        states.append(state)

    # Forwards, then in a shuffled order: the incremental code keeps the
    # previous state, and an executor that reverts jumps between states.
    order = list(range(len(states)))
    again = order[:]
    rng = random.Random(0)
    rng.shuffle(again)
    # Equal states can iterate in different orders: the second visit gets the
    # same facts in a set built in another order.
    visits = [(k, states[k]) for k in order]
    for k in again:
        literals = list(states[k].literals)
        rng.shuffle(literals)
        visits.append((k, states[k].with_literals(frozenset(literals))))
    once = visits[:len(order)]
    if "GABAR_FAST_ACTIONS" in switches:
        for k, state in visits[len(order):]:
            if facts(env.action_space.all_ground_literals(state)) != row("applicable", k):
                differ(f"applicable actions on revisiting state {k}")
    if same_hashing and sequence["relaxed"][0] is not None:
        from ploi import relaxed_plan as rp
        rp.register_env(env)
        for visit, (k, state) in enumerate(visits if "GABAR_FAST_RELAXED" in switches else once):
            plan = relaxed(state, space)
            if json.loads(json.dumps(plan)) != sequence["relaxed"][k]:
                if visit >= len(once) and plan == without_fast_relaxed(lambda: relaxed(state, space)):
                    note(k)
                else:
                    differ(f"relaxed plan in state {k}")
    for features, hashes in sequence["graphs"].items():
        if "+rp" in features and not same_hashing:
            continue
        md = metadata(features, space, states)
        builder = None
        if "GABAR_FAST_GRAPH" in switches:
            from ploi.fast_graph import GraphBuilder
            builder = GraphBuilder(states[0].objects, states[0].goal, space, md)
        for visit, (k, state) in enumerate(visits if builder else once):
            graph = (builder.build(state, applicable[k])[0] if builder
                     else reference_graph(state, space, applicable[k], md))
            if graph_hash(graph) != hashes[k]:
                if "+rp" in features and visit >= len(once) and graph_hash(graph) == without_fast_relaxed(
                        lambda: graph_hash(reference_graph(state, space, applicable[k], md))):
                    note(k)
                    continue
                differ(f"graph ({features}) of state {k}")


def check_file(path, arms):
    """Prints a line per arm; returns the number of differences."""
    with lzma.open(path, "rt") as f:
        golden = json.load(f)
    label = os.path.basename(path).split(".")[0]
    same_hashing = golden["hashing"] == hashing()
    n = sum(len(s["states"]) for s in golden["sequences"])
    total = 0
    for arm in arms:
        found, ordered = [], set()
        for i, sequence in enumerate(golden["sequences"]):
            replay(golden, sequence, ARMS[arm], same_hashing,
                   lambda what, i=i: found.append(f"sequence {i} ({sequence['problem']}): {what}"),
                   lambda k, i=i: ordered.add((i, k)))
        total += len(found)
        print(f"{'ok  ' if not found else 'DIFF'} {label:<23}{arm:<10} {len(golden['sequences'])} sequences, "
              f"{n} states" + (f", {len(found)} differences" if found else ""), flush=True)
        for line in found[:4]:
            print("       " + line)
        if ordered:
            print(f"     note: in {len(ordered)} states pyperplan's relaxed plan depends on the set order")
    if not same_hashing:
        print(f"     NOT compared: relaxed plans and graphs with +rp columns (recorded under {golden['hashing']}, this is {hashing()})")
    if golden.get("no_relaxed"):
        print(f"     no relaxed plan in the recording ({golden['no_relaxed']})")
    return total


def check_job(job):
    """check_file for one arm in a worker process: (differences, its report)."""
    report = io.StringIO()
    with contextlib.redirect_stdout(report):
        total = check_file(*job)
    return total, report.getvalue()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("record")
    r.add_argument("--domain", help="pddlgym name, e.g. Rovers_ipcc")
    r.add_argument("--split", default="train", choices=["train", "test"])
    r.add_argument("--domain-file")
    r.add_argument("--problem-dir")
    r.add_argument("--name", help="file name; default: the domain's")
    r.add_argument("--out", required=True)
    r.add_argument("--repo", default=HERE, help="checkout whose ploi/ is recorded")
    r.add_argument("--sequences", type=int, default=20)
    r.add_argument("--steps", type=int, default=25)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--max-bytes", type=int, default=6000, help="skip larger problem files")
    c = sub.add_parser("check")
    c.add_argument("--files", nargs="*", default=None)
    c.add_argument("--arms", default=",".join(ARMS))
    c.add_argument("--repo", default=HERE, help="checkout to check")
    c.add_argument("--jobs", type=int, default=min(8, len(os.sched_getaffinity(0))))
    args = ap.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.execve(sys.executable, [sys.executable] + sys.argv, dict(os.environ, PYTHONHASHSEED="0"))
    args.repo = os.path.abspath(args.repo)
    sys.path[:] = [args.repo] + [p for p in sys.path if os.path.abspath(p or ".") != HERE]
    logging.disable(logging.INFO)
    if args.command == "record":
        return record(args)
    files = args.files or sorted(glob.glob(os.path.join(GOLDEN, "*.json.xz")))
    if not files:
        sys.exit(f"no recordings in {GOLDEN}")
    total = 0
    jobs = [(f, [arm]) for f in files for arm in args.arms.split(",")]
    with multiprocessing.Pool(args.jobs, maxtasksperchild=1) as pool:
        for differences, report in pool.imap(check_job, jobs):
            print(report, end="", flush=True)
            total += differences
    print("PASSED" if not total else f"FAILED: {total} differences")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
