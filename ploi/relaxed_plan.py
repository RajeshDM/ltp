"""Delete-relaxation information for a pddlgym state, domain-agnostic (C1).

FF's relaxed plan (Hoffmann & Nebel 2001) via pyperplan: per problem the task
is grounded once; per state, a forward hAdd pass and a backward relaxed-plan
extraction give
  - helpful(state): the APPLICABLE ground actions in the relaxed plan
    (FF's helpful actions), as pddlgym-style keys (name, args...);
  - goal_distance(state): the hAdd distance of every unsatisfied goal atom.
Message passing on lifted graphs cannot compute hAdd/hMax (GOOSE Thm 4.3), so
this is information the network cannot derive from the graph itself.
"""
import hashlib
import logging
import os
import re

_TASKS = {}
_LAST = {}      # problem -> its previous fast call's state and problem file
_FAST = {}      # GABAR_FAST_RELAXED=1: ploi/fast_relaxed.py, same results
LAST_ENABLES = set()   # one-step goal-regression actions of the last relaxed_info call


def _key(name, args):
    return (str(name).lower(),) + tuple(str(a).split(":")[0].lower() for a in args)


def _parse_name(s):
    parts = s.strip("()").split()
    return tuple(p.lower() for p in parts)


def task_for(domain_file, problem_file):
    """Grounded pyperplan task + hFF heuristic for one problem (cached)."""
    k = (domain_file, problem_file)
    if k not in _TASKS:
        from pyperplan import grounding
        from pyperplan.heuristics.relaxation import hFFHeuristic
        problem = _parsed(domain_file, problem_file)
        # keep statics: the state we pass in carries them, and dropping them
        # from the fact set is harmless either way
        task = grounding.ground(problem, remove_statics_from_initial_state=False,
                                remove_irrelevant_operators=True)
        adders = {}
        for op in task.operators:
            for f in op.add_effects:
                adders.setdefault(f, []).append(op)
        _TASKS[k] = (task, hFFHeuristic(task), {op.name: op for op in task.operators}, adders)
    return _TASKS[k]


def _parsed(domain_file, problem_file):
    from pyperplan.pddl.parser import Parser
    logging.getLogger("pyperplan").setLevel(logging.WARNING)
    parser = Parser(*_sanitized(domain_file, problem_file))
    return parser.parse_problem(parser.parse_domain())


_SANITIZED_DIR = os.path.join(os.path.dirname(__file__), "..", "cache", "results",
                              "pyperplan_sanitized")


def _sanitized(domain_file, problem_file):
    """pyperplan reserves the type name 'object' (its root type); a domain
    that DECLARES a type called object (gripper_ipcc) crashes its parser.
    Rename that declared type in private copies; other domains pass through."""
    dom = open(domain_file).read()
    types = re.search(r"\(:types([^)]*)\)", dom, re.I)
    toks = types.group(1).lower().split() if types else []
    # declared = appears as a type name, not as the parent after '-'
    if not any(t == "object" and (i == 0 or toks[i - 1] != "-")
               for i, t in enumerate(toks)):
        return domain_file, problem_file
    os.makedirs(_SANITIZED_DIR, exist_ok=True)
    fix = lambda t: re.sub(r"-\s+object\b", "- obj_t", re.sub(
        r"\(:types([^)]*)\)", lambda m: "(:types" + re.sub(r"\bobject\b", "obj_t", m.group(1)) + ")", t, flags=re.I),
        flags=re.I)
    out = []
    for path, text in ((domain_file, dom), (problem_file, open(problem_file).read())):
        tag = hashlib.sha1(os.path.abspath(path).encode()).hexdigest()[:12]
        dst = os.path.join(_SANITIZED_DIR, f"{tag}_{os.path.basename(path)}")
        if not os.path.exists(dst):
            tmp = f"{dst}.tmp{os.getpid()}"
            with open(tmp, "w") as f:
                f.write(fix(text))
            os.replace(tmp, dst)
        out.append(dst)
    return tuple(out)


class _Node:
    def __init__(self, state):
        self.state = state


def relaxed_info(domain_file, problem_file, literals):
    """-> (helpful keys, {goal key: hAdd distance}, hFF value) for a state given
    as pddlgym literals. Unreachable goals get distance inf."""
    if os.environ.get("GABAR_FAST_RELAXED", "") == "1":
        from ploi import fast_relaxed
        k = (domain_file, problem_file)
        if k not in _FAST:
            _FAST[k] = fast_relaxed.load(_parsed(*k))
        helpful, dist, hval, enables = _FAST[k].info(literals, _key)
        LAST_ENABLES.clear(); LAST_ENABLES.update(enables)
        return helpful, dist, hval
    task, h, ops, adders = task_for(domain_file, problem_file)
    facts = frozenset("(" + " ".join(_key(l.predicate.name, l.variables)) + ")"
                      for l in literals) & task.facts
    value = h.calc_h_with_plan(_Node(facts))
    plan = value[1] if isinstance(value, tuple) else None
    hval = value[0] if isinstance(value, tuple) else value
    helpful = set()
    if plan:
        for name in plan:
            op = ops.get(name)
            if op is not None and op.preconditions <= facts:
                helpful.add(_parse_name(name))
    dist = {}
    for g in task.goals:
        if g not in facts:
            dist[_parse_name(g)] = h.facts[g].distance
    # One step of grounded goal regression: facts that are the ONLY missing
    # precondition of some achiever of an open goal; the applicable actions
    # adding such a fact 'enable' that goal next step.
    wanted = set()
    for g in task.goals:
        if g in facts:
            continue
        for op in adders.get(g, ()):
            missing = op.preconditions - facts
            if len(missing) == 1:
                wanted |= missing
    enables = set()
    if wanted:
        for f in wanted:
            for op in adders.get(f, ()):
                if op.preconditions <= facts:
                    enables.add(_parse_name(op.name))
    LAST_ENABLES.clear(); LAST_ENABLES.update(enables)
    return helpful, dist, hval


def grounding_key(grounding):
    """pddlgym ground action Literal -> key comparable with helpful()."""
    return _key(grounding.predicate.name, grounding.variables)


# ---------------------------------------------------------------------------
# Graph featurization (--relaxed-plan, any featurization: per_domain / union /
# structural / lifted). Columns are APPENDED to whatever metadata the
# featurization built, so every rung gets the same information.
ENABLED = False
NODE_COLUMNS = ("rp_schema_helpful", "rp_gd_1", "rp_gd_2", "rp_gd_3_4", "rp_gd_5_8",
                "rp_gd_9_16", "rp_gd_17plus", "rp_gd_inf")


def goal_bucket(d):
    """hAdd distance of an unsatisfied goal atom -> its column (log-spaced)."""
    if d == float("inf"):
        return "rp_gd_inf"
    for hi, col in ((1, "rp_gd_1"), (2, "rp_gd_2"), (4, "rp_gd_3_4"), (8, "rp_gd_5_8"), (16, "rp_gd_9_16")):
        if d <= hi:
            return col
    return "rp_gd_17plus"
EDGE_COLUMNS = ("rp_helpful",)
CACHE_TAG = "_rp"
# --goal-regression (2026-12-09): one-step grounded goal regression, same
# encoding as helpful actions (schema bit + per-slot edge bit).
GR_ENABLED = False
GR_NODE_COLUMNS = ("gr_schema_enables",)
GR_EDGE_COLUMNS = ("gr_enables",)
GR_CACHE_TAG = "_gr"


# --goal-protect (2026-12-11): per-slot edge bit on the applicable groundings
# whose delete effects include a goal atom that is TRUE now - "this action undoes
# an achieved goal". Computed from the operators alone (no pyperplan).
GP_ENABLED = False
GP_EDGE_COLUMNS = ("gp_deletes_goal",)
GP_CACHE_TAG = "_gp"


def add_gp_columns(md):
    for cls in GP_EDGE_COLUMNS:
        if cls not in md["edge_feature_to_index"]:
            md["edge_feature_to_index"][cls] = md["num_edge_features"]
            md["num_edge_features"] += 1
    md["goal_protect"] = True
    return md


def add_gr_columns(md):
    for cls in GR_NODE_COLUMNS:
        if cls not in md["node_feature_to_index"]:
            md["node_feature_to_index"][cls] = md["num_node_features"]
            md["num_node_features"] += 1
    for cls in GR_EDGE_COLUMNS:
        if cls not in md["edge_feature_to_index"]:
            md["edge_feature_to_index"][cls] = md["num_edge_features"]
            md["num_edge_features"] += 1
    md["goal_regression"] = True
    return md


def add_rp_columns(md):
    """Append the relaxed-plan columns to a graph_metadata dict, in place and
    idempotently; returns md."""
    for cls in NODE_COLUMNS:
        if cls not in md["node_feature_to_index"]:
            md["node_feature_to_index"][cls] = md["num_node_features"]
            md["num_node_features"] += 1
    for cls in EDGE_COLUMNS:
        if cls not in md["edge_feature_to_index"]:
            md["edge_feature_to_index"][cls] = md["num_edge_features"]
            md["num_edge_features"] += 1
    md["relaxed_plan"] = True
    return md


_DOMAIN_FILES = {}


def _space_key(action_space):
    return frozenset(str(getattr(a, "name", a)).lower() for a in action_space)


def register_env(env):
    """Remember which domain file an action space came from (called where
    environments are created); the featurizer only sees the action space."""
    u = getattr(env, "unwrapped", env)
    space = u.action_space._action_predicate_to_operators
    _DOMAIN_FILES[_space_key(space)] = u._domain_file


def domain_file_for(action_space):
    f = _DOMAIN_FILES.get(_space_key(action_space))
    if f is None:
        raise RuntimeError("relaxed_plan: no domain file registered for action space "
                           f"{sorted(_space_key(action_space))[:6]}... (register_env missing)")
    return f


_PFILES = {}
_PROBLEM_DIR = os.path.join(os.path.dirname(__file__), "..", "cache", "results",
                            "pyperplan_problems")


def _problem_file_for(domain_file, state, goal, static_preds):
    """A PDDL problem file for `state` (objects, current facts, goal): pyperplan
    reads files, and cached training states carry no problem path. Keyed by
    objects + goal + static facts, which fix the grounded task."""
    dom = open(domain_file).read()
    dname = re.search(r"\(domain\s+([^\s)]+)", dom, re.I).group(1)
    typed = re.search(r"\(:types", dom, re.I) is not None
    renames_object = typed and re.search(
        r"\(:types[^)]*(^|\s)object(\s|$)", dom, re.I | re.S) is not None
    objs = sorted(state.objects, key=str)
    gl = sorted(getattr(goal, "literals", [goal]), key=repr)
    statics = sorted(repr(l) for l in state.literals if l.predicate.name in static_preds)
    key = hashlib.sha1(repr((os.path.abspath(domain_file), [str(o) for o in objs],
                             [repr(g) for g in gl], statics)).encode()).hexdigest()[:16]
    path = os.path.join(_PROBLEM_DIR, f"{key}.pddl")
    if not os.path.exists(path):
        os.makedirs(_PROBLEM_DIR, exist_ok=True)

        def atom(l):
            return "(" + " ".join(_key(l.predicate.name, l.variables)) + ")"

        def obj(o):
            name = str(o).split(":")[0].lower()
            t = str(getattr(o, "var_type", "") or "")
            if not typed or t in ("", "default", "None"):
                return name
            if renames_object and t.lower() == "object":
                t = "object"   # _sanitized renames declared 'object' in both files
            return f"{name} - {t.lower()}"

        text = (f"(define (problem p{key}) (:domain {dname})\n"
                f"(:objects {' '.join(obj(o) for o in objs)})\n"
                f"(:init {' '.join(atom(l) for l in sorted(state.literals, key=repr))})\n"
                f"(:goal (and {' '.join(atom(g) for g in gl)})))\n")
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    return path


def state_info(state, goal, action_space):
    """(helpful ground-action keys, {goal key: hAdd distance}) for a pddlgym
    state - the featurizer's entry point."""
    if os.environ.get("PYTHONHASHSEED") != "0":
        # pyperplan breaks hAdd ties in set/dict order, which follows the
        # per-process string hash: without a fixed seed the relaxed plan (and
        # so the graph) differs between the training and the test process.
        raise RuntimeError("--relaxed-plan needs PYTHONHASHSEED=0 in the "
                           "environment (deterministic relaxed plans)")
    from ploi.structural import op_literals
    dfile = domain_file_for(action_space)
    fast = os.environ.get("GABAR_FAST_RELAXED", "") == "1"
    # The batched evaluator interleaves problems, hence one entry per problem.
    # The entry holds both objects, so their ids cannot be reused.
    problem = (dfile, id(state.objects), id(goal))
    last = _LAST.get(problem)
    if fast and last and last[1] is state.objects and last[2] is goal and not any(
            l.predicate.name in last[3] or l.predicate.name not in last[4]
            for l in state.literals ^ last[0]):
        # No static fact differs from the problem's previous state.
        _LAST[problem] = (state.literals,) + last[1:]
        helpful, dist, _ = relaxed_info(dfile, last[5], state.literals)
        return helpful, dist, set(LAST_ENABLES)
    effect_preds = {l.predicate.name for op in action_space.values()
                    for l in op_literals(op.effects)}
    static_preds = {l.predicate.name for l in state.literals} - effect_preds
    _mk = (dfile, frozenset(map(str, state.objects)), repr(goal),
           frozenset(repr(l) for l in state.literals if l.predicate.name in static_preds))
    pfile = _PFILES.get(_mk)
    if pfile is None:
        pfile = _PFILES[_mk] = _problem_file_for(dfile, state, goal, static_preds)
    if fast:
        _LAST[problem] = (state.literals, state.objects, goal, static_preds, effect_preds, pfile)
    helpful, dist, _ = relaxed_info(dfile, pfile, state.literals)
    return helpful, dist, set(LAST_ENABLES)
