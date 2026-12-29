"""The IPC 2023 learning-track domains under names of their own (C1 evaluation).

    ipc2023_blocksworld, ipc2023_childsnack, ipc2023_ferry, ipc2023_floortile,
    ipc2023_miconic, ipc2023_rovers, ipc2023_satellite, ipc2023_sokoban,
    ipc2023_spanner, ipc2023_transport

Use them like any other domain: `domains: ipc2023_ferry`, `test_domains:
ipc2023_ferry@easy,ipc2023_ferry@medium,ipc2023_ferry@hard`. The splits are
train ('' suffix), val_id, val_ood, easy, medium and hard.

Importing this module registers them with gym; the pddlgym fork is not touched.
The PDDL lives in data/ipc2023 (not in git; GABAR_IPC2023_DIR overrides) and is
written by tools/install_ipc2023.py.

Not to be confused with `<d>_ipc23` (tools/install_ext_domains.py): those are
extra TRAINING domains whose Val-OOD comes from testing/easy, so a model trained
on them must not be tested on the benchmark.
"""
import functools
import glob
import inspect
import json
import os

DOMAINS = ("blocksworld", "childsnack", "ferry", "floortile", "miconic",
           "rovers", "satellite", "sokoban", "spanner", "transport")
PREFIX = "ipc2023_"
# env-name suffix (ploi.test_utils.SPLIT_ENV_SUFFIX) -> folder suffix
SPLITS = {"": "", "ValId": "_val_id", "ValOod": "_val_ood",
          "Easy": "_test_easy", "Medium": "_test_medium", "Hard": "_test_hard"}


def data_dir():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.environ.get("GABAR_IPC2023_DIR") or os.path.join(root, "data", "ipc2023")


@functools.lru_cache(maxsize=None)
def _reference_steps(path):
    with open(path) as f:
        return json.load(f)


def reference_steps(problem_file):
    """Length of the best plan published with the benchmark for a test problem,
    or None. Used only to size the step limit (--max-plan-factor)."""
    path = os.path.join(data_dir(), "reference_steps.json")
    if not os.path.exists(path):
        return None
    return _reference_steps(path).get("/".join(problem_file.split("/")[-2:]))


class LazyProblem:
    """A problem file that is parsed when something other than its name is asked
    for. pddlgym parses every problem of a folder on every make(), and the
    batched evaluator copies them all per problem: up to 13 MB each here."""

    def __init__(self, problem_fname, parse):
        self.problem_fname = problem_fname
        self._parse = parse

    def __getattr__(self, name):        # only called for what is not set above
        if name.startswith("__") or "_parse" not in self.__dict__:
            raise AttributeError(name)
        if "_parsed" not in self.__dict__:
            self.__dict__["_parsed"] = self._parse()
        return getattr(self.__dict__["_parsed"], name)


def make_env(domain_file, problem_dir):
    from pddlgym.core import PDDLEnv, PDDLDomainParser, PDDLProblemParser
    if not os.path.exists(domain_file) or not os.path.isdir(problem_dir):
        raise FileNotFoundError(f"{problem_dir} is not installed: run "
                                "python tools/install_ipc2023.py")

    class Env(PDDLEnv):
        @staticmethod
        def load_pddl(domain_file, problem_dir, operators_as_actions=False):
            d = PDDLDomainParser(domain_file, expect_action_preds=(not operators_as_actions),
                                 operators_as_actions=operators_as_actions)
            return d, [LazyProblem(f, functools.partial(
                PDDLProblemParser, f, d.domain_name, d.types, d.predicates, d.actions, d.constants))
                for f in sorted(glob.glob(os.path.join(problem_dir, "*.pddl")))]

    try:                                # a pddlgym with another parser signature
        inspect.signature(PDDLProblemParser).bind(*range(6))
    except TypeError:
        Env = PDDLEnv
    return Env(domain_file, problem_dir, operators_as_actions=True, dynamic_action_space=True)


def register():
    from gym.envs.registration import register as gym_register
    for d in DOMAINS:
        name = PREFIX + d
        for suffix, folder in SPLITS.items():
            gym_register(id=f"PDDLEnv{name.capitalize()}{suffix}-v0", entry_point=make_env,
                         kwargs={"domain_file": os.path.join(data_dir(), name + ".pddl"),
                                 "problem_dir": os.path.join(data_dir(), name + folder)})


register()
