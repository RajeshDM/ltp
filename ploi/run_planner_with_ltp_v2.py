import pddlgym

import os
import torch
import random
seed = 10
import numpy as np
import warnings
import time
import argparse
from ploi.planning import FD 
from icecream import ic
import tempfile
import ploi.constants as constants
from ploi.datautils_ltp import state_to_graph_wrapper
from ploi import ipc2023     # registers the ipc2023_* domains
from ploi.fast_actions import TooManyActions
from ploi.parallel_rollout import (RolloutWorkerPool,
                                   compact_beam,
                                   configured_workers)
from ploi.datautils_ltp import (
    graph_dataset_to_pyg_dataset,
)
from torch_geometric.loader import DataLoader as pyg_dataloader
from torch_geometric.data import Batch
from dataclasses import dataclass
from typing import List, Dict, Optional, Any
import numpy as np
import pddlgym
import tempfile
import time
from tqdm import tqdm
from ploi.test_utils import (
    PlannerConfig, PlannerType, PlanningResult, PlannerMetrics,
    LearnedSearchStrat,
    compute_metrics,
    validate_strips_plan,
    learned_planner_types,
    baselines
)
import copy
from ploi.run_planner_with_ltp_v1 import (
    _create_planner,
)
import sys
import json
from io import StringIO
from functools import wraps

if not sys.warnoptions:
    import warnings
    warnings.simplefilter("ignore")

from ploi.baselines.exp_1.plan import _plan as exp_1_learned_planner
from ploi.baselines.exp_2.train import _plan_exp_2 as exp_2_learned_planner
from ploi.baselines.exp_3.plan import _plan_exp_3 as exp_3_learned_planner
import pymimir as mm

# New class to add
class StateMonitor:
    def __init__(self):
        self.visited_states = set()
        self._first = None

    def _state_to_hashable(self, state):
        # What differs from the first state seen: as unique as the state, but
        # without its static facts. Whole states cost tens of GB on long
        # rollouts (Rovers, IPC 2023: 231,000 facts, 3,400 steps).
        if self._first is None:
            self._first = frozenset(state.literals)
        return self._first ^ state.literals

    def has_visited(self, state) -> bool:
        return self._state_to_hashable(state) in self.visited_states
        
    def add_state(self, state):
        state_hash = self._state_to_hashable(state)
        self.visited_states.add(state_hash)

    def remove_state(self, state):
        """
        Remove a state from visited set (when backtracking)
        """
        state_hash = self._state_to_hashable(state)
        if state_hash in self.visited_states:
            self.visited_states.remove(state_hash)

@dataclass
class ModelMetrics:
    """Data class to store metrics for a single model run"""
    number_impossible_actions: int
    correct_plan_lengths_system: int
    time_taken_system: float
    plan_success_rate : float
    total_plan_successes: float

def silence_prints(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        # Store the original stdout
        original_stdout = sys.stdout
        # Redirect stdout to a null stream
        sys.stdout = StringIO()
        try:
            result = func(*args, **kwargs)
            return result
        finally:
            # Restore stdout
            sys.stdout = original_stdout
    return wrapper

def silence_all_output(func):
    """
    Decorator that suppresses ALL output including C/C++ prints
    by redirecting file descriptors
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        # Get file descriptors for stdout and stderr
        stdout_fd = sys.stdout.fileno()
        stderr_fd = sys.stderr.fileno()
        
        # Save copies of the file descriptors
        saved_stdout_fd = os.dup(stdout_fd)
        saved_stderr_fd = os.dup(stderr_fd)
        
        try:
            # Open null device
            devnull_fd = os.open(os.devnull, os.O_WRONLY)
            
            # Replace file descriptors with null device
            os.dup2(devnull_fd, stdout_fd)
            os.dup2(devnull_fd, stderr_fd)
            
            result = func(*args, **kwargs)
            return result
            
        finally:
            # Restore original file descriptors
            os.dup2(saved_stdout_fd, stdout_fd)
            os.dup2(saved_stderr_fd, stderr_fd)
            
            # Clean up
            os.close(saved_stdout_fd)
            os.close(saved_stderr_fd)
            os.close(devnull_fd)
            
    return wrapper

def run_non_opt_planner(env,state,action_space,timeout,planner):
    try:
        #plan, time_taken = planner(env.domain, state, action_space, timeout=timeout)
        #plan, time_taken = planner(env.domain, state, timeout=timeout)
        start_time = time.time()
        plan = planner(env.domain, state, timeout=timeout)
        time_taken = time.time() - start_time
        return plan, time_taken
    except Exception as e:
        print("\t\tPlanning failed with error: {}".format(e), flush=True)
        return None,None

def run_opt_planner(env,state,action_space,timeout,train_planner):
    try:
        opt_start_time = time.time()
        opt_plan = train_planner(env.domain, state, timeout=timeout)
        opt_time_taken = time.time() - opt_start_time
        return opt_plan, opt_time_taken
    except Exception as e:
        print("\t\tPlanning failed with error: {}".format(e), flush=True)
        return None,None

def compare_actions(action1,action2):
    if action1.predicate != action2.predicate:
        return False
    if len(action1.variables) != len(action2.variables):
        return False
    for obj1,obj2 in zip(action1.variables,action2.variables):
        if obj1 != obj2:
            return False
    return True

def _create_planner(planner_name):
    if planner_name == "fd-lama-first":
        return FD(alias_flag="--alias lama-first")
    if planner_name == "fd-opt-lmcut":
        return FD(alias_flag="--alias seq-opt-lmcut")
    raise ValueError(f"Uncrecognized planner name {planner_name}")

# State for GABAR_CHECK_PARALLEL_BEAM=1: caches the previous state's graph and
# v2 results so consecutive rollout states can be batched together through
# beam_search_parallel and compared per-graph against their v2 outputs.
# Exercises real mixed-size (and mixed-arity) batches, not just duplicates.
_beam_check = {"n": 0, "mismatches": 0, "g": None, "res": None, "model_id": None,
               "allowed": None}

def _compare_beam_results(v2_results, par_results, tag):
    """Compare beam_search_v2 output against one batch entry of beam_search_parallel."""
    if len(v2_results) != len(par_results):
        print(f"[parallel-beam-check] {tag}: beam count differs "
              f"(v2={len(v2_results)}, parallel={len(par_results)})")
        return False
    ok = True
    for rank, ((s2, b2), (sp, bp)) in enumerate(zip(v2_results, par_results)):
        seq2 = [int(t) for t in b2]
        seqp = [int(t) for t in bp]
        score_close = abs(float(s2) - float(sp)) <= 1e-4
        if seq2 != seqp or not score_close:
            note = " (equal scores - tie reorder, likely benign)" \
                if score_close and seq2 != seqp else ""
            print(f"[parallel-beam-check] {tag}: rank {rank} differs: "
                  f"v2=({float(s2):.6f}, {seq2}) "
                  f"parallel=({float(sp):.6f}, {seqp}){note}")
            ok = False
            break
    return ok

def _check_parallel_beam(model, g_inp, v2_results, device):
    if _beam_check["model_id"] != id(model):
        _beam_check.update(g=None, res=None, model_id=id(model), allowed=None)
    if _beam_check["g"] is not None:
        _beam_check["n"] += 1
        tag = f"pair {_beam_check['n']}"
        # Constrained decoding: the pair needs both states' allowed maps.
        _saved = getattr(model, "_decode_allowed_batch", None)
        if _saved is not None:
            model._decode_allowed_batch = [_beam_check["allowed"],
                                           getattr(model, "_decode_allowed", None)]
        try:
            model_input = convert_graph_to_model_input_v2(
                [_beam_check["g"], g_inp], device)
            with torch.inference_mode():
                par_results = model.forward_with_parallel_beam_search(model_input)
            ok = _compare_beam_results(_beam_check["res"], par_results[0], f"{tag} prev-state") \
                 and _compare_beam_results(v2_results, par_results[1], f"{tag} curr-state")
        except Exception as e:
            print(f"[parallel-beam-check] {tag}: parallel decode raised: {type(e).__name__}: {e}")
            ok = False
        finally:
            model._decode_allowed_batch = _saved
        if not ok:
            _beam_check["mismatches"] += 1
        if _beam_check["n"] % 100 == 0:
            print(f"[parallel-beam-check] {_beam_check['n']} pairs checked, "
                  f"{_beam_check['mismatches']} mismatches")
    _beam_check["g"] = g_inp
    _beam_check["res"] = v2_results
    _beam_check["allowed"] = getattr(model, "_decode_allowed", None)

# Score tracing (GABAR_TRACE_SCORES=<path>): writes one JSON line per model
# call with every candidate's (score, token sequence), keyed by
# (epoch, problem, step). Compare two runs with compare_score_traces.py.
# Temporary verification apparatus for the batched-eval migration.
_score_trace = {"file": None, "epoch": None, "problem": None, "step": 0}

def _goal_progress(st, done, epoch, domain):
    """GABAR_GOAL_PROGRESS=<path> (opt-in, analysis only): per problem, the
    most goal atoms true at once along the rollout and at its end, so a
    failure can be told apart from a near miss. One JSON line per finished
    problem; appended, so rollout workers can share the file."""
    path = os.environ.get("GABAR_GOAL_PROGRESS", "")
    if not path:
        return
    state = st["state"]
    goal = state.goal
    lits = set(getattr(goal, 'literals', [goal]))
    sat = sum(1 for g in lits if g in state.literals)
    gp = st.setdefault("_gp", {"max": 0, "max_step": 0})
    if sat > gp["max"]:
        gp["max"], gp["max_step"] = sat, st["step"]
    if not done:
        return
    r = st["result"]
    rec = {"domain": str(domain), "epoch": epoch, "problem": int(r.problem_idx),
           "fname": st.get("fname"), "success": bool(r.success),
           "steps": len(r.plan), "n_goal": len(lits), "max_sat": gp["max"],
           "max_step": gp["max_step"], "final_sat": sat,
           "repeated": int(r.repeated_states),
           "seconds": round(st.get("seconds", 0.0), 2), "max_plan": st.get("max_plan"),
           "stopped_by": r.stopped_by}
    # GABAR_ROLLOUT_DUMP=1 (analysis only): also every executed action with
    # the rank of the proposal taken (-1 = random revisit fallback) and the
    # number of valid proposals, recorded by _greedy_step_single.
    if os.environ.get("GABAR_ROLLOUT_DUMP", "") == "1":
        rec["trace"] = st.get("_rollout", [])
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _trace_scores(epoch, problem_idx, step_idx, results):
    path = os.environ.get("GABAR_TRACE_SCORES", "")
    if not path:
        return
    if _score_trace["file"] is None:
        _score_trace["file"] = open(path, "w")
    entry = {"epoch": epoch, "problem": int(problem_idx), "step": int(step_idx),
             "candidates": [[round(float(s), 6), [int(t) for t in seq]]
                            for s, seq in results]}
    _score_trace["file"].write(json.dumps(entry) + "\n")
    _score_trace["file"].flush()

def decode_beam_results(results, node_to_objects, action_space):
    """Turn one graph's sorted beam results into ranked pddlgym Literals.
    Shared by the sequential path and the batched harness."""
    all_actions = [k for k, v in action_space.items()]
    num_actions = len(all_actions)
    num_non_action_nodes = len(node_to_objects) - (num_actions)

    action_param_list = []
    for action_data in results:
        action_idx = int(action_data[1][0])
        number_parameters = len(action_data[1]) - 1
        decoded_action = node_to_objects[action_idx+num_non_action_nodes]
        decoded_action_parameters = []
        for i in range(number_parameters):
            obj_idx = int(action_data[1][i+1])
            obj = node_to_objects[obj_idx]
            decoded_action_parameters.append(obj)

        new_action = pddlgym.structs.Literal(decoded_action,decoded_action_parameters)
        action_param_list.append(new_action)

    return action_param_list

def build_grounding_prefix_map(groundings, all_actions, node_to_objects):
    """(schema, objects so far) -> object nodes legal in the NEXT slot.

    Built from the applicable groundings the graph already carries, so it
    encodes exactly "this action exists in this state" -- no type reasoning,
    no domain knowledge, nothing that would not transfer. Token conventions
    match decode_beam_results: a schema is its index into all_actions, an
    object is its graph node index.
    """
    schema_index = {a: i for i, a in enumerate(all_actions)}
    # Only objects are looked up; GraphBuilder's NodeTable has that index
    # ready, the reference dict has to be inverted, facts included.
    node_of = getattr(node_to_objects, "object_index", None)
    if node_of is None:
        node_of = {v: k for k, v in node_to_objects.items()}

    # What an action contributes is the same in every state of a problem, so
    # GraphBuilder's table keeps it.
    steps = getattr(node_to_objects, "decode_steps", {})
    if steps.setdefault("actions", list(all_actions)) != list(all_actions):
        steps = {}

    allowed = {}
    for grounding in groundings:
        contributes = steps.get(grounding)
        if contributes is None:
            schema = schema_index.get(grounding.predicate)
            nodes = [node_of.get(o) for o in grounding.variables]
            contributes = steps[grounding] = () if (
                schema is None or
                None in nodes  # object missing from the graph: cannot constrain on it
            ) else [((schema, tuple(nodes[:slot])), node) for slot, node in enumerate(nodes)]
        for key, node in contributes:
            if key in allowed:
                allowed[key].add(node)
            else:
                allowed[key] = {node}
    return allowed


# The rollout speedups, each behind its own switch so their effects can be
# measured separately (tools/profile_rollout.py). All are exact: same actions,
# states and relaxed plans, byte-identical graphs (tools/golden_rollouts.py,
# tools/check_fast_rollout.py).
#   GABAR_FAST_ACTIONS=1  applicable actions and next states from an index of
#                         the state's facts, updated per step, instead of
#                         pddlgym's one-off grounding + filter (fast_actions.py)
#   GABAR_FAST_GRAPH=1    incremental graph construction (fast_graph.py)
#   GABAR_FAST_RELAXED=1  FF's relaxed plan, for --relaxed-plan models only
#                         (fast_relaxed.py; read in relaxed_plan.py)
def _fast(name):
    return os.environ.get(name, "") == "1"


def _prepare_env(env):
    """Install the action engine on a problem's env if it is switched on.
    Call once per env, before its first grounding."""
    if _fast("GABAR_FAST_ACTIONS"):
        from ploi.fast_actions import install
        # GABAR_MAX_ACTIONS=N: give a problem up when a state has more
        # applicable actions (IPC 2023 Childsnack hard: 47 million).
        install(env, max_actions=int(os.environ.get("GABAR_MAX_ACTIONS", 0)) or None)
    return env


def _graph_builder(state, action_space, graph_metadata):
    """This problem's GraphBuilder, or None for the reference construction."""
    if not _fast("GABAR_FAST_GRAPH"):
        return None
    from ploi.fast_graph import GraphBuilder
    return GraphBuilder(state.objects, state.goal, action_space, graph_metadata)


def convert_state_and_run_model(model, state, action_space , device, groundings,
                                graph_metadata,cheating_input=None, builder=None):
    if builder is not None:
        g_inp, node_to_objects = builder.build(state, groundings)
    else:
        g_inp , _, node_to_objects = state_to_graph_wrapper(state,action_space,groundings,
                                                    prev_actions=None,prev_state=None,
                                                    graph_metadata=graph_metadata,
                                                    curr_action=None,objects=None,goal_state=state.goal,
                                                    cheating_input=cheating_input)

    all_actions = [k for k, v in action_space.items()]
    num_actions =len(all_actions)
    num_non_action_nodes = len(node_to_objects) - (num_actions) 
                                    
    # GABAR_CONSTRAINED_DECODE=1: restrict each parameter slot to objects some
    # applicable grounding puts there (see build_grounding_prefix_map). Every
    # proposal is then applicable by construction, so the model's task reduces
    # from constructing actions to ranking legal ones. Test-time only.
    if os.environ.get("GABAR_CONSTRAINED_DECODE", "") == "1":
        # beam_search_v2 reads _decode_allowed; the batched decoder reads
        # _decode_allowed_batch (one map per graph). Both are set, so
        # GABAR_USE_PARALLEL_DECODER and GABAR_CHECK_PARALLEL_BEAM compare
        # the two constrained decoders with each other.
        model._decode_allowed = build_grounding_prefix_map(
            groundings, all_actions, node_to_objects)
        model._decode_allowed_batch = [model._decode_allowed]
    else:
        model._decode_allowed = None
        model._decode_allowed_batch = None

    model_input = convert_graph_to_model_input_v2([g_inp],device)
    # Old version:
    #with torch.no_grad() :
    with torch.inference_mode() :
        #results = model(model_input, beam_search=True)
        #results = model.forward_with_parallel_beam_search(model_input, beam_search=True)
        #results = results[0]
        # Old (single-graph) decoder call:
        #results = model.forward_beam_decode(model_input)
        # GABAR_USE_PARALLEL_DECODER=1 routes even single-state calls through
        # the batched decoder (A/B test of beam_search_parallel; don't combine
        # with GABAR_CHECK_PARALLEL_BEAM, which assumes v2 results here)
        if os.environ.get("GABAR_USE_PARALLEL_DECODER", "") == "1":
            results = model.forward_with_parallel_beam_search(model_input)[0]
        else:
            results = model.forward_beam_decode(model_input)

    # Set GABAR_CHECK_PARALLEL_BEAM=1 to validate beam_search_parallel against
    # beam_search_v2 on real rollout state pairs (Tier 3 groundwork)
    if os.environ.get("GABAR_CHECK_PARALLEL_BEAM", "") == "1":
        _check_parallel_beam(model, g_inp, results, device)

    if os.environ.get("GABAR_TRACE_SCORES", ""):
        _trace_scores(_score_trace["epoch"], _score_trace["problem"],
                      _score_trace["step"], results)
        _score_trace["step"] += 1

    #print (results)
    # Old inline decode loop moved verbatim into decode_beam_results (shared
    # with the batched harness)
    return decode_beam_results(results, node_to_objects, action_space)

def convert_graph_to_model_input_v1(g_inp, device):
    nfeat = torch.from_numpy(g_inp["nodes"]).float().to(device)
    efeat = torch.from_numpy(g_inp["edges"]).float().to(device)
    u     = torch.from_numpy(g_inp["globals"]).float().to(device)
    senders = torch.from_numpy(g_inp["senders"]).long().to(device)
    receivers = torch.from_numpy(g_inp["receivers"]).long().to(device)
    edge_indices = torch.stack((senders, receivers))
    a_scores = torch.from_numpy(g_inp["action_scores"]).long().to(device)
    ao_scores = torch.from_numpy(g_inp["action_object_scores"]).long().to(device)
    return nfeat, edge_indices, efeat, u, a_scores, ao_scores

def _pad_variable_width_attrs(graphs):
    """Pad action_object_scores to uniform width across graphs so
    Batch.from_data_list can stack them. Training does this via
    _expand_graph_to_max_size_features; this is the test-time equivalent."""
    if not graphs:
        return graphs
    max_width = max(g['action_object_scores'].shape[1] for g in graphs)
    for g in graphs:
        ao = g['action_object_scores']
        if ao.shape[1] < max_width:
            padded = np.zeros((ao.shape[0], max_width), dtype=ao.dtype)
            padded[:, :ao.shape[1]] = ao
            g['action_object_scores'] = padded
    return graphs


def convert_graph_to_model_input_v2(g_inp, device):
    _pad_variable_width_attrs(g_inp)
    hetero_graphs = graph_dataset_to_pyg_dataset(g_inp, batch_wise=False)
    return Batch.from_data_list(hetero_graphs).to(device)

def convert_state_and_run_model_val(model, states, action_space ,
                                     device, groundings, 
                                graph_metadata,cheating_input=None):
    graph_inputs = []
    for state in states :
        g_inp , _, _= state_to_graph_wrapper(state,action_space,groundings,
                                                        prev_actions=None,prev_state=None,
                                                        graph_metadata=graph_metadata,
                                                        curr_action=None,objects=None,goal_state=state.goal,
                                                        cheating_input=cheating_input)
        graph_inputs.append(g_inp)

    model_input = convert_graph_to_model_input_v2(graph_inputs,device)
    # Old version:
    #with torch.no_grad() :
    with torch.inference_mode() :
        results = model(model_input).squeeze(1)
    return results


class PlannerTester:
    def __init__(self, config: PlannerConfig):
        self.config = config
        from ploi.test_utils import split_env_suffix
        _suffix = split_env_suffix(getattr(config, "test_split", "test"))
        self.env = _prepare_env(
            pddlgym.make(f"PDDLEnv{config.domain_name}{_suffix}-v0"))
        from ploi.relaxed_plan import register_env
        register_env(self.env)
        #self.non_optimal_planner_data = {}
        #self.optimal_planner_data = {}
        # Initialize dictionary to store data for all planner types
        self.planner_data = {planner_type: {} for planner_type in self.config.planner_types}
        self.learned_search_strat = config.learned_search_strat

        self.load_planner_data()
        # Revisit-trap fallback sampling. One generator PER PROBLEM, derived
        # from the problem index, not one shared across the run: the
        # sequential path consumes a shared generator problem-by-problem while
        # the batched path consumes it interleaved across active problems, so
        # a shared generator makes the two harnesses take different fallback
        # actions and report different coverage. The fallback picks among
        # already-scored proposals without a model call, so that divergence is
        # invisible to score traces (see tools/parity_matrix.sh).
        self._fallback_seed = 42
        self.opt_planner = _create_planner(config.train_planner_name)
        self.non_opt_planner = _create_planner(config.eval_planner_name)
        self.metrics = {}

    def load_planner_data(self):
        """
        Load data for all planner types specified in config.
        """
        for planner_type in self.config.planner_types:
            filename = self.get_planner_filename(planner_type)
            self.planner_data[planner_type] = self.load_planner_data_from_file(filename)

    def get_planner_filename_old(self, planner_type: PlannerType) -> str:
        """
        Generate filename for storing planner data based on domain and planner type.
        Args:
            planner_type: Type of the planner
        Returns:
            str: Full path to the planner data file
        """
        domain_name = self.config.domain_name
        base_dir = "cache/results/planner_data"
        
        # Create base directory if it doesn't exist
        os.makedirs(base_dir, exist_ok=True)

        if planner_type == PlannerType.LEARNED_MODEL:
            # Generate filename based on domain name
            #filename = f"{base_dir}/{domain_name}_"#learned_model.json"
            #return filename
            param_strs = []
            filename = ""
            for k,v in sorted(self.config.model_hyperparameters.items()):
                if isinstance(v, float):
                    # Format floating point numbers nicely
                    param_str = f"{k}{v:.0e}" if v < 0.01 else f"{k}{v}"
                else:
                    if k == 'g_node' : 
                        if v is True :
                            continue
                    param_str = f"{k}{v}"
                param_strs.append(param_str)
            
            if param_strs:
                filename += "_" + "_".join(param_strs)
            
            # Clean up any characters that might cause issues
            #folder_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in folder_name)
            filename = f"{base_dir}/{domain_name}_{filename}.json"
            return filename 
        
        # Generate filename based on planner type
        filename = f"{base_dir}/{domain_name}_{planner_type.name.lower()}.json"
        return filename

    def get_planner_filename(self, planner_type: PlannerType ) -> str:
        """
        Generate filename for storing planner data based on domain and planner type.
        
        Args:
            planner_type: Type of the planner
            ignore_defaults: Dictionary of param_name: default_value pairs to ignore when at default
            
        Returns:
            str: Full path to the planner data file
        """
        # Default to empty dict if None
        
        domain_name = self.config.domain_name
        base_dir = "cache/results/planner_data"
        
        # Create base directory if it doesn't exist
        os.makedirs(base_dir, exist_ok=True)

        ignore_defaults =self.config.ignore_defaults
        
        if planner_type in learned_planner_types :# == PlannerType.LEARNED_MODEL:
            # Generate filename based on model hyperparameters
            param_strs = []
            
            for k, v in sorted(self.config.model_hyperparameters.items()):
                # Skip if this parameter is at its default value
                if k in ignore_defaults and v == ignore_defaults[k]:
                    continue
                    
                # Format the parameter value
                if isinstance(v, float):
                    # Format floating point numbers nicely
                    param_str = f"{k}{v:.0e}" if v < 0.01 else f"{k}{v}"
                else:
                    param_str = f"{k}{v}"
                    
                param_strs.append(param_str)

            training_param_part = "_" + "_".join(param_strs) if param_strs else ""
            testing_param_strs = []
            
            for k, v in sorted(self.config.testing_hyperparameters.items()):
                testing_param_strs.append(f'{v}')

            testing_param_part = "_".join(testing_param_strs) if testing_param_strs else "" + "_"
            
            #filename = f"{base_dir}/{domain_name}{param_part}.json"
            filename = f"{base_dir}/{testing_param_part}{training_param_part}.json"
            
            return filename
        
        # Generate filename based on planner type for non-learned models
        filename = f"{base_dir}/{domain_name}_{planner_type.name.lower()}.json"
        return filename

    def load_planner_data_from_file(self, filename: str) -> Dict:
        """
        Load planner data from a JSON file if it exists.
        Args:
            filename: Path to the JSON file
        Returns:
            dict: Loaded data or empty dict if file doesn't exist
        """
        if os.path.exists(filename):
            with open(filename, "r") as f:
                return json.load(f)
        else :
            return {}

    def save_planner_data(self):
        """
        Save data for all planner types to their respective files.
        """
        for planner_type in self.config.planner_types:
            filename = self.get_planner_filename(planner_type )
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(filename), exist_ok=True)

            # Save data to file
            with open(filename, "w") as f:
                json.dump(self.planner_data[planner_type], f, indent=4)

    '''
    def save_planner_data_old(self):
        opt_filename, non_opt_filename = self.get_planner_filename_old()

        if PlannerType.NON_OPTIMAL in self.config.planner_types:
            with open(non_opt_filename, "w") as f:
                json.dump(self.non_optimal_planner_data, f)
            
        if PlannerType.OPTIMAL in self.config.planner_types:
            with open(opt_filename, "w") as f:
                json.dump(self.optimal_planner_data, f)

    def get_planner_filename_old(self) :
        domain_name = self.config.domain_name
        base_dir = "cache/results/planner_data"
        non_opt_filename = f"{base_dir}/" + domain_name + "_non_opt.json" 
        opt_filename = f"{base_dir}/" + domain_name + "_opt.json"

        return opt_filename, non_opt_filename

    def load_planner_data_from_file_old(self, filename)  :
        if os.path.exists(filename):
            with open(filename, "r") as f:
                return json.load(f)
        else :
            return {}

    def load_planner_data_old(self)  :
        opt_filename, non_opt_filename = self.get_planner_filename_old() 

        if PlannerType.NON_OPTIMAL in self.config.planner_types:
            self.non_optimal_planner_data = self.load_planner_data_from_file(non_opt_filename)

        if PlannerType.OPTIMAL in self.config.planner_types:
            self.optimal_planner_data = self.load_planner_data_from_file(opt_filename)
    '''

    def _is_valid_action(self, action, groundings) -> bool:
        for grounded_action in groundings:
            if (action.predicate == grounded_action.predicate and
                all(v1 == v2 for v1, v2 in zip(action.variables, grounded_action.variables))):
                return True
        return False

    @staticmethod
    def _make_grounding_set(groundings):
        """Precompute a hashable set of groundings for O(1) validity checks."""
        return {(g.predicate, tuple(g.variables)) for g in groundings}

    @staticmethod
    def _is_valid_action_fast(action, grounding_set) -> bool:
        return (action.predicate, tuple(action.variables)) in grounding_set

    def _run_learned_model(self, problem_idx: int, action_space: Any, model_epoch: Any, 
                        graph_metadata: Any, use_monitor: bool = False):
                        #strategy : LearnedSearchStrat= LearnedSearchStrat.GREEDY) -> PlanningResult:
        result = PlanningResult()
        result.problem_idx = problem_idx
        start_time = time.time()
        monitor = StateMonitor() if use_monitor else None
        model, epoch = model_epoch[0], model_epoch[1]
        
        # Initialize state
        self.env.fix_problem_index(problem_idx)
        state, _ = self.env.reset()
        groundings = list(self.env.action_space.all_ground_literals(state, reground=True))
        fname = self.env.problems[problem_idx].problem_fname
        fname = "/".join(fname.split("/")[-2:]) 
        fname = fname + "_" + str(epoch)

        planner_data = self.planner_data[PlannerType.LEARNED_MODEL]

        if fname in planner_data and False:
            result.success = True
            result.plan_length, result.time_taken = planner_data[fname]
            return result

        if monitor:
            monitor.add_state(state)

        # Context for GABAR_TRACE_SCORES (score-level verification)
        _score_trace["epoch"] = epoch
        _score_trace["problem"] = problem_idx
        _score_trace["step"] = 0

        # CURRENLY SINGLE SEARCH TYPE ALLOWED - CAN EXTEND TO ALL LATER IF NEEDED
        strategy = self.config.learned_search_strat[0]
        # Choose strategy based on input
        if strategy == LearnedSearchStrat.GREEDY:
            return self._run_greedy_search(state, model, action_space, graph_metadata, monitor, 
                                           result, start_time, fname, planner_data)
        elif strategy == LearnedSearchStrat.DFS:
            # DFS Prune Factor
            dfs_width_prune_factor = 2
            return self._run_iterative_deepening_search(state, model, action_space, graph_metadata, monitor, 
                                           result, start_time, fname, planner_data,
                                           max_depth=self.config.max_plan_length ,
                                           prune_factor=dfs_width_prune_factor)
        elif strategy == LearnedSearchStrat.BFS:
            # Placeholder for your DFS implementation
            # return self._run_dfs_search(state, model, action_space, graph_metadata, monitor, result, start_time, fname)
            raise NotImplementedError("BFS strategy not implemented yet")
        elif strategy == LearnedSearchStrat.MCTS:
            # Placeholder for your DFS implementation
            # return self._run_dfs_search(state, model, action_space, graph_metadata, monitor, result, start_time, fname)
            raise NotImplementedError("BFS strategy not implemented yet")
        else:
            raise ValueError(f"Unknown search strategy: {strategy}")

    def _find_goal_achieving_action(self, state, groundings):
        """DIAGNOSTIC (GABAR_ORACLE_ACHIEVE=1): an applicable grounding whose
        execution directly satisfies an unsatisfied goal literal, else None.
        Upper-bounds what any terminal-achievement trigger (e.g. goal-binding
        edges) could recover with the current model doing everything else."""
        goal = state.goal
        goal_lits = set(getattr(goal, 'literals', [goal]))
        unsat = [g for g in goal_lits if g not in state.literals]
        if not unsat:
            return None
        for g in groundings:
            next_state = self.env.step(g)[0]
            self.env.set_state(state)
            if any(l in next_state.literals for l in unsat):
                return g
        return None

    def _fallback_rng_for(self, problem_idx):
        """Fallback sampler for one problem's rollout, independent of the
        order in which problems are interleaved."""
        return random.Random(self._fallback_seed + int(problem_idx))

    def _run_greedy_search(self, state, model, action_space, graph_metadata,monitor,
                            result,start_time, fname, planner_data):
        _oracle = os.environ.get("GABAR_ORACLE_ACHIEVE", "")
        fallback_rng = self._fallback_rng_for(result.problem_idx)
        builder = _graph_builder(state, action_space, graph_metadata)
        max_plan = self._max_plan(self.env.problems[result.problem_idx].problem_fname)
        while True:
            groundings = list(self.env.action_space.all_ground_literals(state))
            action_param_list = convert_state_and_run_model(
                model, state, action_space, self.config.device, groundings, graph_metadata,
                builder=builder)

            # Oracle terminal trigger: prepend the goal-achieving action so
            # the normal executor (validity, monitor, goal check) takes it.
            # Diagnostic only - never a reported method. V1 is not meaningful
            # under this flag.
            if _oracle:
                achieving = self._find_goal_achieving_action(state, groundings)
                if achieving is not None:
                    action_param_list = [achieving] + list(action_param_list)

            # GABAR_DEBUG_PROPOSALS=1: print the model's ranked proposals on
            # the first step of each problem - distinguishes "no applicable
            # proposal" failures (instant) from wandering failures.
            # GABAR_DEBUG_PROPOSALS=N (N>1): ALSO print every N steps, to see
            # whether a needed schema (e.g. the deliver-analog) is ever
            # proposed mid-rollout, valid or not.
            _dbg_props = os.environ.get("GABAR_DEBUG_PROPOSALS", "")
            if _dbg_props and (not result.plan or (
                    _dbg_props.isdigit() and int(_dbg_props) > 1
                    and len(result.plan) % int(_dbg_props) == 0)):
                print(f"\n[p{result.problem_idx}] model proposed: "
                      + " | ".join(str(a) for a in action_param_list[:8]))
                print(f"[p{result.problem_idx}] applicable ({len(groundings)}): "
                      + " | ".join(str(g) for g in list(groundings)[:5]))

            # Old version (linear scan over all groundings per candidate):
            #valid_actions = [action for action in action_param_list
            #            if self._is_valid_action(action, groundings)]
            grounding_set = self._make_grounding_set(groundings)
            valid_actions = [action for action in action_param_list
                        if self._is_valid_action_fast(action, grounding_set)]

            # Track top-1 proposal validity: measures zero-shot
            # action-construction independently of plan completion.
            result.steps += 1
            if action_param_list and self._is_valid_action_fast(
                    action_param_list[0], grounding_set):
                result.top1_valid += 1

            # GABAR_DEBUG_TRACE=1: print the goal once and every executed
            # action - distinguishes wandering from looping after step 1.
            _trace = os.environ.get("GABAR_DEBUG_TRACE", "")
            if _trace and not result.plan:
                print(f"\n[p{result.problem_idx}] goal: {state.goal}")

            # If no valid actions at all, exit
            if not valid_actions:
                result.time_taken = time.time() - start_time

                groundings = list(self.env.action_space.all_ground_literals(state))
                return result
                
            # Try each valid action until we find one that doesn't lead to a repeated state
            action_taken = False
            for new_action in valid_actions:
                next_state = self.env.step(new_action)[0]
                
                if monitor and monitor.has_visited(next_state):
                    # Found a repeated state - try next action
                    result.repeated_states += 1
                    # Reset to current state to try next action
                    self.env.set_state(state)
                    continue
                
                # Found a non-repeating state
                if monitor:
                    monitor.add_state(next_state)
                state = next_state
                result.plan.append(new_action)
                action_taken = True
                if _trace:
                    print(f"[p{result.problem_idx}] step {len(result.plan)}: "
                          f"{new_action}")

                if self._check_goal_reached(state):
                    result.success = True
                    result.time_taken = time.time() - start_time
                    result.plan_length = len(result.plan)
                    planner_data[fname] = (result.plan_length, result.time_taken)
                    return result
                    
                break  # Break to get new action predictions for new state
            
            # If all actions led to repeated states, take a RANDOM valid
            # action. Deterministic valid_actions[0] created permanent
            # 2-cycles (observed zero-shot: room3<->room4 for 495 steps once
            # both successors were visited) because the model re-ranks the
            # same candidates in the toggling state. Sampling makes the
            # trapped executor a random walk over the model's valid
            # proposals instead - same protocol for every system.
            if not action_taken and valid_actions:
                new_action = fallback_rng.choice(valid_actions)
                state = self.env.step(new_action)[0]
                if monitor:
                    monitor.add_state(state)
                result.plan.append(new_action)
                if _trace:
                    print(f"[p{result.problem_idx}] step {len(result.plan)}: "
                          f"{new_action} (all-candidates-revisit fallback)")

            # Check if plan is too long
            seconds = time.time() - start_time
            if len(result.plan) > max_plan or 0 < self.config.problem_time_limit < seconds:
                result.stopped_by = "steps" if len(result.plan) > max_plan else "time"
                result.time_taken = seconds
                return result

        return result

    def _max_plan(self, problem_file):
        """Step limit of a problem: --max-plan-factor times the best published
        plan where that is set, else --max-plan-length."""
        factor = self.config.max_plan_factor
        if not factor:
            return self.config.max_plan_length
        reference = ipc2023.reference_steps(problem_file)
        if reference is None:
            raise ValueError(f"--max-plan-factor: no published plan length for {problem_file}")
        return int(np.ceil(factor * reference))

    def _greedy_step_single(self, st, action_param_list, groundings, planner_data, start_time):
        """One greedy-search round for one problem. Mirrors the body of the
        while-loop in _run_greedy_search exactly (same candidate order, same
        monitor/fallback/goal/plan-length logic). Returns True when the
        problem is finished (success or failure)."""
        env, state, monitor, result = st["env"], st["state"], st["monitor"], st["result"]

        grounding_set = self._make_grounding_set(groundings)
        valid_actions = [action for action in action_param_list
                    if self._is_valid_action_fast(action, grounding_set)]

        result.steps += 1
        if action_param_list and self._is_valid_action_fast(
                action_param_list[0], grounding_set):
            result.top1_valid += 1

        if not valid_actions:
            result.stopped_by = "no_valid_action"
            result.time_taken = time.time() - start_time
            return True

        _dump = os.environ.get("GABAR_ROLLOUT_DUMP", "") == "1"
        action_taken = False
        for rank, new_action in enumerate(valid_actions):
            next_state = env.step(new_action)[0]

            if monitor and monitor.has_visited(next_state):
                result.repeated_states += 1
                env.set_state(state)
                continue

            if monitor:
                monitor.add_state(next_state)
            st["state"] = next_state
            result.plan.append(new_action)
            action_taken = True
            if _dump:
                st.setdefault("_rollout", []).append(
                    [str(new_action), rank, len(valid_actions),
                     action_param_list.index(new_action),
                     [str(a) for a in action_param_list[:5]]])

            if self._check_goal_reached(next_state):
                result.success = True
                result.time_taken = time.time() - start_time
                result.plan_length = len(result.plan)
                planner_data[st["fname"]] = (result.plan_length, result.time_taken)
                return True

            break

        if not action_taken and valid_actions:
            new_action = st["fallback_rng"].choice(valid_actions)
            st["state"] = env.step(new_action)[0]
            if monitor:
                monitor.add_state(st["state"])
            result.plan.append(new_action)
            if _dump:
                st.setdefault("_rollout", []).append(
                    [str(new_action), -1, len(valid_actions),
                     action_param_list.index(new_action),
                     [str(a) for a in action_param_list[:5]]])

        if len(result.plan) > st["max_plan"]:
            result.stopped_by = "steps"
            result.time_taken = time.time() - start_time
            return True

        return False

    def _run_learned_model_batch(self, problem_idxs, action_space, model_epoch,
                                 graph_metadata, use_monitor=False):
        """Greedy search over many problems in lockstep: one batched
        encoder+decoder call per round via forward_with_parallel_beam_search.
        Per problem, trajectories match _run_greedy_search exactly when the
        parallel decoder's scores match beam_search_v2 (verify with
        GABAR_TRACE_SCORES + compare_score_traces.py).

        Note: result.time_taken is wall-clock from batch start to that
        problem's finish - not comparable with sequential per-problem times.
        """
        model, epoch = model_epoch[0], model_epoch[1]
        strategy = self.config.learned_search_strat[0]
        if strategy != LearnedSearchStrat.GREEDY:
            raise NotImplementedError("GABAR_BATCH_EVAL currently supports greedy search only")

        planner_data = self.planner_data[PlannerType.LEARNED_MODEL]
        profile_batch = os.environ.get("GABAR_PROFILE_BATCH", "")
        use_cuda = self.config.device and 'cuda' in str(self.config.device)
        start_time = time.time()

        # Each problem needs its own env instance (env.step mutates internal
        # state). Deepcopy from a single template so the PDDL domain file is
        # parsed once (pddlgym.make is the expensive part).
        from ploi.test_utils import split_env_suffix
        _suffix = split_env_suffix(getattr(self.config, "test_split", "test"))
        template_env = pddlgym.make(f"PDDLEnv{self.config.domain_name}{_suffix}-v0")
        from ploi.relaxed_plan import register_env
        register_env(template_env)

        def _fname_for(p):
            fname = template_env.problems[p].problem_fname
            return "/".join(fname.split("/")[-2:]) + "_" + str(epoch)

        def _build_state(p):
            t = time.time()
            env = _prepare_env(copy.deepcopy(template_env))
            env.fix_problem_index(p)
            state, _ = env.reset()
            try:
                list(env.action_space.all_ground_literals(state, reground=True))
            except TooManyActions:
                pass                    # reported when the state is featurized
            result = PlanningResult()
            result.problem_idx = p
            monitor = StateMonitor() if use_monitor else None
            if monitor:
                monitor.add_state(state)
            return {"env": env, "state": state, "monitor": monitor,
                    "max_plan": self._max_plan(env.problems[p].problem_fname),
                    "result": result, "fname": _fname_for(p), "step": 0,
                    "fallback_rng": self._fallback_rng_for(p),
                    "builder": _graph_builder(state, action_space, graph_metadata),
                    "seconds": time.time() - t}

        n_total = len(problem_idxs)
        n_solved = 0
        n_failed = 0
        pbar = tqdm(total=max(self._max_plan(q.problem_fname) for q in (
                        template_env.problems[p] for p in problem_idxs)), desc=f"[batch] 0/{n_total} solved",
                    bar_format="{desc} | step {n}/{total} | {elapsed}<{remaining}")

        t_ground, t_graph, t_convert, t_forward, t_decode = 0., 0., 0., 0., 0.

        # The two per-problem units of work. Defined once and used by BOTH
        # the serial loop and the worker pool, so the parallel path cannot
        # drift from the reference implementation.
        _constrained = os.environ.get("GABAR_CONSTRAINED_DECODE", "") == "1"
        _all_actions = [k for k, v in action_space.items()]

        # --problem-time-limit: what a problem is charged is its own work (env,
        # graph, step) plus an equal share of each batched model call. Problems
        # run interleaved, so the wall clock would charge them for each other.
        time_limit = self.config.problem_time_limit

        def _featurize_one(st):
            t = time.time()
            try:
                groundings = list(
                    st["env"].action_space.all_ground_literals(st["state"]))
            except TooManyActions:
                st["result"].stopped_by = "too_many_actions"
                st["seconds"] += time.time() - t
                _goal_progress(st, True, epoch, self.config.domain_name)
                return None, None       # no graph: the caller drops the problem
            if st["builder"] is not None:
                g_inp, node_to_objects = st["builder"].build(st["state"], groundings)
            else:
                g_inp, _, node_to_objects = state_to_graph_wrapper(
                    st["state"], action_space, groundings,
                    prev_actions=None, prev_state=None,
                    graph_metadata=graph_metadata,
                    curr_action=None, objects=None,
                    goal_state=st["state"].goal, cheating_input=None)
            st["node_to_objects"] = node_to_objects
            if _constrained:
                # Built where node_to_objects exists, so it also works inside
                # the rollout workers; it travels with the graph and is popped
                # before PyG conversion (graph_to_pyg_data converts every key).
                g_inp["_decode_allowed"] = build_grounding_prefix_map(
                    groundings, _all_actions, node_to_objects)
            st["seconds"] += time.time() - t
            return g_inp, groundings

        def _step_one(st, beam_and_seconds, groundings):
            t = time.time()
            beam, model_seconds = beam_and_seconds
            st["step"] += 1
            action_param_list = decode_beam_results(
                beam, st["node_to_objects"], action_space)
            done = self._greedy_step_single(st, action_param_list, groundings,
                                            planner_data, start_time)
            st["seconds"] += time.time() - t + model_seconds
            if not done and time_limit and st["seconds"] > time_limit:
                st["result"].stopped_by, done = "time", True
                st["result"].time_taken = time.time() - start_time
            _goal_progress(st, done, epoch, self.config.domain_name)
            return done

        # GABAR_FEATURIZE_WORKERS=N: featurize and step in N forked workers
        # that own disjoint problems (ploi/parallel_rollout.py). Refused
        # while tracing, because traces are the parity reference and the
        # worker-side step counter is not the parent's.
        pool = None
        _n_workers = configured_workers()
        if _n_workers > 0 and os.environ.get("GABAR_TRACE_SCORES", ""):
            print("[batch] GABAR_FEATURIZE_WORKERS ignored while "
                  "GABAR_TRACE_SCORES is set (traces come from the "
                  "serial path)", flush=True)
            _n_workers = 0

        active, results_by_problem = {}, {}
        if _n_workers > 0:
            # Workers build their own envs; the parent keeps only what it
            # reports on (the problem's filename) and placeholder results,
            # replaced by the authoritative ones at collect_results().
            pool = RolloutWorkerPool(_n_workers, problem_idxs, _build_state,
                                     _featurize_one, _step_one)
            print(f"[batch] {pool.n_workers} rollout workers", flush=True)
            for p in problem_idxs:
                active[p] = {"fname": _fname_for(p)}
                placeholder = PlanningResult()
                placeholder.problem_idx = p
                results_by_problem[p] = placeholder
        else:
            for p in problem_idxs:
                active[p] = _build_state(p)
                results_by_problem[p] = active[p]["result"]
        del template_env

        t_setup = time.time() - start_time

        round_num = 0
        while active:
            round_num += 1
            batch_order = sorted(active.keys())

            t0 = time.time()
            groundings_by_problem = {}
            t1 = time.time()
            t_ground += t1 - t0

            if pool is not None:
                # Grounding happens inside the workers, alongside the build;
                # it lands in the graph-build bucket rather than its own.
                graphs_by_problem = pool.featurize(batch_order)
                graphs = [graphs_by_problem[p] for p in batch_order]
            else:
                graphs = []
                for p in batch_order:
                    g_inp, groundings = _featurize_one(active[p])
                    groundings_by_problem[p] = groundings
                    graphs.append(g_inp)
            for p, g in zip(batch_order, graphs):
                if g is None:
                    n_failed += 1
                    del active[p]
            batch_order = [p for p, g in zip(batch_order, graphs) if g is not None]
            graphs = [g for g in graphs if g is not None]
            if not graphs:
                continue
            t2 = time.time()
            t_graph += t2 - t1

            # One allowed-object map per graph, in batch order; None when the
            # constraint is off, which selects the unconstrained decoder.
            _allowed = [g.pop("_decode_allowed", None) for g in graphs]
            model._decode_allowed_batch = _allowed if _constrained else None
            model_input = convert_graph_to_model_input_v2(graphs, self.config.device)
            t3 = time.time()
            t_convert += t3 - t2

            with torch.inference_mode():
                batch_results = model.forward_with_parallel_beam_search(model_input)
            if use_cuda:
                torch.cuda.synchronize()
            t4 = time.time()
            t_forward += t4 - t3
            share = (t4 - t2) / len(batch_order)

            finished = []
            if pool is not None:
                statuses = pool.step(
                    {p: (compact_beam(batch_results[i]), share)
                     for i, p in enumerate(batch_order)})
                for p in batch_order:
                    is_finished, success, plan_length, time_taken = statuses[p]
                    if not is_finished:
                        continue
                    finished.append(p)
                    # The authoritative PlanningResult lives in the worker
                    # until collect_results(); mirror just what the parent
                    # reports on as it goes.
                    r = results_by_problem[p]
                    r.success, r.plan_length, r.time_taken = (
                        success, plan_length, time_taken)
                    if success:
                        planner_data[active[p]["fname"]] = (plan_length,
                                                            time_taken)
            else:
                for i, p in enumerate(batch_order):
                    st = active[p]
                    if os.environ.get("GABAR_TRACE_SCORES", ""):
                        _trace_scores(epoch, p, st["step"], batch_results[i])
                    if _step_one(st, (batch_results[i], share),
                                 groundings_by_problem[p]):
                        finished.append(p)
            t5 = time.time()
            t_decode += t5 - t4

            for p in finished:
                if results_by_problem[p].success:
                    n_solved += 1
                else:
                    n_failed += 1
                del active[p]

            pbar.n = round_num
            pbar.set_description(
                f"[batch] {n_solved}/{n_total} solved, "
                f"{len(active)} active, {n_failed} failed")
            pbar.refresh()

        pbar.close()
        model._decode_allowed_batch = None
        if pool is not None:
            # Plans, step counts and monitor statistics only exist in the
            # workers; take them before the pool goes away.
            for p, result in pool.collect_results().items():
                results_by_problem[p] = result
            pool.close()
        total_time = time.time() - start_time
        print(f"[batch-eval] done: {n_total} problems, {n_solved} solved, "
              f"{n_failed} failed, {round_num} rounds, {total_time:.1f}s", flush=True)
        if profile_batch:
            t_accounted = t_setup + t_ground + t_graph + t_convert + t_forward + t_decode
            t_overhead = total_time - t_accounted
            print(f"[batch-profile] Time breakdown ({round_num} rounds, {n_total} problems):")
            print(f"  env setup:    {t_setup:7.2f}s ({100*t_setup/total_time:.1f}%)  <- env create + reset + initial grounding")
            print(f"  grounding:    {t_ground:7.2f}s ({100*t_ground/total_time:.1f}%)  <- all_ground_literals per active problem")
            print(f"  graph build:  {t_graph:7.2f}s ({100*t_graph/total_time:.1f}%)  <- state_to_graph_wrapper (numpy loops)")
            print(f"  pyg convert:  {t_convert:7.2f}s ({100*t_convert/total_time:.1f}%)  <- pad + graph_to_pyg_data + Batch.from_data_list")
            print(f"  forward pass: {t_forward:7.2f}s ({100*t_forward/total_time:.1f}%)  <- GNN encoder + parallel decoder" +
                  (" (cuda.synchronize)" if use_cuda else ""))
            print(f"  decode+step:  {t_decode:7.2f}s ({100*t_decode/total_time:.1f}%)  <- decode_beam_results + env.step + goal check")
            print(f"  overhead:     {t_overhead:7.2f}s ({100*t_overhead/total_time:.1f}%)  <- tqdm, bookkeeping, Python loop")
            print(f"  TOTAL:        {total_time:7.2f}s")
        return [results_by_problem[p] for p in problem_idxs]

    def _run_iterative_deepening_search(self, state, model, action_space, graph_metadata, monitor,
                                        result, start_time, fname, planner_data, max_depth, prune_factor=3,
                                        pure_dfs=True):
        """
        Run iterative deepening search with cycle avoidance
        """
        # Initialize the initial state in the monitor
        if monitor:
            monitor.add_state(state)

        min_depth = 1
        if pure_dfs == True :
            min_depth = max_depth
        
        for depth_limit in range(min_depth, max_depth + 1):
            #print(f"Searching with depth limit: {depth_limit}")
            
            # Create a copy of the current state to reset between iterations
            current_state = self.env.get_state()
            
            # Reset result plan for this depth-limited search
            temp_plan = []
            
            # Run depth-limited search
            success = self._depth_limited_dfs( state,model,action_space, graph_metadata, monitor,
                depth_limit,prune_factor, temp_plan, result,current_state
            )
            
            if success:
                # Update the result with the successful plan
                result.plan = temp_plan
                result.success = True
                result.time_taken = time.time() - start_time
                result.plan_length = len(result.plan)
                planner_data[fname] = (result.plan_length, result.time_taken)
                return result
            
            # Reset environment to initial state for next iteration
            self.env.set_state(state)
        
        # If no solution found at any depth
        result.time_taken = time.time() - start_time
        return result

    def _depth_limited_dfs(self, state, model, action_space, graph_metadata, monitor, 
                        depth_limit, prune_factor, current_plan, result, original_state):
        """
        Depth-limited DFS with cycle detection
        """
        # Check if goal is reached
        if self._check_goal_reached(state):
            return True
            
        # If depth limit is reached, return failure
        if depth_limit <= 0:
            result.cutoffs += 1
            return False
        
        # Check if plan is too long
        if len(current_plan) > self.config.max_plan_length:
            return False
        
        # Get and rank actions
        groundings = list(self.env.action_space.all_ground_literals(state))
        action_param_list = convert_state_and_run_model(
            model, state, action_space, self.config.device, groundings, graph_metadata
        )

        # Filter valid actions
        # Old version (linear scan over all groundings per candidate):
        #valid_actions = [action for action in action_param_list
        #                if self._is_valid_action(action, groundings)]
        grounding_set = self._make_grounding_set(groundings)
        valid_actions = [action for action in action_param_list
                        if self._is_valid_action_fast(action, grounding_set)]
        
        # If no valid actions, return failure
        if not valid_actions:
            result.deadends += 1
            return False
        
        # Prune to top actions if needed
        if prune_factor < len(valid_actions):
            valid_actions = valid_actions[:prune_factor]
        
        # Try each valid action in order of neural network ranking
        for new_action in valid_actions:
            result.nodes_expanded += 1
            
            # Apply the action to get the next state
            next_state = self.env.step(new_action)[0]
            
            # Check if this state has been visited before (cycle detection)
            if monitor and monitor.has_visited(next_state):
                # Found a repeated state - try next action
                result.repeated_states += 1
                # Reset to current state to try next action
                self.env.set_state(state)
                continue
            
            # Mark the new state as visited
            if monitor:
                monitor.add_state(next_state)
            
            # Add action to current plan
            current_plan.append(new_action)
            
            # Recursively search from the new state
            if self._depth_limited_dfs(
                next_state,
                model,
                action_space,
                graph_metadata,
                monitor,
                depth_limit - 1,
                prune_factor,
                current_plan,
                result,
                original_state
            ):
                return True
            
            # If search failed, backtrack
            current_plan.pop()  # Remove the last action
            self.env.set_state(state)
            
            if monitor:
                monitor.remove_state(next_state)
        
        # If all actions failed, return failure
        return False

    def _get_successor_states(self,state, applicable_actions):
        return [ (action, self._apply_action(state, action)) for action in applicable_actions ]

    def _apply_action(self,state,action):
        new_state = self.env.step(action)[0] 
        self.env.set_state(state)
        return new_state

    def _run_learned_model_val(self, problem_idx: int, action_space: Any, model_epoch: Any, 
                        graph_metadata: Any, use_monitor: bool = False) -> PlanningResult:

        planner_type = PlannerType.LEARNED_MODEL_VAL
        result = PlanningResult()
        result.problem_idx = problem_idx
        start_time = time.time()
        monitor = StateMonitor() if use_monitor else None
        model, epoch = model_epoch[0], model_epoch[1]
        
        # Initialize state
        self.env.fix_problem_index(problem_idx)
        state, _ = self.env.reset()
        groundings = list(self.env.action_space.all_ground_literals(state, reground=True))
        fname = self.env.problems[problem_idx].problem_fname
        fname = "/".join(fname.split("/")[-2:]) 
        fname = fname + "_" + str(epoch)

        planner_data = self.planner_data[planner_type]

        if fname in planner_data and False:
            result.success = True
            result.plan_length, result.time_taken = planner_data[fname]
            return result 
        
        if monitor:
            monitor.add_state(state)

        while True:
            groundings = list(self.env.action_space.all_ground_literals(state))
            # explore current state (avoid loops by removing already visited successors)
            successor_candidates = [ transition for transition in self._get_successor_states(state, groundings) ]

            #If no successor exists, we are at a dead end - then we return 
            if len(successor_candidates) == 0:
                return result

            if monitor :
                successor_candidates_refined = [ transition for transition in successor_candidates
                                         if not monitor.has_visited(transition[1]) ]

                #If at least one non-visited successor exists, then that list is the possible next states
                if len(successor_candidates_refined) != 0:
                    successor_candidates = successor_candidates_refined[:]

            successor_actions = [ candidate[0] for candidate in successor_candidates ]
            successor_states = [ candidate[1] for candidate in successor_candidates ]
            #collated_input, encoded_states = _to_input(successor_states, goal_denotation, obj_encoding, augment_fn, language, device, logger)
            #output_values, output_solvables = model(collated_input)
            output_values = convert_state_and_run_model_val(model, successor_states,
                                                            action_space,self.config.device,
                                                            groundings, graph_metadata)
            best_successor_index = torch.argmin(output_values)
            state = successor_states[best_successor_index]
            new_action = successor_actions[best_successor_index]
            self.env.step(new_action)

            if monitor :
                monitor.add_state(state)

            result.plan.append(new_action)
            action_taken = True
            
            if self._check_goal_reached(state):
                result.success = True
                result.time_taken = time.time() - start_time
                result.plan_length = len(result.plan)
                planner_data[fname] = (result.plan_length, result.time_taken)
                return result

            # Check if plan is too long
            if len(result.plan) > self.config.max_plan_length:
                result.time_taken = time.time() - start_time
                return result


    def _check_goal_reached(self, state) -> bool:
        # Old version (rebuilds a list of all state literals per goal literal,
        # then does O(n) membership on it):
        #return all(goal in list(state.literals) for goal in state.goal.literals)
        # state.literals is a frozenset - O(1) membership, no copy
        return all(goal in state.literals for goal in state.goal.literals)

    def _run_external_planner(self, env, problem_idx, action_space, timeout, optimal=False):
        result = PlanningResult()
        result.problem_idx = problem_idx
        self.env.fix_problem_index(problem_idx)
        state, _ = self.env.reset()
        fname = env.problems[problem_idx].problem_fname
        fname = "/".join(fname.split("/")[-2:])

        plan_len = -1 
        plan = False

        if not optimal :
            planner_to_send = self.non_opt_planner
            function_to_run = run_non_opt_planner
            planner_data = self.planner_data[PlannerType.NON_OPTIMAL]#self.non_optimal_planner_data
        else :
            planner_to_send = self.opt_planner
            function_to_run = run_opt_planner
            planner_data = self.planner_data[PlannerType.OPTIMAL]#self.optimal_planner_data

        if fname in planner_data:
            plan_len, time_taken = planner_data[fname]
            if plan_len != -1:
                plan = True
        else :
            plan, time_taken = function_to_run(env, state, action_space, timeout,planner_to_send)
            if plan is not None :
                plan_len = len(plan)
            planner_data[fname] = (plan_len,time_taken)

        if plan:
            result.success = True
            result.plan_length = plan_len
        result.time_taken = time_taken
        return result

    @silence_all_output
    def create_baseline_parser(self, domain_file, problem_file):
        parser = mm.PDDLParser(domain_file, problem_file)
        factories = parser.get_pddl_repositories()
        problem = parser.get_problem()
        return problem, factories

    def _run_exp_baseline_3(self, env, problem_idx, model, 
                            plan_function, planner_type,
                            hyperparams):
        result = PlanningResult()
        result.problem_idx = problem_idx

        domain_file, fname, problem_file = self.get_domain_name_fname_from_env(env, problem_idx)
        planner_data = self.planner_data[planner_type]

        fname = fname + "_" + str(hyperparams['aggregation']) + "_" + str(hyperparams['loss_fn'])

        '''
        if fname in planner_data:
            result.plan_length, result.time_taken = planner_data[fname]
            result.success = True
            return result 
        '''

        start_time = time.time()
        solution = plan_function(domain_file, problem_file, model, self.config.device, self.config.max_plan_length)
        time_taken = time.time() - start_time

        if solution is not None:
            planner_data[fname] = (len(solution), time_taken)
            result.success = True
            result.plan_length =len(solution) 

        result.time_taken = time_taken
        return result


    def get_domain_name_fname_from_env(self, env, problem_idx):
        problem_file = env.problems[problem_idx].problem_fname
        domain_file = env.domain.domain_fname
        fname = env.problems[problem_idx].problem_fname
        fname = "/".join(fname.split("/")[-2:])
        return domain_file, fname, problem_file 

    def _run_exp_baseline(self, env, problem_idx, model, plan_function, planner_type):
        result = PlanningResult()
        result.problem_idx = problem_idx

        domain_file, fname, problem_file = self.get_domain_name_fname_from_env(env, problem_idx)
        planner_data = self.planner_data[planner_type]

        if fname in planner_data:
            result.plan_length, result.time_taken = planner_data[fname]
            result.success = True
            return result 

        problem, factories = self.create_baseline_parser(domain_file, problem_file)
        start_time = time.time()
        solution = plan_function(problem, factories, model, self.config.device, self.config.max_plan_length)
        time_taken = time.time() - start_time

        if solution is not None:
            planner_data[fname] = (len(solution), time_taken)
            result.success = True
            result.plan_length =len(solution) 

        result.time_taken = time_taken
        return result

    def test_planners(self, problems_to_solve: Optional[List[int]] = None,
                     models=None, graph_metadata=None) -> Dict[PlannerType, PlannerMetrics]:
        if problems_to_solve is None:
            problems_to_solve = range(min(self.config.num_problems, len(self.env.problems)))
            
        #results = {planner_type: [] for planner_type in self.config.planner_types}
        results = {}
        number_divisions = max(int((max(problems_to_solve)) / self.config.problems_per_division), 1) + 1
        self.failure_dict = {i:[] for i in range(int(number_divisions) )}
        success_until_now_for_learned = 0

        # Set GABAR_PROFILE_EVAL=1 to cProfile the first learned-model problem
        profile_eval = os.environ.get("GABAR_PROFILE_EVAL", "") == "1"
        profile_done = False

        # Set GABAR_BATCH_EVAL=1 to run all learned-model problems in lockstep
        # with one batched model call per round (greedy search only)
        batch_learned_results = None
        if (os.environ.get("GABAR_BATCH_EVAL", "") == "1"
                and models is not None
                and PlannerType.LEARNED_MODEL in self.config.planner_types
                and PlannerType.LEARNED_MODEL in models):
            batch_results_list = self._run_learned_model_batch(
                list(problems_to_solve),
                self.env.action_space._action_predicate_to_operators,
                models[PlannerType.LEARNED_MODEL],
                graph_metadata,
                use_monitor=self.config.enable_state_monitor)
            batch_learned_results = {r.problem_idx: r for r in batch_results_list}

        progress_bar = tqdm(problems_to_solve, disable=(batch_learned_results is not None))

        for problem_idx in progress_bar:
            action_space = self.env.action_space._action_predicate_to_operators
            result = None

            for planner_type in self.config.planner_types:
                if planner_type == PlannerType.LEARNED_MODEL and PlannerType.LEARNED_MODEL in models:
                    if batch_learned_results is not None:
                        result = batch_learned_results[problem_idx]
                    elif profile_eval and not profile_done:
                        import cProfile, pstats
                        profiler = cProfile.Profile()
                        profiler.enable()
                        result = self._run_learned_model(problem_idx, action_space, models[planner_type], graph_metadata, use_monitor=self.config.enable_state_monitor)
                        profiler.disable()
                        profile_done = True
                        print(f"\n=== cProfile: problem {problem_idx} (learned model) ===")
                        stats = pstats.Stats(profiler, stream=sys.stdout)
                        stats.sort_stats('cumulative').print_stats(30)
                        print("=== end cProfile ===\n")
                    else:
                        result = self._run_learned_model(problem_idx, action_space, models[planner_type], graph_metadata, use_monitor=self.config.enable_state_monitor)
                    if result.success :
                        success_until_now_for_learned  += 1
                    #tqdm.set_postfix(success=f"{success_until_now_for_learned}")
                    progress_bar.set_postfix(success=f"{success_until_now_for_learned}")

                if planner_type == PlannerType.LEARNED_MODEL_VAL and PlannerType.LEARNED_MODEL_VAL in models:
                    result = self._run_learned_model_val(problem_idx, action_space, models[planner_type], graph_metadata, use_monitor=self.config.enable_state_monitor)
                
                elif planner_type == PlannerType.EXP_BASELINE and PlannerType.EXP_BASELINE in models:
                    result = self._run_exp_baseline(self.env, problem_idx, models[planner_type][0], exp_1_learned_planner, planner_type)

                elif planner_type == PlannerType.EXP_BASELINE_2 and PlannerType.EXP_BASELINE_2 in models:
                    result = self._run_exp_baseline(self.env, problem_idx, models[planner_type][0], exp_2_learned_planner, planner_type)

                elif planner_type == PlannerType.EXP_BASELINE_2 and PlannerType.EXP_BASELINE_2 in models:
                    result = self._run_exp_baseline(self.env, problem_idx, models[planner_type][0], exp_2_learned_planner, planner_type)

                elif planner_type == PlannerType.EXP_BASELINE_3 and PlannerType.EXP_BASELINE_3 in models:
                    result = self._run_exp_baseline_3(self.env, problem_idx, models[planner_type][0], exp_3_learned_planner, planner_type, models[planner_type][2])

                elif planner_type == PlannerType.NON_OPTIMAL:
                    result = self._run_external_planner(self.env, problem_idx, action_space, self.config.timeout, optimal=False)

                elif planner_type == PlannerType.OPTIMAL:
                    result = self._run_external_planner(self.env, problem_idx, action_space, self.config.timeout, optimal=True)
                    
                if result is not None : 
                    if planner_type not in results :
                        results[planner_type] = []
                    results[planner_type].append(result)

        self.save_planner_data()

        #return self._compute_metrics(results)
        return results, compute_metrics(self.config.problems_per_division , results , self.failure_dict )