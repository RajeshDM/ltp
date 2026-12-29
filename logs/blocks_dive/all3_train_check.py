import sys, os, time
sys.path.insert(0, os.getcwd())
import pddlgym, numpy as np
from ploi import relaxed_plan as rpm
from ploi.relaxed_plan import register_env
from ploi.lifted_layer import build_lifted_metadata
from ploi.datautils_ltp import state_to_graph_wrapper
rpm.ENABLED = True; rpm.GR_ENABLED = True
for name in ["Visitall_ipcc", "Miconic_ipcc", "Spanner_ipcc", "Rovers_ipcc", "Gripper_ipcc", "Grid_ipcc", "Manyblocks_ipcc_big", "Logistics_ipcc", ]:
    env = pddlgym.make(f"PDDLEnv{name}-v0"); register_env(env)
    aspace = env.unwrapped.action_space._action_predicate_to_operators
    md = build_lifted_metadata(aspace, 3, 6, "joint_chain_settle")
    env.fix_problem_index(0); s, _ = env.reset()
    g = list(env.action_space.all_ground_literals(s))
    t = time.time()
    gi, _, n2o = state_to_graph_wrapper(s, aspace, g, prev_actions=None, prev_state=None, graph_metadata=md, curr_action=None, objects=None, goal_state=s.goal)
    dt = time.time() - t
    N, E = md["node_feature_to_index"], md["edge_feature_to_index"]
    nodes, edges = gi["nodes"], gi["edges"]
    print(f"{name:26s} nf={md['num_node_features']} ef={md['num_edge_features']} "
          f"schema_helpful={int(nodes[:, N['rp_schema_helpful']].sum())} "
          f"goal buckets 1/2/3+/inf={[int(nodes[:, N[c]].sum()) for c in ('rp_gd_1','rp_gd_2','rp_gd_3_4','rp_gd_5_8','rp_gd_9_16','rp_gd_17plus','rp_gd_inf')]} "
          f"settled={int(nodes[:, N['goal_settled_obj']].sum())} gr_schema={int(nodes[:, N['gr_schema_enables']].sum())} gr_edges={int(edges[:, E['gr_enables']].sum())} helpful edges={int(edges[:, E['rp_helpful']].sum())} of {edges.shape[0]}  ({dt*1000:.0f} ms)")
