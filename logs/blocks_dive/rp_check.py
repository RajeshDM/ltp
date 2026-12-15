import sys, time, os
sys.path.insert(0, os.getcwd())
import pddlgym
from ploi.relaxed_plan import relaxed_info, grounding_key
for name, split in [("Gripper_ipcc","test_easy"),("Logistics_ipcc","test_easy"),("Grid_ipcc","test_easy"),("Visitall_ipcc","test_hard"),("Miconic_ipcc","test_hard"),("Manyblocks_ipcc_big","test_hard"),("Spanner_ipcc","test_hard"),("Rovers_ipcc","test_hard")]:
    try:
        from ploi.test_utils import split_env_suffix
        env = pddlgym.make(f"PDDLEnv{name}{split_env_suffix(split.replace('test_',''))}-v0")
        env.fix_problem_index(0); s,_ = env.reset()
        pf = env.unwrapped.problems[0].problem_fname
        t=time.time(); helpful, dist, h = relaxed_info(env.unwrapped._domain_file, pf, s.literals); t1=time.time()-t
        t=time.time(); relaxed_info(env.unwrapped._domain_file, pf, s.literals); t2=time.time()-t
        app = [grounding_key(g) for g in env.action_space.all_ground_literals(s)]
        hit = sum(a in helpful for a in app)
        print(f"{name:22s} h={h} goals open {len(dist)} helpful {len(helpful)}, applicable {len(app)} of which helpful {hit}; first call {t1:.2f}s, next {t2*1000:.0f}ms; e.g. {sorted(helpful)[:2]}")
    except Exception as e:
        import traceback; print(name, "ERROR", repr(e)[:300])
