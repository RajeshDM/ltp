"""How often does the learned policy's executed action belong to FF's helpful
actions? Replays GABAR_ROLLOUT_DUMP traces (run_dump.sh jsonl) in pddlgym and
recomputes the helpful set (ploi/relaxed_plan.py) at sampled steps.

    PYTHONHASHSEED=0 python logs/blocks_dive/helpful_agree.py <jsonl> <domain_dir> \
        [--per-band 10] [--every 5] [--max-steps 400] [--workers 15]

domain_dir = the pddlgym folder stem, e.g. miconic_ipcc (bands are
<stem>_test_<band>). Prints per band and per outcome: steps sampled, share whose
executed action is helpful, share where a helpful action was among the model's
top-5 proposals, and the executed action's mean proposal rank.
"""
import argparse
import collections
import json
import multiprocessing as mp
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
PDDL = "/nfs/hpc/share/mangannr/PLOI_full_repos/pddlgym/pddlgym/pddl"


def one(job):
    stem, band, idx, trace, every, max_steps = job
    from pddlgym.core import PDDLEnv
    from ploi import relaxed_plan as rp
    env = PDDLEnv(os.path.join(PDDL, stem + ".pddl"), os.path.join(PDDL, f"{stem}_test_{band}"),
                  operators_as_actions=True, dynamic_action_space=True)
    rp.register_env(env)
    env.fix_problem_index(idx)
    state, _ = env.reset()
    space = env.action_space._action_predicate_to_operators
    out = []
    for t, step in enumerate(trace[:max_steps]):
        act, rank = step[0], step[1]
        props = step[4] if len(step) > 4 else []
        lits = {str(a): a for a in env.action_space.all_ground_literals(state)}
        if act not in lits:
            break
        if t % every == 0:
            helpful, _, _ = rp.state_info(state, state.goal, space)
            hk = lambda s: rp.grounding_key(lits[s]) in helpful if s in lits else False
            out.append((t, hk(act), any(hk(p) for p in props), rank,
                        sum(1 for a in lits.values() if rp.grounding_key(a) in helpful)))
        state = env.step(lits[act])[0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("stem")
    ap.add_argument("--per-band", type=int, default=10)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--epoch", type=int, default=None, help="only this snapshot's records")
    ap.add_argument("--workers", type=int, default=max(1, len(os.sched_getaffinity(0)) - 1))
    a = ap.parse_args()
    by_band = collections.defaultdict(list)
    for line in open(a.jsonl):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        band = r["fname"].split("/")[0].split("_")[-1]
        if a.epoch is not None and r.get("epoch") != a.epoch:
            continue
        if r.get("trace") and len(by_band[band]) < a.per_band:
            by_band[band].append(r)
    jobs, meta = [], []
    for band, rs in by_band.items():
        for r in rs:
            jobs.append((a.stem, band, r["problem"], r["trace"], a.every, a.max_steps))
            meta.append((band, "solved" if r["success"] else "failed"))
    with mp.Pool(a.workers) as pool:
        res = pool.map(one, jobs)
    agg = collections.defaultdict(lambda: [0, 0, 0, 0.0, 0])
    for (band, outcome), rows in zip(meta, res):
        for key in ((band, outcome), (band, "all")):
            g = agg[key]
            for t, ex, top5, rank, nh in rows:
                g[0] += 1; g[1] += ex; g[2] += top5; g[3] += max(rank, 0); g[4] += nh > 0
    print(f"{'band':7s} {'outcome':7s} {'steps':>6s} {'exec helpful':>13s} {'helpful in top5':>16s} "
          f"{'mean rank':>10s} {'any helpful':>12s}")
    for (band, outcome), g in sorted(agg.items()):
        n = max(g[0], 1)
        print(f"{band:7s} {outcome:7s} {g[0]:6d} {100*g[1]/n:12.0f}% {100*g[2]/n:15.0f}% "
              f"{g[3]/n:10.2f} {100*g[4]/n:11.0f}%")


if __name__ == "__main__":
    main()
