"""Blocks deep dive, step 1: quality of the LAMA training plans.
For each training problem: #blocks, LAMA plan length, the length of the
simple correct strategy (unstack every misplaced block to the table, then
build bottom-up; <= 2x optimal), and how many LAMA moves pick up a block that
was already WELL-PLACED (it and everything below it in final goal position).
"""
import pickle, sys, collections

def parse(lits):
    on, table, hold = {}, set(), None
    for l in lits:
        n = l.predicate.name; v = [str(x).split(":")[0] for x in l.variables]
        if n == "on": on[v[0]] = v[1]
        elif n == "on-table": table.add(v[0])
        elif n == "holding": hold = v[0]
    return on, table, hold

def goal_maps(goal):
    lits = getattr(goal, "literals", [goal])
    gon, gtab = {}, set()
    for l in lits:
        n = l.predicate.name; v = [str(x).split(":")[0] for x in l.variables]
        if n == "on": gon[v[0]] = v[1]
        elif n == "on-table": gtab.add(v[0])
    return gon, gtab

def well_placed(b, on, table, gon, gtab, memo):
    if b in memo: return memo[b]
    if b in gon: r = on.get(b) == gon[b] and well_placed(gon[b], on, table, gon, gtab, memo)
    elif b in gtab: r = b in table
    else: r = True  # unconstrained: fine wherever it is (rare in these goals)
    memo[b] = r; return r

def us_length(blocks, on, table, gon, gtab):
    memo = {}
    mis = [b for b in blocks if not well_placed(b, on, table, gon, gtab, memo)]
    # every misplaced block: one move to table if currently on a block (2 actions),
    # then one move to its goal place if that is a block (2 actions)
    n = 0
    for b in mis:
        if b in on: n += 2
        if b in gon: n += 2
    return n

def main(path):
    d = pickle.load(open(path, "rb"))["problems"]
    rows = []
    for k, p in d.items():
        states, objects, plan, groundings, goal_dists = p["training_data"][:5]
        if not plan: continue
        s0 = states[0]
        lits = s0.literals if hasattr(s0, "literals") else s0
        on, table, hold = parse(lits)
        goal = s0.goal if hasattr(s0, "goal") else None
        gon, gtab = goal_maps(goal)
        blocks = set(on) | set(on.values()) | table
        us = us_length(blocks, on, table, gon, gtab)
        # destructive moves: picking up / unstacking a block that is well placed at that time
        destr = 0
        for st, a in zip(states, plan):
            l = st.literals if hasattr(st, "literals") else st
            o, t, h = parse(l)
            b = str(a.variables[0]).split(":")[0]
            if a.predicate.name in ("pick-up", "unstack") and well_placed(b, o, t, gon, gtab, {}):
                destr += 1
        rows.append((len(blocks), len(plan), us, destr, k))
    by = collections.defaultdict(list)
    for r in rows: by[r[0]].append(r)
    print(f"{len(rows)} problems with plans")
    print("blocks  n  LAMA-len  US-len  LAMA/US  destructive-moves/plan  plans-with-destructive")
    for nb in sorted(by):
        R = by[nb]
        L = sum(r[1] for r in R) / len(R); U = sum(r[2] for r in R) / len(R)
        D = sum(r[3] for r in R) / len(R); F = sum(1 for r in R if r[3]) / len(R)
        print(f"{nb:6d} {len(R):3d} {L:9.1f} {U:7.1f} {L/max(U,1e-9):8.2f} {D:12.2f} {F:16.0%}")

if __name__ == "__main__":
    main(sys.argv[1])
