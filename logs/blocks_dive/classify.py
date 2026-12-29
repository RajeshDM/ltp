"""Blocks deep dive, step 2: replay dumped rollouts (GABAR_ROLLOUT_DUMP=1)
and classify every executed move and every top-1 proposal.

A block is WELL-PLACED if it sits where the goal wants it and so does
everything below it. Misplaced blocks are LOCAL (on the wrong thing) or DEEP
(on the right thing, but something further down is wrong) - only DEEP needs
reasoning along the tower.

Move classes:
  stack x y   good      on(x,y) is a goal and y is well-placed (and so x becomes well-placed)
              premature on(x,y) is a goal but y is NOT well-placed (must be undone later)
              wrong     on(x,y) is not a goal
  put-down x  good-table x's goal is the table
              park      otherwise (fine: parking a misplaced block)
  pick/unstack x
              destroy   x is well-placed (undoes finished work)
              fix-local x is misplaced, locally
              fix-deep  x is misplaced only because of something below
A move is also a REVERSAL if it undoes the previous move.
"""
import json, re, sys, os, collections
PDDL = "/nfs/hpc/share/mangannr/PLOI_full_repos/pddlgym/pddlgym/pddl"

def parse_problem(path):
    t = open(path).read().lower()
    init = t.split("(:init")[1].split("(:goal")[0]
    goal = t.split("(:goal")[1]
    on, table, hold = {}, set(), None
    for a, b in re.findall(r"\(on (\S+) (\S+)\)", init): on[a] = b
    for a in re.findall(r"\(on-table (\S+)\)", init): table.add(a)
    m = re.search(r"\(holding (\S+)\)", init)
    gon = dict(re.findall(r"\(on (\S+) (\S+)\)", goal))
    gtab = set(re.findall(r"\(on-table (\S+)\)", goal))
    return on, table, m.group(1) if m else None, gon, gtab

def act(s):
    m = re.match(r"([\w-]+)\((.*)\)", s.replace(" ", ""))
    return m.group(1), [v.split(":")[0] for v in m.group(2).split(",") if v]

def wp(b, on, table, gon, gtab, memo):
    if b in memo: return memo[b]
    if b in gon: r = on.get(b) == gon[b] and wp(gon[b], on, table, gon, gtab, memo)
    elif b in gtab: r = b in table
    else: r = True
    memo[b] = r; return r

def locally_right(b, on, table, gon, gtab):
    if b in gon: return on.get(b) == gon[b]
    if b in gtab: return b in table
    return True

def depth_below(b, on):
    d = 0
    while b in on: b = on[b]; d += 1
    return d

def classify(a, on, table, gon, gtab):
    n, v = a
    memo = {}
    if n == "stack":
        x, y = v
        if gon.get(x) == y: return "stack-good" if wp(y, on, table, gon, gtab, memo) else "stack-premature"
        return "stack-wrong"
    if n == "put-down":
        return "putdown-goodtable" if v[0] in gtab else "putdown-park"
    x = v[0]
    if wp(x, on, table, gon, gtab, memo): return "pick-destroy"
    return "pick-fix-local" if not locally_right(x, on, table, gon, gtab) else "pick-fix-deep"

def apply(a, on, table, hold):
    n, v = a
    if n == "pick-up": table.discard(v[0]); hold = v[0]
    elif n == "unstack": on.pop(v[0], None); hold = v[0]
    elif n == "put-down": table.add(v[0]); hold = None
    elif n == "stack": on[v[0]] = v[1]; hold = None
    return hold

def reverses(prev, a):
    if prev is None: return False
    pairs = {("stack", "unstack"), ("unstack", "stack"), ("pick-up", "put-down"), ("put-down", "pick-up")}
    return (prev[0], a[0]) in pairs and prev[1] == a[1]

def main(paths):
    for path in paths:
        recs = [json.loads(l) for l in open(path) if '"trace"' in l]
        byset = collections.defaultdict(list)
        for r in recs:
            byset[r["fname"].split("/")[0]].append(r)
        print(f"\n######## {os.path.basename(path)}")
        for split, R in sorted(byset.items()):
            ex, top = collections.Counter(), collections.Counter()
            nsteps = rev = fb = rank_gt0 = 0
            # decisions where hand is empty and a DEEP-misplaced block is clear: does top-1 pick something useful?
            deep_situ = deep_top_ok = 0
            prem_depth = collections.Counter()
            for r in R:
                f = re.sub(r"_\d+$", "", r["fname"])
                on, table, hold, gon, gtab = parse_problem(os.path.join(PDDL, f))
                prev = None
                for name, rank, nvalid, idx, props in r["trace"]:
                    a = act(name); t0 = act(props[0]) if props else None
                    ex[classify(a, on, table, gon, gtab)] += 1
                    if t0: top[classify(t0, on, table, gon, gtab)] += 1
                    if a[0] == "stack" and gon.get(a[1][0]) == a[1][1] and not wp(a[1][1], on, table, gon, gtab, {}):
                        prem_depth[min(depth_below(a[1][1], on), 9)] += 1
                    nsteps += 1; rev += reverses(prev, a); fb += rank == -1; rank_gt0 += rank > 0
                    prev = a; hold = apply(a, on, table, hold)
            n = len(R); succ = sum(r["success"] for r in R)
            gf = sum(r["max_sat"] / max(r["n_goal"], 1) for r in R) / max(n, 1)
            print(f"\n== {split}: {n} problems, solved {succ} ({100*succ/max(n,1):.0f}%), mean max goal fraction {gf:.2f}, mean steps {nsteps/max(n,1):.0f}")
            print(f"   executed moves: {nsteps}; reversal of previous move {100*rev/max(nsteps,1):.0f}%; "
                  f"random fallback {100*fb/max(nsteps,1):.0f}%; model's 2nd+ choice {100*rank_gt0/max(nsteps,1):.0f}%")
            keys = ["stack-good", "stack-premature", "stack-wrong", "putdown-goodtable", "putdown-park",
                    "pick-fix-local", "pick-fix-deep", "pick-destroy"]
            T = sum(top.values()) or 1; E = sum(ex.values()) or 1
            print("   class               top-1 proposal   executed")
            for k in keys:
                print(f"   {k:20s} {100*top[k]/T:8.1f}%     {100*ex[k]/E:8.1f}%")
            if prem_depth:
                print("   premature stacks by height of the (wrong) tower below the target:",
                      dict(sorted(prem_depth.items())))

if __name__ == "__main__":
    main(sys.argv[1:])
