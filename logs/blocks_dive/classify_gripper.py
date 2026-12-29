"""Gripper (IPC variant: robot, rooms, 2 grippers, 4-ary pick/drop) zero-shot
failure analysis: replay dumped rollouts (GABAR_ROLLOUT_DUMP=1) and classify
every executed move and every top-1 proposal.

  move     to-goal   carrying a ball whose goal room is `to`
           to-ball   hand(s) free and `to` holds a misplaced ball
           useless   otherwise
  pick     good      ball is not in its goal room
           undo      ball already in its goal room
  drop     goal      room is the ball's goal room
           wrong     elsewhere
"""
import json, re, sys, os, collections
PDDL = "/nfs/hpc/share/mangannr/PLOI_full_repos/pddlgym/pddlgym/pddl"

def parse(path):
    t = open(path).read().lower()
    init, goal = t.split("(:init")[1].split("(:goal")[0], t.split("(:goal")[1]
    robby = re.search(r"\(at-robby \S+ (\S+)\)", init).group(1)
    at = dict(re.findall(r"\(at (\S+) (\S+)\)", init))
    gat = dict(re.findall(r"\(at (\S+) (\S+)\)", goal))
    grippers = re.findall(r"\(free \S+ (\S+)\)", init)
    return robby, at, gat, {g: None for g in grippers}

def act(s):
    m = re.match(r"([\w-]+)\((.*)\)", s.replace(" ", ""))
    return m.group(1), [v.split(":")[0] for v in m.group(2).split(",") if v]

def classify(a, robby, at, gat, hold):
    n, v = a
    if n == "move":
        to = v[2]
        if any(b is not None and gat.get(b) == to for b in hold.values()):
            return "move-to-goal"
        if any(h is None for h in hold.values()) and any(r == to and gat.get(b) != r for b, r in at.items()):
            return "move-to-ball"
        return "move-useless"
    if n == "pick":
        return "pick-undo" if gat.get(v[1]) == v[2] else "pick-good"
    if n == "drop":
        return "drop-goal" if gat.get(v[1]) == v[2] else "drop-wrong"
    return n

def apply(a, robby, at, hold):
    n, v = a
    if n == "move": robby = v[2]
    elif n == "pick": at.pop(v[1], None); hold[v[3]] = v[1]
    elif n == "drop": at[v[1]] = v[2]; hold[v[3]] = None
    return robby

KEYS = ["move-to-goal", "move-to-ball", "move-useless", "pick-good", "pick-undo", "drop-goal", "drop-wrong"]
for path in sys.argv[1:]:
    recs = [json.loads(l) for l in open(path) if '"trace"' in l]
    for split in sorted({r["fname"].split("/")[0] for r in recs}):
        R = [r for r in recs if r["fname"].startswith(split)]
        ex, top = collections.Counter(), collections.Counter()
        n = fb = 0; first = collections.Counter(); undo_chain = 0
        for r in R:
            f = re.sub(r"_\d+$", "", r["fname"])
            robby, at, gat, hold = parse(os.path.join(PDDL, f))
            prev = None
            for i, (name, rank, nv, idx, props) in enumerate(r["trace"]):
                a = act(name); c = classify(a, robby, at, gat, hold)
                ex[c] += 1; n += 1; fb += rank == -1
                if props: top[classify(act(props[0]), robby, at, gat, hold)] += 1
                if i < 3: first[c] += 1
                if prev and prev[0] == "pick" and a[0] == "drop" and prev[1][1] == a[1][1] and prev[1][2] == a[1][2]:
                    undo_chain += 1
                robby = apply(a, robby, at, hold); prev = a
        succ = sum(r["success"] for r in R); gf = sum(r["max_sat"] / r["n_goal"] for r in R) / len(R)
        print(f"\n{os.path.basename(path)} / {split}: {len(R)} problems, solved {succ}, mean max goal fraction {gf:.2f}, mean steps {n/len(R):.0f}, fallback {100*fb/max(n,1):.0f}%, pick-then-drop-same-room {undo_chain}")
        T = sum(top.values()) or 1; E = sum(ex.values()) or 1
        for k in KEYS:
            print(f"   {k:14s} top-1 {100*top[k]/T:5.1f}%   executed {100*ex[k]/E:5.1f}%")
        print("   first 3 moves:", dict(first))
