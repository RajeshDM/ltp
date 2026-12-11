"""Where do a Gripper policy's steps go? From GABAR_ROLLOUT_DUMP traces (run_dump*.sh
jsonl): robot moves made carrying 0 / 1 / 2 balls, drops in the ball's goal room vs
elsewhere, picks undone in the same room, steps per delivered ball.
    python3 logs/blocks_dive/gripper_moves.py <jsonl> [pddl dir]
"""
import collections
import json
import os
import re
import sys

PDDL = sys.argv[2] if len(sys.argv) > 2 else "/nfs/hpc/share/mangannr/PLOI_full_repos/pddlgym/pddlgym/pddl"


def goals(path):
    t = open(path).read().lower()
    g = t[t.find("(:goal"):]
    return dict(re.findall(r"\(at\s+(\S+)\s+(\S+)\)", g))


def args(a):
    return [x.split(":")[0] for x in a[a.index("(") + 1:a.rindex(")")].split(",")]


tot = collections.Counter()
per = []
for line in open(sys.argv[1]):
    try:
        r = json.loads(line)
    except ValueError:
        continue
    tr = r.get("trace")
    if not tr:
        continue
    band, fn = r["fname"].split("/")
    G = goals(os.path.join(PDDL, band, fn.rsplit(".pddl", 1)[0] + ".pddl"))
    held, room, c = {}, None, collections.Counter()
    last_pick = {}
    for step in tr:
        a = step[0]
        name, xs = a.split("(")[0], args(a)
        if name == "move":
            c[f"move_with_{len(held)}"] += 1
            room = xs[-1]
        elif name == "pick":          # pick(robot, ball, room, gripper)
            ball, rm = xs[1], xs[2]
            held[ball] = rm
            last_pick[ball] = rm
            c["pick"] += 1
        elif name == "drop":          # drop(robot, ball, room, gripper)
            ball, rm = xs[1], xs[2]
            held.pop(ball, None)
            if G.get(ball) == rm:
                c["drop_goal"] += 1
            elif last_pick.get(ball) == rm:
                c["drop_same_room"] += 1
            else:
                c["drop_wrong_room"] += 1
        c["steps"] += 1
    c["solved"] += bool(r["success"])
    c["runs"] += 1
    tot.update(c)
    per.append((band, r["success"], c["steps"], c["drop_goal"], len(G)))
moves = sum(tot[f"move_with_{k}"] for k in range(3)) or 1
print(f"runs {tot['runs']} solved {tot['solved']} steps {tot['steps']}")
print("moves: " + ", ".join(f"{k} balls {100*tot[f'move_with_{k}']/moves:.0f}%" for k in range(3)) + f" (of {moves})")
drops = tot["drop_goal"] + tot["drop_same_room"] + tot["drop_wrong_room"] or 1
print(f"picks {tot['pick']}, drops {drops}: in goal room {100*tot['drop_goal']/drops:.0f}%, "
      f"back where picked {100*tot['drop_same_room']/drops:.0f}%, other wrong room {100*tot['drop_wrong_room']/drops:.0f}%")
print(f"steps per delivered ball {tot['steps']/max(1, tot['drop_goal']):.1f} (optimal ~3 when carrying two: pick, pick, move, drop, drop, move back)")
for band in sorted({p[0] for p in per}):
    ps = [p for p in per if p[0] == band]
    print(f"  {band}: solved {sum(p[1] for p in ps)}/{len(ps)}, delivered {sum(p[3] for p in ps)}/{sum(p[4] for p in ps)} balls")
