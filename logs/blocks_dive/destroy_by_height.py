"""Hazard of tearing down finished work, by tower height: at hand-empty
states, for every clear WELL-PLACED block at height h (h=0 on the table),
how often is the model's top-1 proposal to pick it up/unstack it?
Same for clear DEEP-misplaced blocks (where unstacking is correct)."""
import json, sys, os, re, collections
sys.path.insert(0, os.path.dirname(__file__)); from classify import *
def height(b, on):
    h = 0
    while b in on: b = on[b]; h += 1
    return h
for path in sys.argv[1:]:
    R = [json.loads(l) for l in open(path) if '"trace"' in l]
    for split in sorted({r["fname"].split("/")[0] for r in R}):
        wp_n, wp_hit, dp_n, dp_hit = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
        for r in R:
            if not r["fname"].startswith(split): continue
            f = re.sub(r"_\d+$", "", r["fname"]); on, table, hold, gon, gtab = parse_problem(os.path.join(PDDL, f))
            blocks = set(on) | set(on.values()) | table | set(gon) | gtab
            for name, rank, nv, idx, props in r["trace"]:
                if hold is None and props:
                    t0 = act(props[0]); under = set(on.values())
                    for b in blocks:
                        if b in under or b == hold: continue  # not clear
                        h = min(height(b, on), 12); m = {}
                        if wp(b, on, table, gon, gtab, m):
                            wp_n[h] += 1; wp_hit[h] += t0[0] in ("unstack", "pick-up") and t0[1][0] == b
                        elif locally_right(b, on, table, gon, gtab):
                            dp_n[h] += 1; dp_hit[h] += t0[0] in ("unstack", "pick-up") and t0[1][0] == b
                hold = apply(act(name), on, table, hold)
        print(f"\n{os.path.basename(path)} / {split}")
        print("  height:            " + " ".join(f"{h:>6d}" for h in range(0, 13)))
        print("  wp clear blocks n: " + " ".join(f"{wp_n[h]:>6d}" for h in range(0, 13)))
        print("  P(top-1 destroys): " + " ".join(f"{(100*wp_hit[h]/wp_n[h] if wp_n[h] else float('nan')):6.1f}" for h in range(0, 13)))
        print("  deep-misplaced n:  " + " ".join(f"{dp_n[h]:>6d}" for h in range(0, 13)))
        print("  P(top-1 unstacks): " + " ".join(f"{(100*dp_hit[h]/dp_n[h] if dp_n[h] else float('nan')):6.1f}" for h in range(0, 13)))
