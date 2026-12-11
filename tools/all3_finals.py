"""Held-out results of the full-representation folds at their post-training
candidate checkpoints (campaign/jobs/all3_final.sh: final snapshot + loss-rule
pick), per fold and seed: Val-ID/Val-OOD and the test bands within 500 and 1000
steps. [n] marks a split with fewer than 50 problems so far. Run tools/all3_sync.sh
first for account 2. (C1)
    python3 tools/all3_finals.py [dive_loo_all3e]
"""
import json,collections,glob,os,sys
PREFIX = sys.argv[1] if len(sys.argv) > 1 else "dive_loo_all3"   # dive_loo_all3e: edges-only + dropout runs
Z="logs/zs_progress/"; A="logs/blocks_dive/acct2/"
for d in ["grid","logistics","gripper","manyblocks","visitall","miconic","spanner","rovers"]:
    for sfx in ["","_s11"]:
        ep_file=Z+f"{PREFIX}_no_{d}{sfx}_final_epochs.txt"
        files=[Z+f"{PREFIX}_no_{d}{sfx}_final.jsonl",A+f"{PREFIX}_no_{d}{sfx}_final.jsonl"]
        if not any(os.path.exists(f) for f in files): continue
        R={}
        for f in files:
            if not os.path.exists(f): continue
            for l in open(f):
                try: r=json.loads(l)
                except: continue
                R[(r["epoch"],r["fname"])]=r
        C=collections.defaultdict(lambda:[0,0,0])
        for (e,fn),r in R.items():
            b=fn.split("/")[0].split("_")[-1]; C[(e,b)][0]+=1; C[(e,b)][1]+=r["success"] and r["steps"]<=500; C[(e,b)][2]+=r["success"]
        for e in sorted({k[0] for k in C}):
            def cell(b,i):
                n,a,c=C.get((e,b),[0,0,0]); return "-" if n==0 else (f"{round(100*(a if i==1 else c)/n)}"+("" if n==50 else f"[{n}]"))
            print(f"{d:10s} s{'11' if sfx else '10'} e{e:<3d} val {cell('id',1)}/{cell('ood',1)}  bands500 {cell('easy',1)}/{cell('medium',1)}/{cell('hard',1)}  bands1000 {cell('easy',2)}/{cell('medium',2)}/{cell('hard',2)}")
