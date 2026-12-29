#!/usr/bin/env python3
"""Tie-aware verdict for one tools/eval_regression.sh fixture (C1 infrastructure).

Evaluation runs on many machines (Skylake/Sapphire Rapids/EPYC CPUs, V100/
A40/H100 GPUs, different thread counts). Floating point is not associative,
so scores differ in the last digits between them, and wherever the model's
top candidates are nearly tied the chosen action can flip and the rollout
forks. That is not a regression. A regression is a difference NOT explained
by a near-tie. So, per problem, walking the two score traces step by step:

  same      every step: same candidate order, every score within --tol
  fork      the first difference is a reorder at a rank whose two scores are
            within --tol (a near-tie); later steps and the outcome may differ
            and are EXCUSED (reported, not failed)
  DIVERGE   a score moved by more than --tol with the same candidates, a
            reorder between clearly separated scores, or one run ending
            earlier with no near-tie before it -> FAIL

Outcomes (solved, steps, goal atoms, revisits; tools/compare_progress.py)
must then match on every problem not excused. The pool mode cannot be traced,
so a pool-only mismatch is excused only if the reference trace of that problem
contains a near-tie step anywhere (only such a problem can fork).

    python tools/eval_regression_check.py OUTDIR FIXTURE [--tol T]
    python tools/eval_regression_check.py OUTDIR FIXTURE --update   # write golden
Golden: tests/golden/eval_regression.json (outcomes + where it was made) and
tests/golden/eval_regression_<fixture>.trace.gz (the batch trace).
"""
import argparse
import gzip
import json
import os
import platform
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_progress import load as load_outcomes  # noqa: E402

GOLD_DIR = "tests/golden"
GOLD = os.path.join(GOLD_DIR, "eval_regression.json")
# Cross-hardware score drift measured 2026-12-05 against the dgx2 CPU golden
# (scores ~10-40): max 5.1e-4 (A40, Rovers), typically 2e-5..2e-4 (V100, A40,
# EPYC CPU, OMP 1 vs 4); no action order changed anywhere. 1e-2 is 20x the
# worst. PERFORMANCE.md "Regression tolerance".
DEFAULT_TOL = 1e-2


def load_trace(path):
    op = gzip.open if path.endswith(".gz") else open
    out = {}
    with op(path, "rt") as f:
        for line in f:
            if line.strip():
                e = json.loads(line)
                out.setdefault((e.get("epoch"), e["problem"]), {})[e["step"]] = \
                    [(float(s), tuple(a)) for s, a in e["candidates"]]
    return out


def near_tie(cands, tol):
    return any(cands[i][0] - cands[i + 1][0] <= tol for i in range(len(cands) - 1))


def walk(ref, run, tol):
    """('same',) | ('fork', step, rank, gap) | ('DIVERGE', step, why)."""
    steps = sorted(set(ref) | set(run))
    for s in steps:
        if s not in ref or s not in run:
            return ("DIVERGE", s, f"{'ref' if s not in ref else 'run'} has no step {s}: "
                                  "rollout length changed with no near-tie before it")
        a, b = ref[s], run[s]
        for r in range(min(len(a), len(b))):
            (sa, qa), (sb, qb) = a[r], b[r]
            if qa != qb:
                # near-tie = the candidate the OTHER run put here was within
                # tol of this one in the same run's own scoring
                ra, rb = dict((q, x) for x, q in a), dict((q, x) for x, q in b)
                gaps = [sa - ra[qb]] if qb in ra else []
                gaps += [sb - rb[qa]] if qa in rb else []
                if gaps and min(abs(g) for g in gaps) <= tol:
                    return ("fork", s, r, min(abs(g) for g in gaps))
                return ("DIVERGE", s, f"rank {r}: {list(qa)} {sa:.6f} vs {list(qb)} {sb:.6f}"
                                      f" (own-run gaps {[round(g, 6) for g in gaps]})")
            if abs(sa - sb) > tol:
                return ("DIVERGE", s, f"rank {r} {list(qa)} score {sa:.6f} vs {sb:.6f} (> tol {tol})")
        if len(a) != len(b):
            # beam boundary: a candidate dropped/added at the end is a near-tie
            # with whatever it displaced only if scores there are close
            last = a[-1][0] if len(a) > len(b) else b[-1][0]
            edge = b[-1][0] if len(a) > len(b) else a[-1][0]
            if abs(last - edge) <= tol:
                return ("fork", s, min(len(a), len(b)), abs(last - edge))
            return ("DIVERGE", s, f"candidate count {len(a)} vs {len(b)}")
    return ("same",)


def compare_traces(ref, run, tol):
    return {k: walk(ref.get(k, {}), run.get(k, {}), tol) for k in sorted(set(ref) | set(run))}


def problem_index(progress_path):
    """outcome key -> (epoch, problem index), from the goal-progress jsonl."""
    import re
    m = {}
    for line in open(progress_path):
        r = json.loads(line)
        fname = re.sub(r"\.pddl_\d+$", ".pddl", r.get("fname") or "")
        m[f"{r['domain']}|{r['epoch']}|{fname}"] = (r["epoch"], r["problem"])
    return m


def outcome_check(ref_out, run_out, excused):
    bad, exc = [], []
    for k in sorted(set(ref_out) | set(run_out)):
        if ref_out.get(k) != run_out.get(k):
            (exc if k in excused else bad).append(f"{k}: {ref_out.get(k)} vs {run_out.get(k)}")
    return bad, exc


def host_info():
    info = {"host": platform.node()}
    try:
        info["cpu"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    try:
        info["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                     capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
    except Exception:
        info["gpu"] = None
    info["omp"] = os.environ.get("OMP_NUM_THREADS")
    try:  # the test path runs the model on cuda:0 iff this is True (CLAUDE.md hazard 15)
        import torch
        info["eval_on_gpu"] = bool(torch.cuda.is_available())
    except Exception:
        info["eval_on_gpu"] = None
    return info


def verdict_line(name, res, tol):
    forks = {k: v for k, v in res.items() if v[0] == "fork"}
    div = {k: v for k, v in res.items() if v[0] == "DIVERGE"}
    msg = f"{len(res) - len(forks) - len(div)} same, {len(forks)} near-tie forks, {len(div)} DIVERGE"
    lines = [f"  actions {name}: {'FAIL' if div else 'ok'} ({msg})"]
    for k, v in list(div.items())[:5]:
        lines.append(f"    DIVERGE problem {k[1]} step {v[1]}: {v[2]}")
    for k, v in list(forks.items())[:5]:
        lines.append(f"    fork problem {k[1]} step {v[1]} rank {v[2]} gap {v[3]:.2e} (<= tol {tol}: excused)")
    return lines, bool(div), {k for k in forks}


def run_host(outdir):
    hj = os.path.join(outdir, "host.json")
    return json.load(open(hj)) if os.path.exists(hj) else host_info()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir"); ap.add_argument("fixture")
    ap.add_argument("--tol", type=float, default=float(os.environ.get("REGR_TOL", DEFAULT_TOL)))
    ap.add_argument("--update", action="store_true")
    a = ap.parse_args()
    F, O, tol = a.fixture, a.outdir, a.tol
    p = lambda x: os.path.join(O, f"{F}_{x}")
    gtrace = os.path.join(GOLD_DIR, f"eval_regression_{F}.trace.gz")

    if a.update:
        gold = json.load(open(GOLD)) if os.path.exists(GOLD) else {}
        gold[F] = load_outcomes(p("batch.jsonl"))
        hj = os.path.join(O, "host.json")  # written by the job, on its node
        gold.setdefault("_made_on", {})[F] = json.load(open(hj)) if os.path.exists(hj) else host_info()
        json.dump(gold, open(GOLD, "w"), indent=1, sort_keys=True)
        with open(p("batch.trace"), "rb") as src, gzip.open(gtrace, "wb") as dst:
            dst.write(src.read())
        print(f"  golden {F}: wrote {len(gold[F])} problems + trace ({gold['_made_on'][F]})")
        return 0

    fail = False
    batch_tr = load_trace(p("batch.trace"))
    batch_out = load_outcomes(p("batch.jsonl"))
    idx = problem_index(p("batch.jsonl"))
    key_of = {v: k for k, v in idx.items()}

    def excused_keys(trace_keys):
        return {key_of[t] for t in trace_keys if t in key_of}

    # 1. modes on THIS host: seq / shard traces vs batch
    for other in ("seq", "shardall"):
        res = compare_traces(load_trace(p(f"{other}.trace")), batch_tr, tol)
        lines, d, forks = verdict_line(f"{other} vs batch", res, tol)
        print("\n".join(lines)); fail |= d
        if other == "shardall":
            bad, exc = outcome_check(batch_out, load_outcomes(p("shard.jsonl")), excused_keys(forks))
            print(f"  outcomes shard vs batch: {'FAIL' if bad else 'ok'} ({len(bad)} differ, {len(exc)} excused by forks)")
            for l in bad[:5]: print("    " + l)
            fail |= bool(bad)
    # 2. pool (untraced): excused only on problems that contain a near-tie
    tie_probs = excused_keys({k for k, st in batch_tr.items() if any(near_tie(c, tol) for c in st.values())})
    bad, exc = outcome_check(batch_out, load_outcomes(p("pool.jsonl")), tie_probs)
    print(f"  outcomes pool vs batch: {'FAIL' if bad else 'ok'} ({len(bad)} differ, {len(exc)} excused: near-tie problems)")
    for l in bad[:5]: print("    " + l)
    fail |= bool(bad)
    # 3. golden (made on another machine, possibly CPU vs GPU)
    if not (os.path.exists(GOLD) and os.path.exists(gtrace)):
        print(f"  golden {F}: MISSING (UPDATE_GOLDEN=1 once, on known-good code)"); return 1
    gold = json.load(open(GOLD))
    made = gold.get("_made_on", {}).get(F, {})
    res = compare_traces(load_trace(gtrace), batch_tr, tol)
    where = lambda h: f"{h.get('host')} {'GPU ' + str(h.get('gpu')) if h.get('eval_on_gpu') else 'CPU ' + str(h.get('cpu') or '')}".strip()
    lines, d, forks = verdict_line(f"golden vs run [golden: {where(made)}; run: {where(run_host(O))}]", res, tol)
    print("\n".join(lines)); fail |= d
    bad, exc = outcome_check(gold[F], batch_out, excused_keys(forks))
    print(f"  outcomes golden vs run: {'FAIL' if bad else 'ok'} ({len(bad)} differ, {len(exc)} excused by forks)")
    for l in bad[:5]: print("    " + l)
    fail |= bool(bad)
    n = len(batch_out)
    if len(exc) > n // 2:
        print(f"  WARN golden {F}: {len(exc)}/{n} problems forked - this fixture has little power on this machine")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
