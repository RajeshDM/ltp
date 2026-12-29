#!/usr/bin/env python3
"""Run or tabulate the IPC 2023 evaluation of trained ipc2023_* configs (C1).

    python tools/ipc2023_eval.py configs/ipc2023_gabar_ferry.yaml ...    # run what is missing
    python tools/ipc2023_eval.py --table configs/ipc2023_gabar_*.yaml    # coverage so far

The checkpoint is the one tools/select_checkpoint.py picks (lowest validation
loss; --epoch overrides). Problems run in small groups, one main.py process
each, with constrained batched decoding and the exact rollout speedups. Every
finished problem is one line in logs/ipc2023/<config>/*.jsonl, so a second call
continues where the first was stopped. A group that dies (out of memory) is
repeated one problem at a time; a problem that still has no line is reported as
`no result` and never silently counted.
"""
import argparse
import collections
import concurrent.futures
import glob
import json
import os
import subprocess
import sys
import time

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BANDS = ("easy", "medium", "hard")
N = 30                                          # problems per band
GROUP = {"easy": 10, "medium": 5, "hard": 2}    # problems per process


def folder(name):
    return os.path.join(ROOT, "logs", "ipc2023", name)


def records(name, epoch):
    """{(band, problem): record} of a config at one checkpoint."""
    out = {}
    for path in glob.glob(os.path.join(folder(name), "*.jsonl")):
        band = os.path.basename(path).split("_")[0]
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:
                continue                        # a line cut off by a killed job
            if r["epoch"] == epoch:
                out[band, r["problem"]] = r
    return out


def groups(missing, size):
    """Consecutive problem numbers, at most `size` per group: [(start, count)]."""
    out = []
    for p in sorted(missing):
        if out and out[-1][0] + out[-1][1] == p and out[-1][1] < size:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((p, 1))
    return out


def selected_epoch(config, name):
    r = subprocess.run([sys.executable, "tools/select_checkpoint.py", "--config", config, "--expid", name,
                        "--rule", "loss", "--print-epoch"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        return None, (r.stdout + r.stderr).strip()[-300:]
    return int(r.stdout.split()[-1]), ""


def run_group(job, args):
    config, name, epoch, band, start, count = job
    spec = yaml.safe_load(open(os.path.join(ROOT, config)))
    base = os.path.join(folder(name), f"{band}_{start:02d}-{start + count - 1:02d}")
    env = dict(os.environ, GABAR_CONSTRAINED_DECODE="1", GABAR_BATCH_EVAL="1", GABAR_FEATURIZE_WORKERS="0",
               GABAR_FAST_ACTIONS="1", GABAR_FAST_GRAPH="1", GABAR_FAST_RELAXED="1",
               GABAR_MAX_ACTIONS=os.environ.get("GABAR_MAX_ACTIONS", "1000000"),
               GABAR_GOAL_PROGRESS=base + ".jsonl", PYTHONHASHSEED="0",
               OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "3"))
    cmd = [sys.executable, args.main, "--config", config, "--mode", "test", "--device", args.device,
           "--test-model-metrics", "periodic", "--test-epochs", str(epoch), "--num-models-to-test", "1",
           "--test-domains", f"{spec['domains']}@{band}", "--starting-test-number", str(start),
           "--num-test-problems", str(count), "--expid", name + "_final"] + args.extra.split()
    begin = time.time()
    with open(base + ".log", "a") as log:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    done = records(name, epoch)
    lost = [p for p in range(start, start + count) if (band, p) not in done]
    solved = sum(done[band, p]["success"] for p in range(start, start + count) if (band, p) in done)
    print(f"[{name}] {band} {start}-{start + count - 1}: {solved}/{count - len(lost)} solved, "
          f"{time.time() - begin:.0f} s" + (f", NO RESULT for {lost} (rc {rc}, {base}.log)" if lost else ""), flush=True)
    return job, lost


def run(configs, args):
    jobs = []
    for config in configs:
        name = os.path.basename(config)[:-len(".yaml")]
        epoch, why = (args.epoch, "") if args.epoch is not None else selected_epoch(config, name)
        if epoch is None:
            print(f"[{name}] no checkpoint selected: {why}")
            continue
        os.makedirs(folder(name), exist_ok=True)
        done = records(name, epoch)
        for band in args.bands.split(","):
            for start, count in groups([p for p in range(N) if (band, p) not in done], GROUP[band]):
                jobs.append((config, name, epoch, band, start, count))
    jobs.sort(key=lambda j: BANDS.index(j[3]))          # easy ones first, for every config
    print(f"{sum(j[5] for j in jobs)} problems to run in {len(jobs)} groups, {args.jobs} at a time", flush=True)
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        again = []
        for job, lost in pool.map(lambda j: run_group(j, args), jobs):
            if lost and job[5] > 1:
                again += [job[:4] + (p, 1) for p in lost]
            failed += len(lost) if job[5] == 1 else 0
        for job, lost in pool.map(lambda j: run_group(j, args), again):
            failed += len(lost)
    table(configs, args)
    return failed


def table(configs, args):
    print(f"\n{'domain':<30}{'epoch':>6}" + "".join(f"{b:>9}" for b in BANDS) + f"{'solved':>10}   unsolved because")
    total = run_so_far = 0
    for config in configs:
        name = os.path.basename(config)[:-len(".yaml")]
        epoch = args.epoch if args.epoch is not None else selected_epoch(config, name)[0]
        done = records(name, epoch) if epoch is not None else {}
        cells = []
        for band in BANDS:
            rs = [r for (b, _), r in done.items() if b == band]
            cells.append(f"{sum(r['success'] for r in rs)}/{len(rs)}" if rs else "-")
        why = collections.Counter(r["stopped_by"] for r in done.values() if not r["success"])
        solved = sum(r["success"] for r in done.values())
        total, run_so_far = total + solved, run_so_far + len(done)
        missing = len(BANDS) * N - len(done)
        print(f"{name:<30}{epoch if epoch is not None else '-':>6}" + "".join(f"{c:>9}" for c in cells)
              + f"{solved:>7}/90   " + ", ".join(f"{k} {v}" for k, v in why.most_common())
              + (f"  [{missing} NOT RUN]" if missing else ""))
    n = len(configs) * len(BANDS) * N
    print(f"\nsolved {total} of {n}" + (f" - {n - run_so_far} problems have not been run yet" if run_so_far < n else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--table", action="store_true", help="only print the results so far")
    ap.add_argument("--bands", default=",".join(BANDS))
    ap.add_argument("--jobs", type=int, default=max(1, len(os.sched_getaffinity(0)) // 4))
    ap.add_argument("--epoch", type=int, help="this checkpoint instead of the selected one")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--extra", default="", help="more main.py flags, as one string")
    ap.add_argument("--main", default="main.py", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.table:
        return table(args.configs, args)
    sys.exit(1 if run(args.configs, args) else 0)


if __name__ == "__main__":
    main()
