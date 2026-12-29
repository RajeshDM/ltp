# Evaluation performance: measurements and settings

Everything here was measured, not estimated; where a number is inferred it
says so. Timings are **not comparable across machines** (see Hardware), so
each table names its host.

## Hardware

| tag | GPU | host CPU | cores in the allocation |
|---|---|---|---|
| **A40 node** (`cn-gpu7`) | NVIDIA A40 | older generation | 16 |
| **H100 node** (`dgxh-2`) | NVIDIA H100 | current generation | 2 or 32, depending on the allocation |

Core count is a property of the allocation, not the node: `dgxh-2` has been
seen with both 2 and 32. Always check before trusting a worker-count
result: `python -c "import os; print(len(os.sched_getaffinity(0)))"`.

The host CPU matters far more than the GPU for this workload. The identical
serial graph build takes **72.5s on the H100 host and 114.1s on the A40
host** because it is single-threaded Python; the GPU is idle throughout.
Never compare a timing from one node against the other.

## Large problems: grounding and graph construction (2026-12-29)

IPC 2023 test problems, development sandbox (one CPU thread, stock pddlgym
0.0.5), `tools/profile_rollout.py --no-network`. Milliseconds per step for
everything except the network; "once" is seconds before the first action.
Largest problem of each tier.

Three switches, independent and all exact:

- `GABAR_FAST_ACTIONS=1` - no grounding of the task (`ploi/fast_actions.py`)
- `GABAR_FAST_GRAPH=1` - incremental graphs (`ploi/fast_graph.py`)
- `GABAR_FAST_RELAXED=1` - FF's relaxed plan (`ploi/fast_relaxed.py`); only
  `--relaxed-plan` models compute one

The first tables were measured with the first two switches, before the third
existed ("both" = actions + graph).

Medium tier, ms per step:

| domain | features | reference | actions only | graph only | both |
|---|---|---|---|---|---|
| ferry | GABAR | 6.3 | 4.7 | 3.0 | **0.8** |
| | GADAR | 37 | 8.3 | 4.1 | **1.7** |
| spanner | GABAR | 33 | 6.9 | 3.1 | **0.6** |
| | GADAR | 44 | 17 | 3.1 | **0.7** |
| miconic | GABAR | 37 | 16 | 7.2 | **2.1** |
| | GADAR | 51 | 22 | 8.0 | **3.3** |
| satellite | GABAR | 38 | 37 | 25 | **4.8** |
| | GADAR | 99 | 35 | 54 | **18** |
| floortile | GABAR | 95 | 32 | 32 | **2.6** |
| | GADAR | 110 | 45 | 49 | **5.3** |
| sokoban | GABAR | 533 | 154 | 227 | **6.1** |
| | GADAR | 446 | 181 | - | **19** (separate run) |

Hard tier, GADAR features:

| domain | objects / facts | reference: once, per step | both: once, per step |
|---|---|---|---|
| spanner | 833 / 1,563 | 14.5 s, 198 ms | 0.04 s, 4 ms |
| floortile | 1,010 / 4,804 | 26 s, 606 ms | 0.09 s, 12 ms |
| miconic | 681 / 20,081 | 3.2 s, 607 ms | 0.3 s, 31 ms |
| ferry | 1,461 / 976 | over 40 s | 0.03 s, 10 ms |
| satellite | 402 / 1,598 | over 40 s | 0.1 s, 137 ms |
| sokoban | 9,884 / 36,104 | over 40 s | 0.9 s, 91 ms |
| rovers | 596 / 231,073 | over 40 s | 4.4 s, 551 ms |

The GADAR rows above are joint_chain (GADAR-CHAIN). The full representation of
December 2026 (joint_chain_settle+rp+gr) also needs FF's relaxed plan, which
pyperplan computes after grounding the whole task again. Five steps each, ms
per step without the network:

| problem | once, before -> both | relaxed plan | everything else, before -> both |
|---|---|---|---|
| miconic medium | 0.4 -> 0.2 s | 9 | 97 -> 3.4 |
| spanner medium | 5.5 -> 5.2 s | 229 | 17 -> 1.8 |
| floortile medium | 17.5 -> 12.5 s | 29 | 73 -> 6.0 |
| sokoban easy | 13.2 -> 13.6 s | 1.6 | 10.7 -> 1.1 |

The relaxed plan was therefore the next thing to speed up. pyperplan's result
against `GABAR_FAST_RELAXED=1`, alone:

| problem | ground operators | once | per step |
|---|---|---|---|
| miconic medium p30 | 8,102 | 0.39 -> 0.10 s | 7.6 -> 1.9 ms |
| floortile medium p20 | 18,238 | 7.1 -> 0.27 s | 36 -> 6.9 ms |
| spanner medium p20 | 93,059 | 1.7 -> 1.6 s | 103 -> 11 ms |
| transport medium p15 | 95,640 | 2.3 -> 1.7 s | 137 -> 34 ms |
| rovers medium p20 | 186,975 | 13.1 -> 4.1 s | 178 -> 64 ms |
| sokoban easy p30 | 632 | 12.8 -> 2.5 s | 1.3 -> 0.4 ms |

Everything but the network, commit cd96c05 with its two switches -> now with
all three (the graph builder also got faster: it keeps the edges of facts no
action changes, and what each action contributes):

| problem | features | once | ms per step |
|---|---|---|---|
| spanner medium p30 | full GADAR | 4.0 -> 3.1 s | 206 -> 26 |
| transport medium p30 | full GADAR | 9.4 -> 5.1 s | 479 -> 120 |
| floortile medium p30 | full GADAR | 11.3 -> 0.4 s | 46 -> 13 |
| miconic hard p15 | full GADAR | 3.2 -> 1.7 s | 68 -> 27 |
| rovers hard p30 | GABAR | 4.7 -> 3.9 s | 521 -> 323 |
| satellite hard p30 | GABAR | 0.1 -> 0.1 s | 83-96 -> 71 |

Single runs of 5 to 12 steps with other jobs on the machine: read factors, not
digits. rovers hard p15 with the full GADAR did not finish in 45 s either way.
pyperplan cannot read negative preconditions (Ferry, Satellite, Childsnack), so
the full representation does not run on those domains at all.

Whole solutions of IPC 2023 hard problems (2026-12-29, one CPU thread, up to
four runs at once), everything but the network. The published plan is replayed
by the new code (all three switches), including loading the problem; `original`
is the switches-off code, measured at 12 states spread over the same plan (5 to
9 where marked *, 1 for sokoban) and multiplied by the plan length. The last
two columns are the same rates for 20,000 actions, Landmarker's step limit,
i.e. what an UNSOLVED problem costs:

| problem | features | plan | original | new | 20k original | 20k new |
|---|---|---|---|---|---|---|
| blocksworld p30 | GABAR | 1,786 | 14 min | 11 s | 2.5 h | 2 min |
| ferry p30 | GABAR | 3,895 | 71 min | 26 s | 6 h | 2 min |
| floortile p15 | GABAR | 3,262 | 18 min | 16 s | 1.8 h | 2 min |
| miconic p30 | GABAR | 1,361 | 6 min | 17 s | 1.5 h | 4 min |
| spanner p30* | GABAR | 831 | 6.5 min | 51 s (78% replayed) | 2.5 h | 21 min |
| satellite p01 | GABAR | 7,103 | 8.5 min | 52 s | 24 min | 2.5 min |
| sokoban p15* | GABAR | 6,330 | ~2.4 h | 80 s (50% replayed) | ~7.6 h | 4 min |
| transport p15 | GABAR | 650 | no result in 5 min | 2 s | - | 1 min |
| rovers p15 | GABAR | 1,204 | setup alone > 200 s | 99 s (26% replayed) | - | 27 min |
| miconic p30 | full GADAR | 1,361 | 13 min | 82 s | 3.2 h | 20 min |
| blocksworld p15* | full GADAR | 1,140 | 17 min | 4.5 min (37% replayed) | 4.8 h | 79 min |

Partly replayed ones are scaled to the whole plan. The new code peaked at 2.6 GB
on rovers p15 and 4.3 GB on sokoban p15. transport hard p15 with the full GADAR
needs ~100 s before the first action (grounding for the relaxed plan). The
network comes on top and is the same before and after.

Reading:

- pddlgym grounds the whole task ONCE (Fast Downward's instantiator) and then
  filters that list per state. A timing of the first `all_ground_literals` call
  is therefore the one-off cost, not a per-step cost.
- "actions only" also makes the reference graph builder faster. The likely
  reason, not measured: pddlgym keeps every reachable ground action alive
  (170,000 on sokoban medium), which Python's garbage collector re-scans.
- With both on, the network is what is left: 28 ms (ferry) to 7.3 s (rovers)
  per step on ONE CPU THREAD, medium tier. Its GPU time is not measured yet:
  run the tool with `--device cuda:0`.
- Still open: Childsnack hard has 47 million applicable actions in its first
  state, and both the engine and constrained decoding list them.
  `GABAR_MAX_ACTIONS=N` gives such a problem up (`stopped_by`), and
  `--problem-time-limit` bounds the seconds per problem.

Verification: `tools/golden_rollouts.py check` replays 360 action sequences (18
domains, 7,123 states, 152,841 applicable actions, 25,330 graphs, 5,542 relaxed
plans) recorded with a39fc06, before any speedup. 0 differences for the current
reference code, each switch alone, and all together. Also 0 differences in
tools/check_fast_rollout.py on medium problems of 9 IPC domains, and identical
plans in full evaluations of 4 domains with an untrained network and constrained
decoding: batched, with workers, sequential. Not covered here: the project's
pddlgym fork, GPU timings, trained models - run both checks on the cluster.

Set order. A state is a set, and equal sets can iterate in different orders.
States, actions and graphs without the relaxed plan do not depend on it; the plan can:
pyperplan breaks ties in that order (7 of 780 reordered Newspapers states, 0 in
the other domains tried, distances never). This is a property of the December
code, not of the speedups: the stepper builds its sets in pddlgym's order (pinned
by tests/test_fast_rollout.py), so a rollout sees the plan it always saw. Making
the plan independent of it (sorting the facts) would change some inputs of the
models trained so far, so it has to wait for a retraining.

## Current baseline (A40 node)

Config `configs/ab_visitall.yaml`, `--mode test`, `GABAR_BATCH_EVAL=1`,
`GABAR_FEATURIZE_WORKERS=16`, no determinism flag.

| test set | wall clock | eval only | peak RSS |
|---|---|---|---|
| visitall, 50 problems (full test set) | **228s** | 215.6s | 1.56 GB |
| visitall, 20 problems | **105s** | | |

Wall clock exceeds "eval only" by ~12.6s of interpreter startup, torch/PyG
imports, CUDA init and the results write. That cost is **fixed**, so it is
6% of a 50-problem run and 12% of a 20-problem one: prefer more domains per
process over more processes.

Profile of the 50-problem run:

| bucket | time | share |
|---|---|---|
| forward pass (GNN + decoder) | 91.4s | 41.9% |
| graph build (parallel) | 72.4s | 33.2% |
| decode + greedy step (parallel) | ~22s | ~10% |
| pyg convert | 26.2s | 12.0% |
| env setup (parallel) | 6.0s | 2.7% |

The network is now the largest single cost. It was 6.4% before this work.

## Harness comparison (A40 node, visitall 20 problems)

| harness | no determinism | with `GABAR_DETERMINISTIC=1` |
|---|---|---|
| sequential | 303s | 413s |
| batched | 223s | 290s |
| batched + 16 workers | **105s** | 179s |

**H100 node, 32 cores, visitall 20 problems** (the pool's best showing; every
earlier pool measurement was on a machine that could not feed it):

| harness | no determinism | with `GABAR_DETERMINISTIC=1` |
|---|---|---|
| sequential | 202s | 269s |
| batched | 137s | 159s |
| batched + 16 workers | **55s** | 79s |

2.5x over batched, 3.7x over sequential. Determinism costs ~1.7x. Batching and pooling are outcome-identical to
sequential without it (12/12 parity cells), so **do not set it for
production runs** - it is for parity checks only.

## What changed, in order of impact

Reference: visitall, 20 problems, batched, H100 node.
**28:51 -> 2:15 (12.8x)**, before the worker pool existed.

| change | effect | how verified |
|---|---|---|
| sparse edge accumulation (dropped a dense `(arity, N^2, k)` array) | 5.1x | byte-identical (`tests/test_sparse_edges.py`) |
| goal membership via set, not list scan (was O(literals x goal)) | 2.05x on featurization (12.5 -> 6.1 ms/state) | byte-identical |
| O(1) object positions + grounding-call dedup | folded into the above | byte-identical |
| sorts keyed by cached `repr` | ~8% | byte-identical |
| one fancy-index scatter instead of per-feature numpy scalar writes | 16% on featurization (6.8 -> 5.7 ms/state) | `graph_fingerprint.py`, 400 states / 5 domains |
| test-mode metadata-only startup | 8-domain startup 95s -> 18s, RSS 16 GB -> 0.9 GB | coverage unchanged |
| parallel rollout workers | 2.1x over batched (A40, 16 cores) | 12/12 parity cells |
| env construction inside the workers | 12.3% (see below) | 12/12 parity cells |

### Env construction in workers, isolated A/B (A40, 50 problems, 16 workers)

| | env setup | total |
|---|---|---|
| before | 45.01s, 44.59s | 245.0s, 246.5s |
| after | 5.59s, 5.66s | 217.4s, 213.5s |

**-39.2s of setup, -30.3s of total (12.3%).** About 9s returns as extra
rollout cost, most likely memory locality: 16 workers each allocate their
own envs instead of sharing already-faulted copy-on-write pages.

This scales with problem count, because env construction is O(N) (~0.9s per
problem serially) while the rollout has a fixed 500-round component and the
batched forward pass amortises as N grows. Setup was ~15.6% of the total at
20 problems and 18.2% at 50. On Blocks (200 test problems) serial setup
would be ~180s.

## Worker count

**H100 node, 32 cores, visitall 50 problems** (the definitive curve):

| workers | 0 | 2 | 4 | 8 | 16 | 25 | 32 |
|---|---|---|---|---|---|---|---|
| total | 389.2s | 234.6s | 159.8s | 118.3s | **104.6s** | 110.6s | 103.5s |
| graph build | 242.2s | 136.6s | 84.9s | 56.1s | 47.4s | 52.6s | 45.3s |

Graph build scales 5.3x; the total plateaus at ~104s from 16 workers on, so
**16 is the operating point** - beyond it you buy ~1% and would do better
spending those cores on a concurrent run. The 25-worker dip is load
imbalance (50 problems into 25 workers leaves an awkward remainder as
problems finish; 16 and 32 divide 50 more gracefully).

`forward pass` is flat at ~28s across every row, as it must be - worker
count does not touch the GPU. Useful as a sanity check on the profiler.

Even at 32 workers graph build is still the largest bucket (45%, against
forward pass at 27%): 500 rounds with a shrinking active set cannot
saturate that many workers.

**A40 node, 16 cores, visitall 50 problems** - same curve, same knee, the
whole thing shifted by the host CPU gap:

| workers | 0 | 2 | 4 | 8 | 16 | 25 | 32 |
|---|---|---|---|---|---|---|---|
| total | 623.4s | 399.6s | 285.6s | 223.3s | **215.9s** | 220.2s | 217.8s |

Both hosts plateau at 16 and the A40 is uniformly ~1.7-2x slower, which is
the single-thread host CPU difference showing up across a whole curve
rather than one point. Note 25 and 32 exceed the 16 available cores here
and are clamped, so those two columns are really "16" repeated - useful
only as a noise estimate (215.9 / 220.2 / 217.8 puts run-to-run spread at
about 2%).

**A40 node, 16 cores, visitall 20 problems** (too few problems to fill the
workers, which is the point):

| workers | 0 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| graph build | 114.1s | 64.7s | 41.2s | **29.0s** | 38.3s |

Here 16 is worse than 8: a worker idles once its own problems finish. Rule
of thumb:

    workers ~ min(available cores, problems / 2)

`configured_workers()` caps at the affinity mask, so an over-large setting
is clamped rather than harmful. On a 2-core allocation the whole pool is
worth ~5%.

**Intra-run workers and concurrent runs compete for the same cores.** When
running many seeds at once, divide the worker count down or drop it.

## Tried and rejected (with the measurement that killed it)

- **PyG conversion inside the workers.** Looked like a free 9%; graph build
  went 65s -> 631s. Only numpy may cross the pipe: torch installs a
  `ForkingPickler` that relocates every tensor into its own shared-memory
  segment, so each graph costs ~14 file descriptors and mmaps.
- **A stateless featurization pool** (ship `(state, groundings)` to
  workers). A pddlgym state pickles in 4.59ms against ~5.7ms to featurize
  one, so serialisation would be 65% of the work. Hence workers own
  problems, not tasks.
- **Building torch tensors directly instead of numpy.** Targets `pyg
  convert` (2.8% at the time) and torch has higher per-op Python overhead
  than numpy on small arrays.
- **Threading.** Featurization is dict/list/object manipulation and holds
  the GIL. Python 3.13's free-threaded build would work but needs
  free-threaded wheels for torch, PyG, torch_scatter and pddlgym.
- **Caching `repr` on `Literal`.** pddlgym already caches `_str` and `_hash`
  at construction. The cost was call *count*, not call *cost*.

## Correctness fixes that cost nothing (measured, not assumed)

- **Batched decoder row→graph map** (2026-09-05, cn-gpu5 H100,
  `configs/ab_visitall.yaml`, `visitall_ipcc:50`, batched, 8 workers).
  Replacing the fixed stride with `n_parameters`-derived offsets adds a
  `cumsum` and two elementwise ops on a length-B vector once per decode,
  plus one `minimum`+add per parameter slot, against one `arange` per slot
  removed. Measured: `forward pass` (the only bucket it can touch)
  93.39s -> 93.02s, total 255.2s -> 249.3s, coverage 35/50 both runs, plan
  quality identical to 16 digits. The 6s of "speedup" is `graph build` +
  `pyg convert` (94.8 -> 92.2, 31.8 -> 29.5) — page-cache warmth from the
  first run, not the change. Recorded because the alternative to measuring
  was declining a correctness fix on a guess about its cost.

## Sharding and CPU-only nodes (2026-12-05, dgx2, Xeon 8168, V100)

Rovers held out (p2_loo_jc_no_rovers, epoch 100), 50 Val-OOD problems that
all run the full 500 steps; `GABAR_PROFILE_BATCH=1`. Logs:
`logs/evalbench_*` and `logs/evalbench2_*` (script: one `main.py` per shard
via `--starting-test-number`/`--num-test-problems`, run concurrently).

| setup | wall | forward pass |
|---|---|---|
| 1 process, 18 CPUs, 16 workers, CPU | 1252 s | 1057 s (87%) |
| 1 process, 34 CPUs, 32 workers, CPU | 1753 s | 1402 s |
| 1 process, 34 CPUs, OMP_NUM_THREADS=16, 16 workers | 1189 s | |
| 1 process, V100, 16 / 32 workers | 2219 / 2209 s | 2035 / 1888 s |
| 4 shards x (OMP 12, 3 workers), 64 CPUs | 420 s | |
| 8 shards x (OMP 6, 1 worker), 64 CPUs | 376 s | |
| 16 shards x (OMP 3, 0 workers), 64 CPUs (13 used) | **256 s** | |
| 25 shards x 2 problems (OMP 2, 0 workers), 64 CPUs | **221 s** | |

- When rollouts are long (looping zero-shot policies), the FORWARD PASS is
  80-93% of the time; graph build (what the workers parallelise) is 4-6%.
  That is why workers plateau and why sharding wins: smaller batches per
  process and one process per few cores use the CPUs far better.
- The V100 is ~1.8x SLOWER than CPU here: the decoder is many small
  per-step ops (launch overhead). The old "137 s GPU vs 135 s CPU" row
  (RUNBOOK) predates the --device fix (CLAUDE.md hazard 15) and is invalid.
- Returns flatten past 16 shards: 25 shards (2 problems each) gained only
  14% over 16 (job 22226404; asked for 32, but a hand-rolled split of 2 per
  shard covers 50 in 25 - use tools/shard_plan.py, never hand-roll).
- More workers than ~16 in one process is slower (1753 vs 1252 s): workers
  and PyTorch's intra-op threads (default = all cores) oversubscribe.

## Recommended settings

    GABAR_BATCH_EVAL=1 GABAR_FEATURIZE_WORKERS=16

16 rather than "all cores": the curve above plateaus there, and spare cores
are better spent on a concurrent run than on the 1% past the plateau. Use
fewer when the test set is small (`min(cores, problems / 2)`) or when
several runs share the machine. No determinism flag. Add `GABAR_PROFILE_BATCH=1` for the bucket breakdown.

## Verification

Re-run the full parity matrix whenever `_state_to_graph_ltp`,
`_greedy_step_single` or the decoder changes - batch and pool would both
inherit such a bug and agree with each other:

    POOL_WORKERS=16 bash tools/parity_matrix.sh configs/ab_visitall.yaml "visitall_ipcc:20" check

For anything else the 4-run check suffices:

    POOL_WORKERS=16 HARNESSES="batch pool" DEVICES=gpu bash tools/parity_matrix.sh ...

For featurizer changes specifically, `tools/graph_fingerprint.py` proves
byte-identity directly. Always run it against itself first (same code, two
invocations): a tool whose own rollouts drift reports avalanche mismatches
that look like a broken refactor.

## Regression tolerance (2026-12-05)

`tools/eval_regression.sh` is meant to run on any node. Its golden traces
were made on a dgx2 CPU allocation (job 22227199, OMP 4). The same three
fixtures were re-run on four other setups and compared step by step
while the two rollouts stayed aligned:

| setup | max abs score diff (scores ~10-40) | action-order changes | outcomes |
|---|---|---|---|
| dgx2 V100 GPU | 6.5e-5 / 6.5e-5 / 2.4e-4 (visitall / logistics / rovers) | 0 | identical |
| A40 GPU (cn-s-4) | 7.3e-5 / 6.8e-5 / 5.1e-4 | 0 | identical |
| AMD EPYC CPU (cn-v-1) | 5.0e-5 / 6.5e-5 / 1.9e-4 | 0 | identical |
| dgx2 CPU, OMP_NUM_THREADS=1 | 2.9e-5 / 2.3e-5 / 8.2e-5 | 0 | identical |

The smallest top-2 score margins in the fixtures are 5.4e-5 (logistics),
2.8e-3 (visitall) and 3.8e-3 (rovers), i.e. logistics has steps whose
margin is within hardware drift and CAN fork on some machine. The checker
(tools/eval_regression_check.py, REGR_TOL default 1e-2 = 20x the worst
drift) therefore excuses a difference that starts at a near-tie and fails
only on one that no near-tie explains (pinned by
tests/test_eval_regression_check.py).
