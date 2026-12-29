# CLAUDE.md — Project North Star

**Read this before writing or changing any code in this repo.**

Every line of code in this project exists to test one of the five hypotheses in
§3. Before adding code, identify which claim it serves. If it serves none, it
does not belong here (see §8, rule 1).

---

## 1. What this repo is

This repo contains **GABAR** (GrAph neural network Based Action Ranking,
NeurIPS 2025): a learned, search-free policy for classical planning. GABAR
converts a PDDL state into an action-centric graph, encodes it with a GNN
(edge/node/global updates + attention), and decodes a grounded action
`(schema, o1..on)` with a GRU that picks the schema, then each parameter
autoregressively. It trains per domain on optimal plans from small instances
and generalizes to much larger instances of the *same* domain.

GABAR's published takeaways: (a) putting ground actions in the graph is
essential (GABAR-ACT ablation), (b) conditional decoding of parameters is
essential (GABAR-CD), (c) ranking actions beats learning value functions
(GABAR-RANK).

**The new project extends GABAR from domain-specific to domain-agnostic.**

### 1.1 The live module map (verified 2026-07 by tracing imports and calls)

The repo contains more files than this; everything not reachable from this
map is legacy (§1.2). Cite files and function names only — line numbers rot
(§8, rule 9).

```
main.py                            ← THE entry point (__main__): arg parsing,
 │                                   multi-domain harness, data section, training,
 │                                   run_tests loop, held-out zero-shot eval
 ├─ ploi/argparsers.py             get_ploi_argument_parser (--domains,
 │                                   --heldout-domains, --test-domains,
 │                                   --featurization, --num-models-to-test,
 │                                   --test-model-metrics; --all-problems is
 │                                   added inside main.py) + apply_config_defaults
 │                                   (--config YAML layer with base: inheritance:
 │                                   constants < base < experiment YAML < CLI)
 ├─ ploi/constants.py              defaults for every flag
 ├─ ploi/datautils_ltp.py          THE data file: plan collection + per-problem
 │                                   cache (collect_training_data), unified-cache
 │                                   orchestration (process_pddl_to_graphs), graph
 │                                   construction (_create_graph_structure_ltp,
 │                                   _state_to_graph_ltp), PyG conversion.
 │                                   Edge features accumulate in `_EdgeSlice`
 │                                   (one sparse {(sender,receiver): {feat: v}}
 │                                   map per parameter position), NOT a dense
 │                                   (arity, N, N, k) array - see §1.4 contract 6.
 │                                   GABAR_PLAN_TIMEOUT (default 900 s) is the
 │                                   LAMA budget per problem; planning failures
 │                                   are NOT cached, so every later run
 │                                   re-plans them (p3 jobs set it to 1)
 ├─ ploi/multidomain.py            multi-domain helpers: parse_domain_arg,
 │                                   merge_feature_metadata, merge_action_spaces (C1)
 ├─ ploi/structural.py             structural featurization: StructuralMap,
 │                                   build_structural_metadata (C1/C2)
 ├─ ploi/parallel_rollout.py       OPT-IN parallel featurization for the batched
 │                                   evaluator (GABAR_FEATURIZE_WORKERS=N):
 │                                   RolloutWorkerPool forks N workers, each
 │                                   OWNING a disjoint subset of problems, so
 │                                   env/state/monitor/result/node_to_objects
 │                                   never cross a process boundary (a pddlgym
 │                                   state pickles in ~4.6ms; a graph in
 │                                   ~0.05ms). Both paths call the SAME
 │                                   _featurize_one/_step_one closures. Off by
 │                                   default; the serial path stays the parity
 │                                   reference and is used whenever
 │                                   GABAR_TRACE_SCORES is set
 ├─ ploi/fast_actions.py           OPT-IN (GABAR_FAST_ACTIONS=1): ActionEngine,
 │                                   applicable actions and successor states by
 │                                   joining preconditions over an index of the
 │                                   state's facts, updated per step. Replaces
 │                                   pddlgym's one-off grounding of the whole
 │                                   task + per-state filter; pddlgym still
 │                                   parses and holds the state. install(env)
 │                                   patches one env instance
 ├─ ploi/fast_graph.py             OPT-IN (GABAR_FAST_GRAPH=1): GraphBuilder, one
 │                                   per problem, incremental graphs byte-identical
 │                                   to _state_to_graph_ltp in every featurization.
 │                                   A change to _state_to_graph_ltp or to a
 │                                   lifted_layer edge/feature MUST be mirrored
 │                                   there (tests/test_fast_rollout.py fails if not).
 │                                   Covers 'settle' and the rp/gr/gp columns
 │                                   (_planning_features); they reached main code
 │                                   on another branch and were silently absent
 │                                   until the 2026-12-29 merge
 ├─ ploi/ipc2023.py                registers PDDLEnvIpc2023_<d>{,ValId,ValOod,Easy,
 │                                   Medium,Hard}-v0 with gym (pddlgym fork untouched),
 │                                   parses a problem only when it is used, and gives
 │                                   the published plan lengths. Imported by
 │                                   datautils_ltp, so every tool sees the names
 ├─ ploi/fast_relaxed.py           OPT-IN (GABAR_FAST_RELAXED=1): FF's relaxed plan
 │                                   for --relaxed-plan models, equal to pyperplan's
 │                                   INCLUDING which of several equally good plans
 │                                   it returns (models were trained on that one: a
 │                                   correct FF with other ties differed in 164 of
 │                                   242 Spanner states). Keeps pyperplan's orders
 │                                   of operators, effects and facts; do not "clean
 │                                   up" its set operations. Called from
 │                                   relaxed_plan.relaxed_info / state_info
 ├─ ploi/lifted_layer.py           lifted domain layer + binding layer (5.4/5.5):
 │                                   build_lifted_spec / build_lifted_metadata,
 │                                   lifted_node_keys, add_lifted_node_features,
 │                                   add_lifted_layer_edges. Featurizations
 │                                   'joint_lite' (GADAR-BIND), 'joint'
 │                                   (full GADAR), and 'joint_chain' (joint +
 │                                   build_chain_spec / schema_goal_distances
 │                                   chaining edges, add_chain_node_features
 │                                   goal features, add_grounded_effect_edges);
 │                                   binding edges are added in
 │                                   _get_precondition_satisfaction_position.
 │                                   TYPE COMPILATION (all three modes):
 │                                   build_lifted_spec turns each declared PDDL
 │                                   type into a unary static predicate with one
 │                                   'pre' occurrence per typed slot
 │                                   (spec['type_preds'], spec['type_occ']);
 │                                   add_type_edges links objects to their type
 │                                   symbol ['has_type'].
 │                                   COMPONENT ABLATIONS (C2): _MODE_COMPONENTS
 │                                   maps every mode to the subset of
 │                                   {bind, chain, eff, goal} it switches on;
 │                                   'jc_no_<c>' = joint_chain minus one,
 │                                   'jc_only_<c>' = joint plus one, all at
 │                                   joint_chain WIDTHS (removed columns stay
 │                                   zero). spec_components / has_occurrence_
 │                                   nodes are the only mode tests (effects are
 │                                   read through structural.op_literals: a
 │                                   one-effect schema is a bare Literal, and a
 │                                   negative precondition is role 'npre':
 │                                   pre+del columns on its occurrence, chain
 │                                   edges through it swapped); 'bind',
 │                                   'eff', 'goal' are applied in
 │                                   _state_to_graph_ltp, 'chain' in
 │                                   add_lifted_layer_edges. NOTE joint_lite
 │                                   has NO occurrence nodes and NO binding
 │                                   edges; the rung with binding and without
 │                                   chain is 'joint' (§1.5 hazard 10).
                                   'joint_chain_settle' (Blocks deep dive,
                                   2026-12-07, opt-in): joint_chain + one node
                                   column 'goal_settled_obj' from
                                   goal_settled_objects - the goal-support
                                   closure (an object is settled when its goal
                                   atoms, as first argument, hold and their
                                   other arguments are settled: Blocks'
                                   well-placed, transport's delivered). Own
                                   widths, caches, checkpoints
 ├─ ploi/relaxed_plan.py           --relaxed-plan (2026-12-09, opt-in, keyed 'rp',
 │                                   caches '_rp'): FF's delete-relaxed plan via
 │                                   pyperplan (grounded once per problem; a
 │                                   problem file is written from the state, the
 │                                   domain file comes from register_env at every
 │                                   pddlgym.make). Adds rp_schema_helpful +
 │                                   log-spaced goal hAdd buckets (node) and a
 │                                   per-slot rp_helpful schema-object edge bit,
 │                                   appended to ANY featurization's metadata
 │                                   (add_rp_columns; hook in _state_to_graph_ltp).
 │                                   REQUIRES PYTHONHASHSEED=0 (pyperplan breaks
 │                                   ties in hash order; it raises otherwise).
 │                                   The no-learning control is
 │                                   tools/random_policy_baseline.py --policy helpful
 ├─ ploi/modelutils_ltp.py         HeteroGNN_global encoder; GNN_GRU decoder
 │                                   (compute_action_scores / compute_object_scores).
 │                                   Beam decoders: beam_search_v2 (one graph),
 │                                   beam_search_parallel (batched),
 │                                   beam_search_parallel_constrained (batched,
 │                                   GABAR_CONSTRAINED_DECODE=1: each slot limited
 │                                   to objects some applicable grounding puts
 │                                   there; one allowed map per graph in
 │                                   model._decode_allowed_batch, built in
 │                                   _run_learned_model_batch._featurize_one so
 │                                   rollout workers carry it). Candidate lists
 │                                   identical to beam_search_v2's constrained
 │                                   ones (GABAR_CHECK_PARALLEL_BEAM, 0
 │                                   mismatches on Rovers, 2026-11-27)
 │    └─ ploi/attention_layer.py   attention via torch-scatter scatter_softmax
 ├─ ploi/ablations.py              GNN_non_CD, GNN_non_AG_CD, GNN_Val
 ├─ ploi/traineval.py              training loops — live:
 │                                   train_model_graphnetwork_ltp_batch_allows_both
 │                                   (main ablations) / ..._ltp_batch_val (val)
 ├─ ploi/model_checkpointing.py    ModelManager — checkpoints keyed by
 │                                   train_env_name + seed + hyperparameters.
 │                                   A directory name past 255 bytes (13-domain
 │                                   p3 keys) gets its MULTI- domain list
 │                                   replaced by count + sha1; shorter names
 │                                   are unchanged
 ├─ ploi/run_planner_with_ltp_v2.py  live test path: PlannerTester.test_planners →
 │                                   _run_learned_model → _run_greedy_search →
 │                                   convert_state_and_run_model (self-contained)
 ├─ ploi/run_planner_with_ltp_v1.py  live ONLY as the source of main.py's
 │                                   _create_planner import (→ ploi/planning FD)
 ├─ ploi/test_utils.py             PlannerConfig, PlannerType, metrics,
 │                                   log_model_metrics (defined 2×; last wins)
 ├─ ploi/planning/                 FD wrapper (fd.py, pddl_planner.py, validate.py)
 └─ ploi/baselines/exp_{1,2,3}/    external baselines, only via --exp-baseline* flags
configs/                           one YAML per paper experiment (--config);
                                   suite files are deltas over _common.yaml
                                   (base: key); README.md maps configs to claims
tools/analyze_results.py           aggregates the results_*.json dumps main.py
                                   writes after testing into one table/CSV
ONBOARDING.md                      for someone arriving from GABAR: what is
                                   unchanged, what is new and optional, and
                                   the four behavioural/compat gotchas
                                   (checkpoint key, executor RNG, refused
                                   bare invocation, cache layout)
PERFORMANCE.md                     measured evaluation timings per machine,
                                   the optimization chain with its
                                   verification, worker-count scaling,
                                   recommended env vars, and the things
                                   tried and rejected with the measurement
                                   that killed each
ENGINEERING.md                     consolidated improvement history since
                                   2026-07 (featurizer, harness, storage,
                                   configs, checkpoints, verification,
                                   observability) + the distilled
                                   principles list, written to be liftable
                                   into sibling projects
.claude/skills/research/           the research-process skill (/research):
                                   how to read results (failure patterns
                                   F1-F5), select ideas under finite time,
                                   pre-register experiments, start a new
                                   research stream, and record rejections
                                   with epistemic status. Evidence base in
                                   references/casebook.md - update both
                                   together when an episode teaches a new
                                   lesson
tools/graph_fingerprint.py         hashes every array of every featurized
                                   graph over seeded rollouts; record before a
                                   featurizer change, record after, --compare.
                                   The byte-identity gate for refactoring
                                   _state_to_graph_ltp. ALWAYS run it against
                                   itself first (same code, two invocations):
                                   a tool whose own rollouts drift reports
                                   avalanche mismatches that look like a
                                   broken refactor. It sorts groundings by
                                   repr for that reason - `all_ground_literals`
                                   returns a set, so list order follows
                                   PYTHONHASHSEED and changes per launch
tools/parity_matrix.sh             batch-vs-sequential parity across
                                   {cpu,gpu} x {det,nodet}: runs 8 configs,
                                   compares traces (--action-only: forked or
                                   not) and final coverage per cell.
                                   POOL_WORKERS=N adds a third harness
                                   (batched + N rollout workers), compared on
                                   outcomes (tracing is off with workers)
tools/bench_featurize.py           times state_to_graph_wrapper on real
                                   rollout states, no model/training needed;
                                   the before/after harness for featurization
                                   changes (reads graph_metadata from a sidecar)
tools/grid_status.py               the leave-one-out grid from models/
                                   alone: an 8x3 table of (held-out fold x
                                   UNION/BIND/GADAR) with checkpoint counts,
                                   complete-ladder count, and the configs still
                                   to run. The fold is inferred from the
                                   directory name, which lists the TRAINING
                                   domains - the absent one is the fold. A cell
                                   needs >=20 checkpoints (--min-ckpts): every
                                   real 500-epoch run here has 34-62, runs
                                   killed early had 7 and 13, and the directory
                                   exists from the moment a run starts. Reads
                                   no cluster state, so it answers "how much of
                                   the paper exists" from the login node.
                                   checkpoint_counts() is imported by
                                   eval_status.py - one definition of trained
tools/eval_status.py               which configs have been EVALUATED, from
                                   the dump main.py writes to
                                   cache/results/<expid>/results_*.json -
                                   NOT from the file existing. States: done /
                                   partial (names the missing metrics and
                                   cells) / empty (a dump with no results: the
                                   checkpoint key did not resolve, which
                                   main.py logs as a warning and exits 0 on) /
                                   stale (older than --since, default
                                   20260905, the mixed-arity fix: earlier
                                   numbers are wrong, not merely old) /
                                   missing. Defaults to the three PAPER rungs
                                   (union, joint_lite, joint_chain); `joint`
                                   and `structural` are cut internal rungs
                                   (--all-rungs includes them). A config
                                   whose TRAINING is still live (marker + log
                                   written within --stale-min, default 90) is
                                   `training` and held back: evaluating it
                                   picks the best checkpoint so far, and since
                                   `done` is sticky that half-trained number
                                   would become the reported one. A marker
                                   with a quiet log is a dead run and IS
                                   offered - those partial models are usable.
                                   A config with fewer checkpoints than
                                   grid_status's threshold is `untrained` and
                                   also held back: that covers configs QUEUED
                                   behind a live run (no marker yet) and
                                   1-3-checkpoint stubs left by killed runs,
                                   which would otherwise evaluate, read as
                                   `done`, and never be re-run. The threshold
                                   comes from grid_status.checkpoint_counts,
                                   so the two tools cannot disagree. A config
                                   whose EVAL is in flight (logs/eval_<name>*
                                   written within --eval-quiet-min, default
                                   30, and no `Results written to` line yet)
                                   is `evaluating` and held back, so a second
                                   eval_all.sh cannot evaluate it twice.
                                   --list-missing prints the config paths,
                                   which eval_all.sh consumes to skip finished
                                   work on a relaunch
tools/zeroshot_domains.py          prints a LOO config's zero-shot
                                   --test-domains (the test_domains entries
                                   whose domain is not in `domains`), exit 1
                                   if none. Used by eval_queue.sh's
                                   ZERO_SHOT_ONLY=1
tools/crossfold_select.py          the paper's test-blind zero-shot rule:
                                   for fold d, the epoch maximizing MEAN
                                   hard-split zero-shot coverage over the
                                   other folds of the same rung (ties ->
                                   earliest; only epochs every other fold
                                   has). Reads the EXPID_SUFFIX=_epochs
                                   periodic sweep. Also prints the MEAN over
                                   all swept epochs - selection-free, and the
                                   statistic to compare ablations on, since
                                   single-checkpoint zero-shot coverage swings
                                   0<->74 within 50 epochs. --split train for
                                   the training-scale instances. Any
                                   loo<N>_<rung>_no_<fold> expid is picked up
                                   (ablation rungs included). Prints the
                                   oracle (best-on-test) beside it, labelled
                                   NOT reportable. Pinned by
                                   tests/test_crossfold_select.py
tools/indomain_table.py            Table 2: in-domain test coverage of the
                                   multi-domain models (LOO mean over the 7
                                   folds that trained on the domain, all8_*,
                                   single-domain sd_joint_chain_*). Each cell
                                   from the newest dump that HAS it, since
                                   zero-shot-only dumps hold no in-domain
                                   cells; pre---since dumps are ignored. A
                                   metric's cell left EMPTY because its
                                   checkpoint was already tested under an
                                   earlier metric (dumps before 2026-11-13) is
                                   recovered from that metric of the SAME dump;
                                   `NOTE STALE` lines name cells that still
                                   come from an older dump. --missing
                                   lists the trained loo8 union/joint_lite
                                   configs with no in-domain cells yet.
                                   --rungs a,b,c tabulates arbitrary
                                   featurizations (the ablations); --folds
                                   restricts every column to the same folds
tools/random_policy_baseline.py    non-learned baselines under the learned
                                   policy's executor, config test-domains
                                   syntax (incl. @train), no model/training:
                                   --policy random (the zero-shot floor),
                                   achieve (prefer actions adding an open goal
                                   atom), features (rank by the hand-coded
                                   goal information of the chain layer alone:
                                   achieves > no goal deletion > schema goal
                                   distance > goal-relevant arguments; the C2
                                   control for "is anything learned"). Scorers
                                   pinned by tests/test_rule_baselines.py
tools/audit_featurizer.py          the lifted featurization against the PDDL
                                   TEXT: its own s-expression reader recomputes
                                   every schema's occurrences, static-ness, and
                                   per state the binding / effect / chain /
                                   goal / type edges, and compares them with
                                   the graph. Exit 1 on a mismatch; WARNs name
                                   constructs the representation cannot express
                                   (quantifiers, disjunction, a parameter in no
                                   precondition, supertypes) and each domain's
                                   featurizer version is printed.
                                   Exists because mocks and the byte-identity
                                   gate both missed the dropped single-effect
                                   schemas: neither compares with the domain.
                                   Run it on any NEW domain before trusting a
                                   number on it (campaign gate_audit_featurizer)
tools/check_fast_rollout.py        GABAR_FAST_ACTIONS / GABAR_FAST_GRAPH against
                                   the installed pddlgym and the reference graph
                                   builder: actions, next states, every array,
                                   every featurization incl. the relaxed-plan /
                                   goal-regression / goal-protect columns,
                                   reverts included. Run on
                                   the machine that evaluates before setting
                                   either switch (campaign gate_fast_rollout)
tools/golden_rollouts.py           THE regression gate for everything deterministic
                                   between two network calls: 20 recorded action
                                   sequences for each of 18 domains (tests/golden/
                                   rollouts), recorded with a39fc06, the code before
                                   any speedup: every state's facts, applicable
                                   actions, goal, relaxed plan, graph hashes.
                                   `check` replays them per switch and must be run
                                   after ANY change to env stepping, featurizer or
                                   relaxed plan (campaign gate_golden_rollouts).
                                   NEVER re-record to make it pass: a difference
                                   means trained models see other inputs. The PDDL
                                   is embedded, so it runs on any pddlgym; `record
                                   --domain X --repo <old checkout>` adds a domain
tools/profile_rollout.py           ms per rollout step by component, for the
                                   reference, each speedup alone, and all, with
                                   GABAR's and GADAR's features; any domain/
                                   problem file. A new speedup adds an arm here.
                                   Time the network with --device cuda:0
logs/blocks_dive/                  the Blocks deep dive (2026-12-07): rollout
                                   dumps (GABAR_ROLLOUT_DUMP=1 adds each
                                   executed action, its proposal rank, -1 =
                                   revisit fallback, and the top-5 proposals to
                                   the GABAR_GOAL_PROGRESS record), classify.py
                                   (moves vs well-placedness), destroy_by_height
                                   .py, plan_quality.py. Test-time probes:
                                   GABAR_TEST_ROUNDS=N (main.py run_tests: the
                                   weight-shared encoder runs N rounds) and
                                   GABAR_GLOBAL_AGG_REF=n,e (GlobalModel: sums
                                   rescaled to a reference graph size). Findings
                                   in campaign/reports/blocks_dive.txt
tools/all3_status.py               the full-representation study (2026-12-09:
                                   settled flag + relaxed plan + goal
                                   regression; configs dive_loo_all3_*,
                                   dive_sd_all3_*, dive_all8_all3): training
                                   state and held-out / in-domain results per
                                   run from local files; embedded in the
                                   dashboard by campaign_dashboard.py (the
                                   'study' table). tools/all3_sync.sh copies
                                   account 2's logs + result jsonl (traces
                                   stripped) to logs/blocks_dive/acct2/ first.
                                   The all3 configs test with a 1000-STEP cap
                                   (2026-12-10): a rollout's first 500 steps are
                                   identical to a 500-step run (209/210 problems
                                   same outcome and length), so all3_status
                                   reports success within 500 steps as the
                                   number and the 1000-step one beside it.
                                   One record per (snapshot, problem); band
                                   records of a since-rebuilt band are dropped.
                                   campaign/jobs/all3_final.sh (afterany on each
                                   fold's training job) evaluates only the final
                                   snapshot and the loss rule's pick
                                   (select_checkpoint --log <training log>) via
                                   p4_peek.sh PEEK_TAG=final [PEEK_SEED=11] ->
                                   logs/zs_progress/<cfg>[_s11]_final.jsonl
logs/blocks_dive/full_tables.py    the ICAPS-27 paper's tables for the full
                                   representation (GADAR = joint_chain_settle +
                                   relaxed plan + goal regression; the old
                                   joint_chain system is GADAR-CHAIN, macro
                                   \gchain, in paper_tables.py's ladder/typed
                                   rows): zeroshot_main.tex (hard band, 2-seed
                                   means, loss rule, 500 steps), zeroshot_full_
                                   <all3|all3t>_<loss|final>_<500|1000>.tex
                                   (per seed + FF rule) and indomain_main.tex
                                   (+ easy/, medium/). In-domain GADAR cells read
                                   the loss-rule snapshot's eval_sd_all3_* /
                                   eval_all8_all3_* records, COMPLETE bands only
                                   (all3_status._results(min_n=50): a band still
                                   being evaluated otherwise reads as a
                                   percentage of the problems done so far)
campaign/jobs/zs_progress.sh       zero-shot failure analysis per LOO fold:
                                   all snapshots on the held-out domain's
                                   @val_id/@val_ood + the selected one on its
                                   bands, with GABAR_GOAL_PROGRESS=<jsonl>
                                   (opt-in, ploi/run_planner_with_ltp_v2.py
                                   _goal_progress: per problem the most goal
                                   atoms ever true at once - near miss vs no
                                   progress). tools/zs_progress_summary.py
                                   tabulates logs/zs_progress/*.jsonl
tools/eval_regression.sh           evaluation regression test: 3 pinned
                                   fixtures (Visitall solved, Logistics multi-
                                   step, Rovers looping) run 4 ways - seq,
                                   batch, batch+workers, sharded - checked by
                                   tools/eval_regression_check.py: score traces
                                   seq/shard vs batch and golden vs batch,
                                   per-problem outcomes vs batch and golden
                                   (tests/golden/eval_regression.json + the
                                   golden batch traces *.trace.gz). TIE-AWARE,
                                   so it runs on ANY node, CPU or GPU: a
                                   difference that starts at a near-tie
                                   (scores within REGR_TOL 1e-2; measured
                                   cross-hardware drift <= 5.1e-4, PERFORMANCE
                                   .md) is an excused fork; only one no tie
                                   explains fails (tests/test_eval_regression_
                                   check.py). Run after ANY change to the
                                   executor, decoder, featurizer or eval
                                   parallelism. tools/shard_plan.py is the one
                                   way to split N problems into shards (tests/
                                   test_shard_plan.py); never hand-roll
tools/check_ablation_modes.py      on real pddlgym states: every C2 ablation
                                   mode zeroes exactly its own component's
                                   feature columns and matches joint_chain on
                                   all others. Run before ablation training
tools/install_splits.py            the 2026-11 evaluation protocol's splits:
                                   picks 50 problems per split from the
                                   tools/build_splits.py candidates (LAMA-
                                   solved only, Spanner test bands excepted;
                                   round-robin over sizes, existing test
                                   problems first within a size), installs
                                   <dom>_val_id/_val_ood/_test_easy/_medium/
                                   _hard in the pddlgym fork (registered in
                                   pddlgym/__init__.py, _PROTOCOL_SPLITS), adds
                                   Spanner's ext_ 8-nut training problems,
                                   writes the typed Grid/Logistics twins, and
                                   records every file in
                                   campaign/reports/splits_manifest.json.
                                   main.py reads a split as `<dom>@<split>`
                                   (ploi.test_utils.split_env_suffix).
                                   Gripper candidates must have ONE robot
                                   (2026-12-09, user): the pool's 5-13-robot
                                   problems were 12/50 easy and 25/50 medium,
                                   so the bands measured agent count (1-robot
                                   100%, multi-robot ~0% for every model).
                                   tools/rebuild_gripper_bands.py generated
                                   the replacements (run the generator on
                                   cn-e03: it fails silently on some share
                                   nodes, and LAMA does not run on cn-a22);
                                   the old folders are *.old_<stamp>.
                                   campaign/jobs/regripper.sh re-tests a p2
                                   config's selected epoch on the new bands
                                   into its _final dir
tools/install_ipc2023.py           the whole IPC 2023 learning track as domains of
                                   their own, ipc2023_<d> (ten; C1 evaluation of
                                   GABAR, later GADAR): train / val_id / val_ood
                                   from training/easy ONLY, _test_easy/_medium/
                                   _hard = the 900 benchmark problems. Writes
                                   data/ipc2023 (not in git), checked against
                                   campaign/reports/ipc2023_manifest.json, plus
                                   reference_steps.json (best published plan
                                   lengths). NOT the <d>_ipc23 training domains
                                   below, whose Val-OOD is from testing/easy.
                                   Configs: _ipc2023.yaml, ipc2023_gabar_<d>.yaml.
                                   Jobs: campaign/jobs/ipc2023_{collect,train,
                                   eval}.sh. Full GADAR cannot run on Ferry,
                                   Satellite, Childsnack yet (pyperplan does not
                                   read negative preconditions)
tools/ipc2023_eval.py              runs / tabulates (--table) that evaluation:
                                   --epoch is required (the loss rule picks too
                                   early, blocks_dive.txt 7; selection by problems
                                   solved on larger generated ones is to be built);
                                   small groups of problems, one JSON line per
                                   finished problem in logs/ipc2023/<config>/,
                                   so a second call continues; a problem without
                                   a line is `NOT RUN`, never silently a failure.
                                   Limits: --max-plan-factor x the published
                                   length and --problem-time-limit (both off
                                   outside _ipc2023.yaml; a problem is charged
                                   its own work + a share of the batched model
                                   call), GABAR_MAX_ACTIONS (applicable actions
                                   in one state). `stopped_by` says which one hit
tools/install_ext_domains.py       the six IPC-2023 learning-track domains we
                                   lack (childsnack, ferry, floortile,
                                   satellite, sokoban, transport) as EXTRA
                                   TRAINING domains <d>_ipc23 in the pddlgym
                                   fork (_EXT_DOMAINS in its __init__.py):
                                   training/easy minus every 5th (= Val-ID),
                                   Val-OOD = the 20 smallest testing/easy;
                                   testing/medium+hard never read. Rewrites
                                   only what pddlgym/the representation
                                   cannot read: grouped typed lists expanded,
                                   childsnack's constant `kitchen` compiled
                                   to a parameter + static (is_kitchen ?k).
                                   All six pass audit_featurizer. Files in
                                   campaign/reports/ext_splits_manifest.json.
                                   Feeds configs/p3_loo_jcx_no_<d> (Table 1
                                   GADAR+ext, tables/zeroshot_ext.tex);
                                   campaign/jobs/p3_{collect,smoke,second}.sh
                                   plan, size, and copy them to account 2
tools/install_big_domains.py       the BIGGER-DATA pilot (C1, 2026-12-04):
                                   per suite domain an `<d>_xl` env (pddlgym
                                   _BIG_DOMAINS) whose training folder is its
                                   training problems + test_easy/medium/hard
                                   (prefixed te_/tm_/th_; Spanner: training
                                   only, LAMA solved 0/150 of its bands) and
                                   whose _val_id/_val_ood are byte copies of
                                   the originals, so selection sees the p2
                                   validation problems. Feeds configs/
                                   p4_loo_jcbig_no_{visitall,manyblocks,spanner,
                                   miconic,logistics,gripper,grid} (no Rovers
                                   fold: its goals need 5-6-parameter actions,
                                   no training domain has more than 4)
                                   (dashboard table T1big). These models
                                   TRAINED on their training domains' test
                                   bands: never an in-domain number. Files in
                                   campaign/reports/big_splits_manifest.json.
                                   campaign/jobs/p4_collect.sh fills plans +
                                   joint_chain sidecars per env (kp3/ka6, the
                                   folds' tag); p4_train.sh = one dgxh GPU for
                                   the 2-day limit (a time-limit stop is
                                   EXPECTED: verify_runs warns, not fails, and
                                   checks snapshots only up to the last epoch);
                                   p4_eval.sh (afterany, CPU) writes
                                   campaign/reports/p4_trained/<cfg>.txt (the
                                   training done-check), then protocol_eval
                                   with MIN_SNAPSHOTS=3, then zs_progress.sh.
                                   p4_peek_cycle.sh (user, 2026-12-07): every
                                   2 h, per account, queues p4_peek.sh (Val +
                                   test bands) on each running fold's NEWEST
                                   snapshot not yet queued (logs/zs_progress/
                                   <cfg>_peek_queued.txt), then re-queues
                                   itself; campaign/STOP_PEEK or UNTIL stops it.
                                   Interim numbers, never a selection.
                                   Held in both manifests (submitted directly).
                                   The full sets need ~350-490 GB RAM; a 2-day
                                   dgxh job may have 250 GB, so the folds train
                                   on a seeded per-domain subsample
                                   (--train-state-fraction, main.py, keyed 'sf',
                                   defaulted away at 1.0; measured 2.25 GB RSS per GB of sidecar: Visitall fold 1.0 (stopped at epoch 50 on 2026-12-05 to free the H100 for Spanner, user), Blocks, Spanner, Miconic and Logistics (2026-12-06, user; gpu partition, Miconic fold peaked at 160 GB RSS on 117 GB of sidecar) folds 0.75; Miconic
                                   (added 2026-12-05, user: next most promising
                                   after Spanner's epoch-20 jump) trains on a
                                   share A40, the dgxh cap being in use;
                                   measured RSS of the Spanner fold is ~1.6x
                                   sidecar GB x fraction). Blocks and Gripper
                                   (2026-12-06, user: "use the other account")
                                   folds train on account 2 (its gpu
                                   partition for Gripper); their p4_eval jobs
                                   run on account 1 with SYNC_FROM + --begin.
                                   Grid (account 1) and the Visitall RETRAIN
                                   (account 2; the epoch-50 H100 run is in
                                   archive/) train on dgx2 V100s with 4 CPUs
                                   (training uses ~1.1 cores) for 4 / 3.75
                                   days: dgx2's per-user memory x time cap
                                   (~750 GB-days running) is the binding limit)
tools/install_val_band.py          the bigger-data runs' VALIDATION split
                                   (2026-12-06, user): the _xl Val-ID/Val-OOD
                                   sit INSIDE the xl training size range
                                   (Blocks trains on 6-9 + 11-40 blocks,
                                   Val-OOD is 10), so per training domain
                                   <d>_xl_val_band = 10 unused LAMA-solved
                                   build_splits candidates from each of easy/
                                   medium/hard (hash-checked against training
                                   and the test bands; Spanner: its Val-OOD,
                                   already above its training range).
                                   `<d>_xl@val_band` (SPLIT_ENV_SUFFIX).
                                   campaign/reports/val_band_manifest.json
main.py --mode valloss             per training domain, teacher-forced loss
                                   (= the trainer's `domain:` number, matched
                                   to 1% on p2_loo_jc_no_spanner) and top-1
                                   whole-action accuracy of every periodic
                                   snapshot on --val-split problems; loads no
                                   training graphs (traineval.eval_domain_losses)
                                   -> cache/results/<expid>_valloss/
campaign/jobs/p4_valsel.sh         both selection signals of a p4 fold on
                                   val_band: valloss + sharded coverage of the
                                   snapshots (EPOCHS=), held-out never enters.
                                   tools/valsel_compare.py tabulates loss /
                                   accuracy / coverage per snapshot beside the
                                   held-out zero-shot results, each rule's pick
                                   and its rank correlation with held-out goal
                                   progress. p4_eval.sh now runs these (and the
                                   held-out splits for every snapshot, via
                                   tools/p4_missing_epochs.py) and SELECTS
                                   NOTHING: the rule is undecided (user)
tools/make_protocol_configs.py     writes configs/_protocol.yaml (the delta:
                                   --val-protocol split, snapshot every 50,
                                   max_periodic 10, metric periodic), the 58
                                   configs/p2_*.yaml, each naming the paper
                                   table it feeds, and the 8 p3_loo_jcx_*
                                   (13 training domains) + 6 p3_collect_*
tools/select_checkpoint.py         the protocol's checkpoint rule (since
                                   2026-11-27 evening): the snapshot with the
                                   lowest mean over the TRAINING domains of
                                   each domain's Val-OOD loss relative to its
                                   own best snapshot (scale-free: raw per-state
                                   losses differ ~20x across domains), from
                                   the training log's `domain:` lines (teacher-
                                   forced), ties -> earlier. Decided by the
                                   user 2026-11-27: Val-OOD is only ~1.5x the
                                   training sizes, so its coverage saturates.
                                   `--rule hybrid` (coverage, ties -> relative
                                   loss) is ready; the ACTIVE rule is the first
                                   word of campaign/SELECTION_RULE, read by
                                   select_checkpoint, protocol_eval.sh,
                                   requalify and verify - one switch `--rule coverage`
                                   is the earlier rule (best Val-OOD coverage
                                   from the <expid>_sweep dumps), dropped
                                   because coverage saturated at 100% and the
                                   tie rule then picked epoch 50. Test-blind;
                                   zero-shot uses nothing from the held-out
                                   domain. tools/requalify_selection.py
                                   re-queues evaluations tested at another
                                   epoch. Pinned by tests/test_select_checkpoint.py
campaign/jobs/protocol_eval.sh     per p2 config: sweep (10 snapshots on each
                                   training domain's @val_ood) -> select ->
                                   test that one epoch (--test-epochs) on the
                                   bands -> cache/results/<expid>_final/.
                                   Constrained, batched decoding
tools/verify_runs.py               every FINISHED p2 run checked for having
                                   finished correctly, beyond the done-checks:
                                   final epoch reached, no NaN, Val-OOD loss at
                                   every snapshot, a result for every band,
                                   one tested epoch = the selection rule's,
                                   50 problems per band, no traceback / NO
                                   MODELS (LAMA reference failures = warning).
                                   campaign/reports/verify.json, shown per run
                                   on the dashboard. campaign/refresh_dashboard.sh
                                   = sync second account + requalify + verify
                                   + regenerate, in that order
tools/campaign_dashboard.py        the protocol campaign's state (worker
                                   status, each p2 run's epoch/ETA from its
                                   log, selected checkpoint, hard-band
                                   results, squeue, campaign/reports/
                                   dashboard_notes.json; expected finish per
                                   run, per table and overall by list-
                                   scheduling the queue on the workers, with
                                   measured per-kind durations) embedded as JSON
                                   between the TRACKER-DATA markers of
                                   ICLR27/PAPER_PLAN.html, which renders the
                                   live tracker from it; republish after
                                   running. campaign/watch_changes.sh blocks
                                   until a p2 job or gate changes state
train_test_scripts/run_config.sh   nohup-launch one config on one GPU. The
                                   log name is DERIVED from the config plus
                                   the extra flags (`--seed 12` ->
                                   logs/<cfg>_seed_12.log), so replicates and
                                   data-fraction arms separate themselves;
                                   RUN_TAG remains only for runs differing in
                                   no flag. Refuses to launch a name already
                                   alive (identical flags = identical
                                   checkpoint key = mutual eviction), and
                                   records the process GROUP in
                                   logs/<name>.running so `kill -- -<pgid>`
                                   stops the python child too
train_test_scripts/train_queue.sh  train N configs on ONE GPU, one at a time
                                   (--mode train, no evaluation). Exists
                                   because run_config.sh backgrounds each
                                   launch, so a loop over it puts every
                                   config on the GPU at once and they
                                   time-slice. Waits on logs/<name>.running,
                                   reports rc + the last 3 log lines on
                                   failure, and continues
train_test_scripts/train_then_eval.sh  per config: evaluate if its models
                                   exist, else train (train_queue.sh) then
                                   evaluate. For short single-domain runs
                                   (baseline_*) whose training state is
                                   unknown; eval device auto (cuda if usable)
train_test_scripts/queue_status.sh one line per training run: epoch/total,
                                   seconds per print interval, time left, and
                                   RUN/STALE/done. Finds runs by CONTENT (an
                                   `Epoch X/Y` line) and queues by their
                                   `train_queue:` header, so it is independent
                                   of config, flag and queue naming - log names
                                   are derived from the flags, so a
                                   name-matching version would silently miss
                                   runs launched with a different flag set.
                                   Reads only files, so it works from the login
                                   node (pgrep sees no remote processes and
                                   reports nothing, which looks identical to
                                   "everything died"). ALIVE is the LOG's
                                   mtime, not the .running marker: a killed run
                                   leaves the marker behind. Reads the print
                                   interval N out of `time(N)` rather than
                                   assuming 10, and skips the epoch-0 sample,
                                   which covers ~1 epoch plus startup.
                                   LOGS=<glob>, MAX_AGE_DAYS, STALE_MIN
train_test_scripts/campaign_status.sh  everything in flight at once, from any
                                   node: allocations (squeue), live training
                                   runs (queue_status.sh, STALE_MIN=60),
                                   the training grid (grid_status.py), eval
                                   state (eval_status.py), eval claims and
                                   which machine holds each, and FAIL / NO
                                   MODELS / tracebacks in the last 24h of
                                   logs. Owns no logic - it only calls the
                                   tools that answer each question
train_test_scripts/eval_all.sh     evaluate many configs, sized to the box:
                                   LANES = clamp(cores/16, 1, 4) concurrent
                                   eval_queue lanes, WORKERS = min(16,
                                   cores/LANES - 1) each, cores read from
                                   sched_getaffinity (nproc lies under a
                                   cgroup, and configured_workers() clamps
                                   against the affinity mask anyway). 16 is
                                   the measured plateau. Configs are split
                                   round-robin, not in blocks, so the slow
                                   union runs do not all land in one lane.
                                   Defaults METRICS=training,combined,
                                   validation NMODELS=1 and DEV=cuda:0 (the
                                   old cpu default predates the featurizer
                                   speedups; forward pass is now 36-70% of a
                                   run). Skips configs tools/eval_status.py
                                   reports as done, so a relaunch after an
                                   allocation dies resumes instead of redoing
                                   ~1h per config; REDO=1 forces. Lane logs
                                   are timestamped (logs/eval_laneN_<stamp>.log)
                                   so a relaunch cannot truncate a running
                                   lane's. It exits immediately after
                                   launching - `time` on it measures nothing;
                                   the per-config seconds are in the lane log.
                                   LANES/WORKERS overridable
train_test_scripts/eval_worker.sh  evaluation across ANY number of machines
                                   sharing only the disk: every machine runs
                                   the identical command. Each lane asks
                                   eval_status.py what is left, CLAIMS one
                                   config with an atomic `mkdir
                                   logs/eval_claims/<config>`, evaluates it
                                   via eval_queue.sh, releases, repeats, and
                                   exits when nothing is claimable. No split
                                   to plan: a late-joining machine just starts
                                   taking work, and a preempted one's claim
                                   goes stale (older than CLAIM_TTL_MIN,
                                   default 15, AND its eval log quiet 30 min)
                                   and is taken over. Sized per machine like
                                   eval_all.sh. Rare race: two lanes
                                   reclaiming the same dead claim at the same
                                   instant can both win - one duplicated eval,
                                   not a wrong number. REFUSES to start outside
                                   a SLURM allocation (no SLURM_JOB_ID: the
                                   login node) and with DEV=cuda* on a host
                                   with no usable CUDA - both checks run before
                                   anything is claimed
train_test_scripts/eval_queue.sh   ZERO_SHOT_ONLY=1 evaluates only each
                                   config's held-out domain (~1/5 the cost);
                                   IN_DOMAIN_ONLY=1 the complement: only the
                                   training domains' test splits (Table 2);
                                   EXPID_SUFFIX=_x writes to
                                   cache/results/<config>_x/ so a control or
                                   sweep pass cannot shadow the real results
                                   (eval_worker.sh and eval_status.py
                                   --expid-suffix honour both). NOTE
                                   run_tests walks the model list REVERSED:
                                   METRICS=periodic NMODELS=1 is the LATEST
                                   snapshot, not epoch 0 - take all of them
                                   (NMODELS=12) for an epoch sweep.
train_test_scripts/eval_queue.sh   run N configs through --mode test one at
                                   a time on --device cpu (evaluation is
                                   host-CPU bound, so it leaves the GPU to
                                   training; two at once oversubscribe the
                                   worker pool). Reports NO MODELS rather
                                   than failing on an untrained key
train_test_scripts/RUNBOOK.md      results-to-claims matrix, prioritized
                                   launch commands, cut order, and the
                                   two-node campaign plan (per-node core
                                   budget and seed partition)
train_test_scripts/RUNS_STATUS.md  live ledger: which runs are in flight,
                                   what each feeds, readout commands, measured
                                   floors/ceilings to compare against
tests/test_multidomain_metadata.py dependency-free unit tests: union merge,
                                   structural classes, renaming invariance
tests/test_sparse_edges.py         dependency-free unit tests: sparse edge
                                   accumulation is byte-identical to the dense
                                   array it replaced (edges, order, values)
tests/test_rule_baselines.py       dependency-free unit tests: the achieve /
                                   features scorers rank by goal achievement,
                                   goal deletion, schema goal distance and
                                   goal-relevant arguments, in that order
tests/test_indomain_table.py       dependency-free unit tests: a cell skipped
                                   as "already tested" is read from the same
                                   dump's earlier metric, a newer dump beats
                                   an older one with another checkpoint, and
                                   an unattributable cell is reported, not
                                   guessed
tests/test_fast_rollout.py         the two rollout speedups equal the reference
                                   on three small real domains, and a wrong
                                   builder is caught (skips without pddlgym)
tests/test_ipc2023.py              no test problem in training or validation, lazy
                                   problems, resuming, and that the loop detector's
                                   compact keys (difference from the first state)
                                   separate states exactly as whole states do
tests/test_golden_rollouts.py      three of the recordings, plus proof that a missing
                                   action, a missing edge and another equally good
                                   relaxed plan are each noticed (skips without
                                   pddlgym)
tests/test_checkpoint_key.py       dependency-free unit tests: every VARIED
                                   setting separates the model directory AND
                                   the config hash, and no EXISTING directory
                                   name moves (a real pre-change name from
                                   models/ is pinned verbatim). The key covers
                                   only what the suite varies; weight-changing
                                   settings outside it are guarded at startup
                                   by main.py's _assert_key_covers_variation,
                                   which refuses to train when one is moved
                                   off the suite value (GABAR_ALLOW_UNKEYED=1
                                   overrides, accepting the collision). Run
                                   this test after touching
                                   training_hyperparameters or ignore_defaults
tests/test_beam_parallel_indexing.py dependency-free unit tests: the batched
                                   decoder's row->graph map on mixed arity;
                                   uniform batches byte-identical to the
                                   legacy stride
tests/test_lifted_layer.py         dependency-free unit tests: lifted spec
                                   (roles, bindings, occurrence order),
                                   metadata widths, joint vs joint_lite,
                                   joint_chain chaining/goal features,
                                   type compilation (typed vs predicate-typed
                                   domains agree structurally; type renaming
                                   invariance), renaming invariance of lifted
                                   tensors, C2 ablation modes (widths equal
                                   joint_chain, leave-one-out/add-one
                                   component sets, chain edges follow the
                                   'chain' switch, legacy specs resolve)
ICLR27/REVIEW_PLAN.md              the ICLR-27 reviews turned into experiments
                                   E0-E3 with commands, pre-registered
                                   readings and a cut order; also the errors
                                   found in the submitted paper
CLUSTER.md                         the HPC cluster as this project uses it:
                                   login nodes vs compute, partitions and the
                                   per-user resource-time caps that size every
                                   request, sbatch vs interactive, the traps
                                   (shared logs/, empty-dump-exits-0, lazily
                                   read scripts), the user's usual allocations.
                                   Read before launching anything
campaign/                          unattended experiment machinery. manifest.yaml
                                   (GENERATED by make_manifest.py from
                                   ICLR27/REVIEW_PLAN.md: 283 jobs with
                                   dependencies, a `done` RESULT check, `hold`
                                   gates, a GPU-hour budget); worker.py (every
                                   SLURM allocation runs the same pull loop:
                                   claim the next ready job by atomic mkdir,
                                   run it, verify the result, retry twice then
                                   `dead`; STOP file; SIGTERM-safe; re-reads the
                                   manifest when it changes, so `git pull`
                                   steers a live campaign); worker_entry.sh
                                   queues each worker's own SUCCESSOR
                                   (dependency afterany) while a fresh
                                   allocation could start work, so allocations
                                   chain without anyone resubmitting;
                                   jobs/gabar_prejuly.sh (E1 debug: GABAR at
                                   536c352 in its own worktree); submit.sh
                                   (sbatch presets sized to the quotas, refuses
                                   to exceed them); worker_entry.sh (conda +
                                   torch guard inside the allocation); jobs/
                                   (multi-step job scripts and the gates);
                                   RULES.md + LOOP_PROMPT.md (what a monitoring
                                   agent may do, the failure-triage table, the
                                   pre-registered reading rules); README.md
                                   (setup and smoke test); reports/ (small
                                   committed result summaries). Live state
                                   (claims/, state/, release/, STOP) is
                                   gitignored and lives on the shared disk
tools/campaign_checks.py           result checks that exit 0 only if the RESULT
                                   is real: `trained` (exit file rc 0 AND epochs
                                   reached), `evaluated` (non-empty dump with the
                                   metrics, since a date), `globcount`, `file`.
                                   Exist because train_queue.sh exits 0 on a
                                   crashed run and an unresolved checkpoint key
                                   writes an empty dump and exits 0
tests/test_campaign.py             dependency-light unit tests (PyYAML): job
                                   dependencies, result-check-not-exit-code,
                                   retry then dead, claims and stale takeover,
                                   hold release, GPU budget, time-limit gating,
                                   and that every config/script the real
                                   manifest names exists
```

### 1.2 What to ignore (legacy — do not read, never edit)

- **Non-LTP method branches** in main.py (`scenegraph`, `hierarchical`,
  `ploi`) and their modules: `ploi/datautils.py`, `ploi/modelutils.py`,
  `ploi/guiders.py`, `ploi/guidance/`, `ploi/planning/incremental_*.py`,
  `scenegraph_planner.py`, `seek_planners.py`. Reachable only with
  `--method` ≠ ltp; this project never uses them.
- **Auxiliary scripts:** `main_seek.py`, `visualize_graphs.py`,
  `analyse_domain_results.py`, `compute_stats.py`,
  `generate_scrubed_problems.py`, `ploi/scriptable_models.py`,
  `ploi/profile_manager.py`, `ploi/server_information.py`.
- **Dead-but-imported:** `_collect_training_data` and
  `_collect_training_data_ltp` (imported in main.py, never called — live
  collection is `collect_training_data`); `run_planner_with_gnn_ltp`
  (imported from v1, never called); `*_old` functions
  (`graph_dataset_to_pyg_dataset_old`, `compute_action_scores_old`).
- `VAL-master/` (validator source), `train_test_scripts/`, `cache/`,
  `models/` (artifacts, not code).

### 1.3 The call paths that matter (file + function granularity)

**A. Data.** main.py data section → `process_pddl_to_graphs`
(datautils_ltp.py) — per batch: `collect_training_data` (plans + per-problem
unified cache) → `_create_graph_dataset_ltp` → `_create_graph_structure_ltp`
(per-domain feature metadata; skipped if `metadata_override` given) +
`_create_graph_from_state_ltp` → `state_to_graph_wrapper` →
`_state_to_graph_ltp` → `graph_dataset_to_pyg_dataset`. Multi-domain
(`--domains`): pass 1 per-domain collection; pass 2 re-featurizes with
merged/structural metadata via `metadata_override` + `cache_tag`.

**B. Training.** main.py `'ltp'` branch: model_class by `--ablation`
(main → `GNN_GRU`) → `initialize_model` → `train_func` = 
`train_model_graphnetwork_ltp_batch_allows_both` (NOT the similarly named
`..._ltp_batch` — that one is dead on the live path) → checkpoints via
`ModelManager`.

**C. Testing.** main.py test section: per test domain, `PlannerConfig` +
`PlannerTester` (run_planner_with_ltp_v2.py) → `run_tests` (main.py) loads
best models per metric from `ModelManager` → `tester.test_planners` →
`_run_learned_model` → greedy/DFS search calling
`convert_state_and_run_model`, which re-featurizes each state with the
passed `graph_metadata`.

**D. Multi-domain eval (new, C1).** Test loop iterates `train_domain_names`
individually (composite `MULTI-...` key never reaches `pddlgym.make`);
held-out loop builds per-domain metadata (structural: own aliases at
canonical max arities; union: `allow_unknown_symbols=True`) and runs the
same `run_tests` machinery.

### 1.4 Implicit contracts (preserve them)

1. **Feature widths must agree across domains** for mixed batching:
   `graph_metadata['num_node_features'/'num_edge_features']` set model input
   sizes (`args.num_node_features_object` etc. in main.py).
2. **The decoder is output-lifted:** schema selection =
   dot(GRU hidden, schema-node embedding) (`compute_action_scores`);
   parameter selection = dot(hidden, object-node embedding)
   (`compute_object_scores`). No head is sized by |A| or |O| — keep it that
   way (§5.7).
3. **Goal literals are prefixed `WANT`** (`wrap_goal_literal`,
   datautils_ltp.py); structural.py's goal classes depend on this string.
4. **graph_metadata is a plain dict** with keys `node_feature_to_index`,
   `edge_feature_to_index`, `num_node_features`, `num_edge_features`,
   `all_predicates`, `unary/binary_predicates`, `unary_types` (+ structural
   mode adds `max_pred_arity`, `max_action_arity`, `featurization`;
   zero-shot union eval adds `allow_unknown_symbols`). New featurizations
   must emit the same keys.
5. **Cache layout — two files.** The shared
   `cache/results/<Domain>_unified_cache_0_<N>.pkl` holds ONLY raw
   per-problem 5-tuples `(states, objects, plan, groundings, goal_dists)`
   plus small metadata (`graph_metadata<tag>`) — it stays small and is
   loaded/rewritten cheaply. **Featurized graphs live in a per-(domain,tag)
   sidecar** `cache/results/<Domain>_graphs_0_<N><tag>.pkl` holding
   `(graph_list, metadata)`. This replaced the old design that accumulated
   every config's graphs inside the shared pickle (grew to 10+ GB and
   OOM'd on rewrite). `process_pddl_to_graphs` returns the sidecar directly
   if present; on load it strips any legacy in-pickle `all_graphs*`/
   `batch_graphs` blobs (migration). Loaders reject per-problem tuples
   shorter than 5. **Both names end in the training planner's tag**
   (`_planner_tag`, datautils_ltp.py): empty for the suite's
   `fd-lama-first`, so existing files are untouched, `_fdoptlmcut` for
   optimal plans. Before 2026-11 the planner was in neither name and
   `--train-planner-name fd-opt-lmcut` silently reused the LAMA plans. The
   lifted/structural sidecar of a domain whose graphs a featurizer fix
   changed also carries `_fx<v>` (per DOMAIN, in main.py; `v` =
   `structural.featurizer_version`: 1 a bare-Literal effect - Miconic,
   Rovers -, 2 a negative precondition, 3 both). A domain no fix touches has
   no such tag and keeps its files.
6. **Graph tensors are indicator matrices, stored as `uint8`.** Every node
   and edge feature is a flag or a one-hot (§5.3), so `nodes` and `edges`
   are built as `uint8`: lossless, and 8x smaller on disk than numpy's
   default float64, which is what made `cache/results` grow past 100 GB.
   Every consumer casts to float32 on load (`graph_to_pyg_data`,
   `traineval.py`). Do not introduce a non-binary node/edge feature without
   changing the dtype and saying so here.
7. **Edge features are accumulated sparsely** (`_EdgeSlice`). The dense
   `(max_action_arity, num_nodes, num_nodes, num_edge_features)` array it
   replaced cost O(arity*N^2*k) to allocate and scan for every state, which
   dominated test-time re-featurization (multi-GB per state on large
   instances). Writers use `all_edge_features[i, j, k] = 1` unchanged; the
   emit pass sorts keys so edge ordering matches `np.argwhere` exactly.
   `tests/test_sparse_edges.py` pins that equivalence.

   Measured on visitall, 20 test problems, one A40 (2026-08-01): sequential
   29:00 -> 7:02 (4.1x), batched 28:51 -> 5:38 (5.1x). The cost was kernel
   time, not compute: system time 448s -> 5.5s and minor page faults 1.12e9
   -> 2.35e6, i.e. zero-filling pages for arrays that were then discarded.
   Coverage is unchanged (14/20 sequential, 16/20 batched, before and after).
   `GABAR_BATCH_EVAL=1` was worth 0.5% before this and is worth 1.25x after:
   batching could not help while a kernel-bound serial cost dominated.

   Later work on the same reference (visitall, 20 problems, dgxh-2) took the
   batched run to 2:15, i.e. 12.8x from the 28:51 baseline: goal membership
   via set (quadratic scan removed), O(1) object positions + grounding-call
   dedup, sorts keyed by cached repr, and a single fancy-index scatter in
   place of per-feature numpy scalar writes. Every step was verified
   byte-identical with tools/graph_fingerprint.py.

   Parallel rollout workers (GABAR_FEATURIZE_WORKERS, opt-in) then scale
   what is left, but ONLY with enough cores AND enough problems, since a
   worker owns problems and idles once its own are done. Graph build,
   20 problems, 16-core A40 host: 114.1s serial, 64.7s at 2 workers, 41.2s
   at 4, 29.0s at 8, 38.3s at 16 (too few problems to fill 16). At 50
   problems and 16 workers it falls to 26.4% of the run. Rule of thumb:
   workers ~ min(cores, problems / 2). On a 2-core allocation the whole
   thing is worth ~5%. Host CPU generation matters more than the GPU: the
   same serial graph build is 72.5s on an H100 host and 114.1s on an A40
   host, so timings are not comparable across nodes.

   Building the envs inside the workers is a clear win (44.9s -> 5.6s on 50
   problems). Converting to PyG inside them is NOT: only numpy may cross the
   pipe, because torch's ForkingPickler puts every tensor in its own
   shared-memory segment (graph build 65s -> 631s when tried). Reverted;
   the conversion stays in the parent.
8. **Checkpoint identity includes the featurization, the input widths and
   the training planner and the featurizer version** (`feat`, `nf`, `ef`,
   `tp`, `fx`, `rs` in `training_hyperparameters`, main.py; `rs` (hidden
   width) is defaulted away at 64; `tp` is defaulted away
   at `fd-lama-first`, `fx` at 0 - it is `structural.featurizer_version` of
   the training action space for lifted/structural runs: bit 1 a bare-Literal
   effect, bit 2 a negative precondition). Without the first three
   runs differing only in featurization shared one `ModelManager` directory
   and competed for the same loss-ranked slots.

   `<N>` is the ACTUAL collected count: `_effective_problem_count` resolves
   the requested `num_train_problems` (`<=0` = all the domain has) against
   the domain size before the filename is built, so the name is honest and
   any config requesting `>=` the domain size shares the same cache.

### 1.5 Repo hazards (conventions that will bite you)

1. **`--mode test` is metadata-only at startup**, on every path:
   `--domains` with union/structural/joint (`_test_only`, main.py) skips
   each sidecar's graph payload; `--domains` with `per_domain` reuses the
   pass-1 metadata; and the single-domain `--domain` path (what the
   per-domain GABAR baseline configs use) goes through
   `load_domain_metadata`. The split/pad/DataLoader steps then run on empty
   lists, and `num_global_features` is set from `num_node_features` (the
   globals row is built at exactly that width). Test-time featurization
   never touches training graphs; loading them cost 95s / 16GB per
   8-domain side-eval.
2. **Similar-name traps.** `collect_training_data` (live) vs
   `_collect_training_data` / `_collect_training_data_ltp` (dead);
   `train_model_graphnetwork_ltp_batch_allows_both` (live) vs
   `..._ltp_batch` (dead on the live path); `_create_planner` exists in both
   v1 (imported by main.py) and v2 (used internally). Before changing "old"
   code, trace the live path (§8, rule 8).
3. **Same-name redefinition:** `log_model_metrics` is defined twice in
   test_utils.py — Python keeps the last. Grep for later definitions before
   editing any function.
4. **`args.datafile` is reassigned mid-flow** in main.py (generic
   `ploi_<domain>.pkl`, then `training_data_<domain>.pkl` inside the ltp
   branch) — the first existence check gates the whole data section.
5. **Cache filename keyed by ACTUAL collected count** (`_effective_problem_count`,
   §1.4 contract 5): requesting 200 of a 147-problem domain yields
   `..._0_147.pkl`; `num_train_problems <= 0` means "all". Configs request
   `0` (use all) so the requested count no longer appears in the key. (Was
   a hazard when the key held the requested count and `all_complete` never
   turned true for small domains — now retired.)
6. **`--num-train-problems` applies per domain** in `--domains` mode unless
   a per-domain `:count` override is given (`parse_domain_arg`).
7. **Two typing conventions in the suite.** Blocksworld, gripper, miconic,
   spanner and rovers declare PDDL types; grid and logistics spell types as
   ordinary unary predicates. `structural.py` collapses every declared type
   to one `typed_object` class (renaming invariance forbids type-name
   features), so before type compilation only the second family's type
   constraints were representable — the cause of gripper's 4-argument
   type-invalid groundings. `build_lifted_spec` now compiles declared types
   into unary static predicates so both families agree; `structural`
   (no lifted layer to host symbol nodes) stays type-blind by design.
8. **Randomness in the executor must be per problem, not per run.** The
   revisit-trap fallback samples among the model's valid proposals. It is
   seeded from the problem index (`_fallback_rng_for`), because the
   sequential path consumes a generator problem-by-problem while
   `_run_learned_model_batch` consumes it interleaved across active
   problems. A single shared generator made the two harnesses take
   different fallback actions and report different coverage (measured on
   visitall, 20 problems: 70% sequential vs 80% batched, identically on
   cpu/gpu and with/without determinism). The fallback picks among
   already-scored proposals without a model call, so score traces show
   "same actions" and miss it entirely - `tools/parity_matrix.sh` compares
   outcomes as well for exactly this reason.
10. **"GADAR-BIND" has meant two different systems.** In this repo's
   configs and tools (grid_status, eval_status, indomain_table label "BIND")
   it is `joint_lite`: lifted layer only, no occurrence nodes, no binding
   edges - "GADAR minus binding". In the paper text it is described as
   having occurrence nodes and binding edges, which is `joint`. The ICLR-27
   submission reported `joint_lite` numbers under the paper's description.
   Name rungs by content (lifted layer / + binding / full) in anything new.
11. **pddlgym leaves a one-effect schema's effect as a bare `Literal`.**
   `getattr(op.effects, "literals", [])` reads that as no effects. Use
   `structural.op_literals(op.effects)` for any new code that reads effects or
   preconditions. Until 2026-11 the lifted layer dropped them (Miconic
   `board`, Rovers `calibrate`), so every lifted/structural model trained
   before then is on different graphs from one trained now (`fx` key, `_fx1`
   sidecar tag; ICLR27/REVIEW_PLAN.md 2b).
12. **A negative precondition is its own occurrence role, `npre`.**
   `_positive_predicate` strips the sign to find the predicate; until
   2026-11-14 nothing put it back, so `(not (p ?x))` was recorded as
   "requires p" and every chain edge through it was inverted (GABAR never
   had this problem: its feature for it is named `Notp<pos>`). It is encoded
   with the EXISTING columns - `pre`+`del` on the occurrence node and its
   edge to the schema, nothing on the predicate<->schema edge (a union over
   occurrences, where pre+del already means "requires and deletes") - so
   widths, models and caches of domains without one are untouched
   (`lifted_layer._ROLE_COLUMNS`). Adding p threatens an `npre` on p,
   deleting p enables it. Any new code that switches on an occurrence's role
   must handle four roles, not three.
13. **The 2026-11 protocol (`--val-protocol split`, configs/p2_*).** Validation
   losses come from unseen problems (`<dom>_val_ood` is the 'val' loss,
   `<dom>_val_id` is logged as `val_id`), built by calling
   `process_pddl_to_graphs` on the split's env name (`Gripper_ipccValOod`) with
   the training metadata and cache tag - so each split has its own cache files.
   `vp` is in the checkpoint key (defaulted away at 'states'), so protocol runs
   never share a directory with older ones. Only the `--domains` path
   implements it (GABAR runs use `domains: <d>` with per_domain). Snapshots
   must be a multiple of the 10-epoch save cadence (25 silently becomes 50).
   `--mode collect` runs the data section only and exits - use it to fill
   shared caches once (logs/protocol/collect.sh) instead of in every job.
14. **Spanner test problems are not LAMA-checked** (LAMA times out on them),
   so tools/install_splits.py checks solvability directly: a spanner per nut.
   The ORIGINAL GABAR Spanner test set contains 8 unsolvable problems
   (pfile_l-13_n-14_s_*: 13 spanners, 14 nuts); they were in our medium band
   until 2026-11-28 and capped every model at 84% there.
15. **`--device` does not choose the evaluation device.** `run_tests` is never
   passed a device and `PlannerConfig.device` defaults to `cuda:0`, so on a
   GPU node the model and its inputs go to cuda:0 whatever `--device` says
   (every "cpu" evaluation so far ran its forward pass on a GPU). Since
   2026-11-29 the test path falls back to cpu only when
   `torch.cuda.is_available()` is False (main.py: `args.use_gpu`, run_tests,
   PlannerConfig), so GPU-less nodes work and GPU nodes are unchanged.
16. **Evaluation speed is set by the JOB SIZE you request, not just the env
   vars.** Every eval/analysis job: >= 16 CPUs, `GABAR_BATCH_EVAL=1`, and on
   CPU-only nodes SHARD the problems over concurrent processes
   (`--starting-test-number`/`--num-test-problems`, ~4 problems and
   OMP_NUM_THREADS=3 per process): 16 shards on 64 CPUs took Rovers 1252 s
   -> 256 s (PERFORMANCE.md "Sharding"). The forward pass, not graph build,
   dominates long rollouts; a V100 was 1.8x slower than CPU; >16 workers in
   one process is slower. Before 2026-12-05 analysis jobs ran on 6-8 CPUs
   unsharded (Rovers 11 h).
9. **Expert-planner failures on hard instances are normal**
   (`Planning failed for problem N`): satisficing `fd-lama-first` vs optimal
   `fd-opt-lmcut` differ in reach; failed problems are skipped — watch the
   per-domain skip count for dataset imbalance.

## 2. The research goal (the contribution, stated once)

> **Capability claim.** We build the first *cross-domain generalizing policy*
> for classical planning: a single model π(s, G, D) that takes the **domain
> description D as input** — alongside state s and goal G — and constructs
> grounded actions in PDDL domains **never seen in training**, with no search
> at test time.

Category (Nowozin's taxonomy): **Capability** — doing something that could not
be done before. Prior to this work, no learned policy could even be *executed*
on a new domain's predicates and action schemas (per-predicate parameters or
per-domain one-hot vocabularies made it architecturally impossible).
Consequence for evaluation: we do not need to beat per-domain GABAR on its own
domains; we need to prove the capability is real and explain what enables it.

One-line version for intros: *GOOSE showed how to make the input
domain-agnostic — for heuristics that still need search. GABAR showed how to
construct grounded actions by ranking — within one domain. Neither can do what
the other does. We show the two are complementary.*

## 3. The five claims and their certifying experiments

Every experiment exists to certify exactly one claim; every claim has exactly
one certifying experiment. This table is the contract.

| # | Claim (takeaway for the reader) | Kind | Certifying experiment |
|---|---|---|---|
| C1 | **The domain description is data, not architecture.** π(s,G,D) executes zero-shot on unseen domains. | Capability | Zero-shot coverage on held-out domains ≫ union-vocab baseline (D-in-weights control, §6 Phase 1) |
| C2 | **Lifted graphs become actionable only when grounded applicability is bound to them.** The grounded–lifted *binding layer* (§5.5) is the enabling component. | Insight (enables C1) | Binding-removal ablation → zero-shot collapse; Prop. 1 (§7) for the *why* |
| C3 | **For transfer, learn order, not magnitude.** Local action ranking is scale-free; cross-domain value regression needs a shared scale that doesn't exist. | Insight | Value-objective ablation trained cross-domain on our exact graph vs. ranking; GOOSE-DI + Müller et al. margin result as external corroboration |
| C4 | **Domain semantics: static or contextual?** Compiled (encode D once) vs. joint (contextualize D per state) conditioning. Informative either way: joint wins → symbol meaning must be computed in context; tie → conditioning is amortizable at per-domain inference cost. | Insight | Method A vs. Method B (§5.6), overall + on structurally-similar (aliasing-prone) domain pairs |
| C5 | **Cross-domain policies transfer strategic structure, measurably, with a provable ceiling.** | Insight | Domain-family analysis (transport-family → unseen transport vs. unrelated), few-shot data-efficiency curves vs. per-domain GABAR, PDDLFuse generated-domain stress test |

Risk profile: C1/C2 are existential — they need zero-shot to beat the controls
meaningfully, not to beat per-domain skylines. C3 needs the value ablation to
actually fail (predicted by theory + GOOSE-DI numbers, but let data decide).
C4/C5 are win-either-way analyses.

## 4. Why this hasn't been done (verified against primary sources)

Rubric: (output type, search at test?, held-out domains?, symbol encoding,
per-domain params?). All read in full, not from memory:

| Work | Output | Search | Held-out domains | Symbols | Per-domain params |
|---|---|---|---|---|---|
| STRIPS-HGN (ICAPS'20) | heuristic | yes | **yes** | structural, grounded | no |
| GOOSE (AAAI'24) | heuristic | yes | **yes** (DI setting) | structural, lifted (LLG) | no |
| WL-GOOSE (ICAPS'24) | heuristic | yes | no | WL colors, per-domain dicts | effectively yes |
| Ståhlberg et al. R-GNN(/[t]) (ICAPS'22–AAAI'25) | value→policy | no | no | identity | **yes** (per-predicate MLPs) |
| ASNets (JAIR'20) | policy | no | no | identity | **yes** (per-schema modules) |
| Müller et al. Q-values (ICAPS'26) | policy | no | no | identity | **yes** |
| Khandelwal et al. (2024) | heuristic | yes | yes (15-puzzle action-set variants only) | propositional | no |
| GABAR (this repo, as published) | **policy** | **no** | no | identity (one-hots) | yes (vocab-sized features) |
| **This project** | **policy** | **no** | **yes** | **structural** | **no** |

Key verified facts to cite correctly:
- GOOSE's LLG **does** encode the full lifted domain: schema subgraph with
  pre/add/del structure, argument bindings via index-feature (IF) nodes.
  "Domain in the graph" is theirs *for heuristics*. Our input-side novelty is
  NOT "put the domain in the graph"; it is the binding layer (§5.5).
- GOOSE's DI setting **does** hold out test domains (trains on IPC'98–'18
  minus the 8 test domains). Never claim "first held-out-domain evaluation";
  claim "first held-out-domain evaluation *of a policy*".
- GOOSE Thm 4.3: MPNNs on LLG cannot compute even h^add/h^max — the lifted
  graph is provably information-lossy. DI-LLG is empirically their worst
  configuration. This is our "why it was not possible" evidence.
- GOOSE Sec. 4 explicitly names lifted policy learning as un-done future work.
- Müller et al. found vanilla Q-regression fails *because it does not
  discriminate actions* and fixed it with a ranking-flavored margin — cite as
  independent convergent evidence for C3.
- LLMs: o1 drops 97.8%→37.3% under symbol renaming (Mystery Blocksworld);
  our model is renaming-invariant *by construction*. LLM code-synthesis
  approaches (Silver et al. etc.) are per-domain test-time compilation
  requiring solved instances + validator loops — a different question.

## 5. Representations (high-level first, then details)

### 5.0 The one-sentence idea

Stop telling the network *which symbol* something is (one-hot identity);
tell it *what role the symbol plays in the lifted domain* (structure), and
bind every ground action's applicability to that lifted structure so the
decoder can rank actions in a domain it has never seen.

### 5.1 Current GABAR graph (the starting point; per-domain)

Built in `ploi/datautils_ltp.py`:
- `_create_graph_structure_ltp`: builds per-domain feature dictionaries.
  **This is where all domain-specificity lives:**
  - node features: one-hot over this domain's action schemas
    (`_node_feature_to_index[action]`), predicates (+ goal copies via
    `G(predicate)`), object types → feature width = 3 + |A| + 2|P| + |T|.
  - edge features: `action_object` flag, positional one-hots `pos_i`,
    `pred_pos_i`, and **precondition-satisfaction flags indexed by
    domain-specific strings** (`precond_str + position`).
- `_state_to_graph_ltp`: per-state graph. Nodes = objects ∪
  ground literals (state + goal) ∪ **action-schema nodes** ∪ global. Edges =
  literal–object (with arg positions) and schema–object edges carrying, per
  parameter position, which preconditions that object satisfies in an
  applicable grounding.
- Model in `ploi/modelutils_ltp.py`: `HeteroGNN_global` encoder (edge → node →
  global updates, attention, global node), `GNN_GRU` decoder. The decoder is
  already output-lifted: schema selection = dot(GRU hidden, schema-node
  embedding) (`compute_action_scores`); parameter selection = dot(hidden,
  object-node embedding) (`compute_object_scores`). No output head is sized
  by |A|.

Two facts to exploit: GABAR's action nodes are already *schema* nodes (one per
schema, groundings live on edges), and the decoder needs no mechanistic change.

### 5.2 Baseline 0 — union vocabulary (control for C1)

Pad the existing one-hot dictionaries to the union over all training domains
(|A_total|, |P_total|, |T_total|, max arity K). D stays in the weights. This is
multi-task learning, not domain conditioning. Expected: fine on training
domains, ~dead zero-shot (new domain's symbols land in untrained slots).
Cheapest to build; every later result is measured against it.

### 5.3 Shared change — structural featurization (no symbol identity)

Replace identity one-hots with features computable for ANY domain:
- node type bits (object / literal / schema / lifted-symbol / global)
- arity, is-goal-atom bit, is-static-predicate bit, type-structural features
- argument/parameter positions: adopt GOOSE-style IF index features (random
  fixed unit vectors per index, arity-unbounded) OR learned positional table;
  compare. Never per-domain one-hot positions.
Renaming invariance must hold by construction: assert that permuting symbol
names yields identical tensors (unit test, §6 Phase 2 gate).

### 5.4 The lifted domain layer (schema graph)

Nodes for: predicate symbols, action schemas, schema parameter slots, types.
Edges for: "predicate p appears at argument-binding (i→slot j) in pre/add/del
of schema a", "slot j has type t", "predicate arg i has type t". This is
LLG-adjacent — cite GOOSE honestly — but ours differs in role (§5.5) and in
engineering (positions as edge features, not chains of index nodes; undirected
message flow; global node retained).

### 5.5 THE novel component — the grounded–lifted binding layer

For each applicable ground action (already enumerated by GABAR's pipeline):
its schema–object edges are annotated not with per-domain precondition strings
but with **links to the lifted precondition nodes they instantiate**: "object o
at parameter slot j satisfies precondition-occurrence node p_{a,pre,k}".
Plus instantiation edges: every ground literal ↔ its predicate-symbol node.

Why this is the contribution: LLG has lifted preconditions but no ground
actions; GABAR has ground applicability but indexed by untransferable strings.
The binding layer expresses ground applicability *in the vocabulary of the
domain description*. Prop. 1 (§7) argues it strictly increases MPNN
expressiveness over LLG. Ablation: keep the graph, strip binding annotations
→ C2 predicts zero-shot collapse.

### 5.6 Two methods, one principle (both are contributions; A is not an ablation of B)

- **Method A — compiled ("domain-as-prompt").** A small schema-encoder GNN
  runs ONCE per domain over §5.4; its output embeddings initialize
  predicate/schema/type features in the instance graph (§5.1 topology + §5.5
  annotations). Per-state graph size ≈ GABAR's → per-domain inference cost.
  Embeds "symbol meaning is static per domain."
- **Method B — joint ("domain-in-the-loop").** One unified graph per state:
  lifted layer (§5.4) ∪ instance graph, connected by instantiation + binding
  edges. Message passing contextualizes symbol meaning per state/goal; lifted
  symbol nodes double as typed information hubs (generalizing the global node,
  which GABAR-G showed is critical). Embeds "symbol meaning is contextual."
Don't oversell A-vs-B as speed-vs-accuracy until measured: B's overhead is
domain-sized constants + one instantiation edge per ground literal.

### 5.7 Decoder changes (deliberately minimal)

Mechanism unchanged (that's part of the story). Only: (a) parameter loop runs
to the *selected schema's* arity (`action_parameter_number_dict` exists),
capped by a global max-arity hyperparameter, not a per-domain constant;
(b) nothing sized by |A| or |O|; (c) schema candidates = schema-node
embeddings (contextual in B, compiled in A).

## 6. Experiment / coding plan (phases with go/no-go gates)

Work on branch `claude/wizardly-rubin-hqMug`. Adjust the plan at each gate —
later phases are intentions, not commitments.

- **Phase 0 — multi-domain harness (infrastructure, serves everything).**
  Generalize `main.py` / `process_pddl_to_graphs` / dataset caching to N
  domains: per-domain metadata, per-domain grounding, mixed-domain batches
  (PyG batching already handles heterogeneous graph sizes; feature widths must
  agree per §5.2 or §5.3). Config for train-domain set + held-out set.
  **Gate:** single-domain GABAR reproduced through the new harness (parity on
  1–2 domains, e.g. Blocks + Gripper).
- **Phase 1 — union-vocab baseline (C1 control).** §5.2. Train on N−1
  domains, test: (i) training domains, (ii) held-out domain zero-shot.
  **Gate:** pipeline solid; control numbers recorded (expect near-zero
  zero-shot — that's the point).
- **Phase 2 — structural features + Method A (first real zero-shot signal).**
  §5.3 + §5.4 + §5.5 + compiled encoder. Renaming-invariance unit test.
  **Gate (the big one):** zero-shot coverage > union-vocab by a clear margin
  on ≥2 held-out domains → C1 alive, proceed. If not: debug with the
  aliasing/expressiveness lenses before adding machinery; check whether
  training-domain performance survived the identity-feature removal (the
  "expressiveness tax" — measure and record it regardless).
- **Phase 3 — Method B (joint).** §5.6. Compare A vs. B overall + on
  aliasing-prone pairs (C4). Measure actual per-state cost of both.
- **Phase 4 — ablations + analysis.** Binding-removal (C2), value-objective
  (C3), leave-one-domain-out sweep over all 8 GABAR domains, domain-family
  analysis + few-shot curves + PDDLFuse stress test (C5). LLM baseline reuse
  from GABAR appendix methodology if needed.
- **Phase 5 — theory.** Prop. 1 construction (adapt GOOSE Thm 4.3
  counterexample: two tasks, different optimal actions, LLG-indistinguishable,
  distinguishable with binding layer). Renaming-invariance proposition.

Standing decisions already made: start **grounded** (parity with GABAR; lifted
decoding is future work), both A and B are first-class methods, evaluation =
zero-shot headline + few-shot secondary. Open decisions (decide in Phase 0):
exact train/held-out domain split; pddlgym vs. pymimir for multi-domain
parsing; where PDDLFuse domains enter (Phase 4 only, or also as training
augmentation — keep out of training for the headline runs to keep the claim
clean).

## 7. Prop. 1 (sketch to be formalized)

Statement: there exist pairs (s, D), (s', D') whose sets of optimal actions
differ, such that any MPNN on LLG(s,D), LLG(s',D') produces identical
outputs, but MPNNs on our binding-layer graph distinguish them.
Route: GOOSE Thm 4.3's pairs are "symmetric to MPNNs in LLG" while differing
in h^add/h^max; adapt so the pairs differ in *which action is optimal* /
*which actions are applicable*, and show the binding annotations break the
symmetry. Secondary proposition: π is invariant under domain isomorphism
(renaming) — also defines the transfer ceiling: structurally isomorphic but
semantically different domains provably force identical behavior (motivates
few-shot track; aliasing is a theorem, not a bug).

## 8. Rules for code written in this repo

1. **Every change serves a claim.** Name the claim (C1–C5) in the commit
   message or PR description. Code serving no claim is scope creep.
2. **The baseline is sacred.** Never break single-domain GABAR parity
   (Phase 0 gate is a permanent regression test).
3. **Invariance is tested, not assumed.** The renaming unit test runs in CI
   for every representation change.
4. **Record negative results.** C3/C4 are claims either way; a "failed"
   ablation is data, not failure. Keep numbers in the results log, not chat.
5. **Don't rebuild, extend.** The decoder, trainer, and search wrapper stay;
   changes concentrate in graph construction (`datautils_ltp.py`) and feature
   metadata. If a change wants to touch the decoder mechanism, re-read §5.7
   and justify against C1–C5 first.
6. **Match the repo's style; keep it simple.** Plain functions and
   tuples/dicts over classes — add a class only when state genuinely demands
   it. Extendable for the plans in this file, no speculative structure
   beyond them. Comments concise and only where the code can't say it.
7. **Caches are versioned, failures are loud.** Raw per-problem data is
   featurization-independent — collect once, namespace featurized variants
   by `cache_tag`, key by the training-domain set. When a cached artifact's
   schema changes (e.g. the per-problem tuple), version the check and reject
   stale entries loudly — never tolerate them silently (§1.4, contract 5).
   Cap requested problem counts at what exists, loudly.
8. **Trace before fixing.** Similar-looking functions coexist (§1.5): before
   changing "old" code, dry-run the exact target command, confirm the
   function is on the live path (§1.1/§1.3) and the bug is reachable, and
   grep the file for a later same-name definition. Treat pre-extension code
   as an API — extend around it rather than editing behavior in place.
9. **Keep the map current — file + function granularity, never line
   numbers.** §1.1–§1.5 are the navigation contract for every future agent.
   Any commit that adds, deletes, or rewires a live file — or moves a
   load-bearing function between files — updates the map (and §1.2's ignore
   list, if a file became legacy) in the same commit. Line numbers rot and
   must not appear in this document.

## 9. Glossary

- **π(s,G,D)** — domain-conditioned policy; D moves from weights to input.
- **Binding layer** — ground-action applicability annotated with links to the
  lifted precondition occurrences it instantiates (§5.5). The novel component.
- **Lifted layer / schema graph** — graph of the domain description itself
  (§5.4).
- **Method A / compiled** — schema encoder runs once per domain; static symbol
  embeddings. **Method B / joint** — lifted layer inside every state graph;
  contextual symbol embeddings.
- **Union-vocab** — multi-task control with D in the weights (§5.2).
- **Aliasing** — structurally identical symbols with different semantics
  across domains; unresolvable zero-shot by construction (see Prop. 1
  corollary), addressed by few-shot.
- **LLG** — GOOSE's lifted learning graph (closest prior representation;
  heuristics only).
- **IF features** — GOOSE's random-unit-vector index encodings for argument
  positions; arity-unbounded.

## 10. Verification chores before submission (do not lose these)

- Re-check two May-2026 arXiv papers (2605.25720, 2605.18674) camera-readies
  for any cross-domain policy experiments.
- Fresh literature pass for cross-domain policy claims at writing time.
- LLM-baseline numbers refresh (models move fast).
