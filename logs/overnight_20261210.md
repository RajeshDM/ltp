# Overnight 2026-12-09/10 (user asleep; "keep analysing, pick next steps, execute")

## Done tonight (PST)
- 23:2x all3 configs -> max_plan_length 1000. Verified: first 500 steps identical
  (209/210 same outcome+length). all3_status reports 500-step number, 1000 beside.
- 23:3x Cancelled the 16 rp-zs 10-snapshot sweeps (would exceed 12 h at 1000 steps).
  Replaced by campaign/jobs/all3_final.sh wrappers (afterany on each training job):
  final snapshot + loss-rule pick (select_checkpoint --log) on Val + bands
  -> logs/zs_progress/dive_loo_all3_no_<d>[_s11]_final.jsonl. acct1 jobs
  22264709-16, acct2 22264717-24 (name gadar-all3-finalq, then gadar-all3-final).
- Rovers regrouped by LAMA length: campaign/reports/rovers_length_bands.txt
  (baselines fall short->long; full rep flat 56/54/54). Awaiting user decision.
- helpful_agree.py (logs/blocks_dive): jobs 22264728 (held-out Miconic e200),
  22264729 (held-out Visitall e150), 22264734 (in-domain Miconic e500)
  -> logs/blocks_dive/helpful_agree_*.txt
- cap1000 plain GADAR held-out Visitall e100: 22264735 -> cap1000_plain_heldout_visitall_e100.jsonl

## In flight
- cap1000 held-out all folds (seed 10): logs/blocks_dive/cap1000_heldout_<d>_e<ep>.jsonl
  (gripper/logistics on acct2). Rule at 1000: logs/blocks_dive/rule_helpful_*_cap1000.txt
- regripper: 21 lad configs on acct2 (gadar-regripper). Main 11 done.
- e500fix plain GADAR sd evals (7): logs/blocks_dive/eval_sd_jc_<d>_e500fix.jsonl
- all8 evals (8 jobs, afterany all8 training 22261706), run at 1000 cap now.

## Open decisions for the user
- Checkpoint rule (final vs loss rule): finals evaluate BOTH.
- Cap 500 vs 1000 for the paper (baselines would need 1000 runs if 1000).
- Rovers bands by LAMA length (data in rovers_length_bands.txt).

## Next checks
- Training ends Thu ~02:00-14:00; finals queue themselves.
- Hourly cron aa8b4fe1 (:52): status, failures, dashboard (Artifact tool: read url first).

## 00:25 update
- Held-out (seed 10) 500/1000: Visitall e250 100/96/64 / 100/100/100; Grid e250 94/72/62 / 96/90/86;
  Miconic e200 38/10/10 / 72/34/24 (e250 worse); Logistics e300 easy 4/50 at 1000 (first band success).
- plain GADAR held-out Visitall e100 at 1000: 100/92/72 (500: 98/76/48).
- helpful agreement: held-out Miconic 74-87% flat across size; Visitall 84-91%; in-domain Miconic 100%.
  => not "ignores helpful at scale"; ~15-25% wasted moves throughout; top choice often revisits.
- Single-domain e500 like-for-like table in dashboard note (plain GADAR Grid collapses to 0 at e500).
- All 21 lad Gripper re-tests done (acct2). e500fix sd jc done.
- Queued: plain GADAR held-out 7 folds at 1000 (22264829-35) -> cap1000_plain_heldout_<d>_e<ep>.jsonl

## 19:45 Dec 10 - option 1 launched (user: go)
- Flags --rp-edges-only (schema-node rp/gr bits zero; train: zeroed per batch; test: not written)
  and --rp-dropout 0.5 (edge bits rp_helpful/gr_enables hidden on half the graphs per batch,
  train only). Keyed rpe/rpd. Configs dive_loo_all3e_no_<d> (seed 10, 1000-step test cap).
- Jobs: acct1 grid 22269446 + manyblocks 22269448 (ampere, 24 h), visitall 22269870 +
  miconic 22269868 (preempt, resume on); acct2 logistics 22269454 + gripper 22269456 (ampere),
  spanner 22269851 + rovers 22269853 (preempt, resume on). GABAR_SPOT_RESUME=1, GABAR_SPOT_TAG=_all3e.
- Finals: all3_final.sh with MODEL_REQUIRE=_rpe1_ (afterany each training job).
- Peeks: gadar-all3e-peekcycle both accounts (MODEL_REQUIRE=_rpe1_, every 2 h, until Dec 12 18:00).
- Tables: python3 tools/all3_finals.py dive_loo_all3e

## 07:50 Dec 11 - dropout-only ablation launched (dive_loo_all3d_no_<d>)
- all3e (edges only + dropout) so far: Spanner transfers mid-training (e200 76/66/28, e250 86/54/22,
  e300 36/10/4), but Grid 0, Blocks final 0, Rovers ~0, Miconic weaker; Visitall final 100/84/30.
- all3d = original full representation (FF bits on schema node AND edges) with ALL FF bits hidden on
  50% of training graphs (--rp-dropout 0.5 --rp-dropout-nodes, keyed rpdn). Separates dropout from edges-only.
- 8 folds seed 10 on preempt (resume tag _all3d), finals MODEL_REQUIRE=_rpdn1_ (afterok),
  peeks gadar-all3d-peekcycle every 2 h from ~10:20. Expected done Sat ~00:00-08:00.
- Old all3 peek cycles cancelled (study complete).

## 13:20 Dec 11
- Dropout-only (all3d) peeks: Grid/Blocks/Miconic/Rovers 0, Spanner 40/12/0 at e100 then 0 at e200,
  Visitall good. => any FF dropout kills the transfer; both dropout variants are ablations.
- all3x Gripper (+Transport) e50: 78/48/8 (98/84/52 at 1000) - first held-out Gripper transfer.
- Launched dive_loo_all3t_no_{grid,visitall,rovers} (acct1) and {manyblocks,miconic,spanner} (acct2):
  full representation + Transport, completing the +Transport table with all3x_no_gripper/_no_logistics.
  GABAR_PLAN_TIMEOUT=1, resume tag _all3t. Tables: tools/all3_finals.py dive_loo_all3t / dive_loo_all3x.
- all3x_no_spanner (+Floortile+Sokoban) still the targeted dead-end-family test.

## 19:30 Dec 11 - debugging Spanner / Gripper / Logistics (user: "debug them the next couple of days")
- Launched dive_loo_all3te_* (full rep + Transport, FF on edges only, NO dropout), 8 folds, both accounts,
  resume tag _all3te, finals MODEL_REQUIRE=_rpe1_, peeks every 2 h. Question: dropout looked like the Grid
  killer (dropout-only lost Grid too); does edges-only alone keep Grid/Rovers AND fix Spanner (edges-only+dropout
  Spanner final 80/66/30)? Done ~Sat noon.
- Diagnostics queued: gripx_e50_e250_trace (Gripper+T e50 vs e250, easy, traces) and logx_e250_trace
  (Logistics+T e250, Val-ID vs easy). Analyse with logs/blocks_dive/gripper_moves.py / helpful_agree.py.

## 02:10 Dec 12
- Launched + Transport SEED 11 for all 8 folds (all3t_{grid,visitall,rovers,manyblocks,miconic,spanner},
  all3x_{gripper,logistics}) so + Transport can be the main table with two seeds; logs train_all3t_<d>_s11.log,
  finals via all3_final.sh <cfg> 11 -> <cfg>_s11_final.jsonl. Done ~Sun 18:00. Cancel if the original stays main.
- Snapshot: +T Visitall final 100/98/84; Blocks e250 66/12/0; Grid e300 92/88/86; Gripper loss-pick e50 78/48/8;
  Miconic 0 (original 84/20/2). Edges-only+T: Miconic 100/100/100 at e50 then 6/0/4; Grid lost. Goal-protect+T:
  Blocks e100 38/0/0, Gripper 0.
