#!/usr/bin/env python3
"""Write campaign/manifest.yaml from ICLR27/REVIEW_PLAN.md.

    python campaign/make_manifest.py            # rewrites campaign/manifest.yaml

The manifest is generated so that 40-odd jobs stay consistent (a config
name, its done-check and its eval job must agree); edit THIS file and
regenerate rather than hand-editing the YAML. Priorities follow the plan's
cut order: gates, E0, E1, the two ablations that must not be cut, the rest.
"""
import os
import re

import yaml

SINCE = "20261101"            # results older than this never satisfy a job (the cluster clock is US-Pacific:
                              # a date taken from elsewhere once rejected a result written minutes earlier)
HERE = os.path.dirname(os.path.abspath(__file__))
FOLDS = ["manyblocks", "visitall", "grid"]
# The four ablations + `joint`, AND the full model and the lifted-layer-only
# model retrained as the reference: the featurizer changed (single-effect
# schemas are kept now), so the September joint_chain/joint_lite models are not
# comparable to anything trained from now on.
E2_MODES = ["joint_chain", "jc_no_bind", "jc_no_goal", "jc_no_chain", "jc_no_eff",
            "joint", "joint_lite"]
E2_CORE = {"joint_chain", "jc_no_bind", "jc_no_goal"}    # never cut (plan, section 6)

# E1: GABAR through our pipeline. Miconic already reproduced (99.2%).
GABAR = {"logistics": 6, "rovers": 6, "visitall": 5, "spanner": 5,
         "blocks": 6, "gripper": 5, "grid": 5}
# Left behind by an interrupted September run: train_then_eval.sh would
# EVALUATE the half-trained checkpoint and call it done.
INTERRUPTED = {"blocks", "grid", "gripper"}
HOLD_INTERRUPTED = ("an interrupted September run left a half-trained model for this "
                    "key and train_then_eval.sh would evaluate it; archive "
                    "models/*bs16* for this domain first (REVIEW_PLAN E1)")


# Decision 2026-11-27: the published GABAR numbers are taken as given and the
# pipeline-reproduction question is not pursued, so the ablations run and no
# further GABAR job does.
HOLD_AFTER_E4 = ("waits for the E4 reading (REVIEW_PLAN E4): ablate the model E4 settles on "
                 "(batch size, width, features), not the one it may replace")
HOLD_NO_GABAR = ("decision 2026-11-27: published GABAR numbers are used as given; no "
                 "further GABAR reproduction runs (release only to revisit)")
# GABAR on optimal Logistics plans already got 0%, so GADAR's run answers
# nothing new, and it spent 14 h collecting lmcut plans before timing out twice.
HOLD_LOGI_OPT = ("GABAR on optimal Logistics plans got 0%, so this answers nothing new; it "
                 "spends ~14 h on lmcut plans per attempt and was cut off twice")


def job(id_, cmd, **kw):
    return {"id": id_, "cmd": cmd, **kw}


# 2026-11 protocol (ICLR27/PAPER_PLAN.html, "Compute inventory"): one seed,
# every result by 2026-12-03. Configs from tools/make_protocol_configs.py.
# Order: the short single-domain GADAR runs first (they put every domain
# through the whole train -> sweep -> select -> test chain within hours, so a
# pipeline bug costs hours, not the long runs), then the long multi-domain
# runs that are the critical path, then the rest. Evaluations outrank
# training, so finished models are read as soon as they exist.
P2_SINCE = "20261127"
P2_DOMS = ["manyblocks", "gripper", "miconic", "visitall", "grid", "logistics", "spanner", "rovers"]
P2_LADDER = ["structural", "joint_lite", "joint", "jc_no_bind", "jc_no_chain", "jc_no_eff", "jc_no_goal"]
P2_LADDER_FOLDS = ["manyblocks", "logistics", "visitall"]
# The ablation ladder runs on the second account (campaign/TEAMMATE.md):
# manifest_second.yaml holds the gates and these jobs; in manifest.yaml they
# are held, so no worker of this account takes them.
SECOND_SHARE = {f"p2_lad_{r}_no_{d}" for d in P2_LADDER_FOLDS for r in P2_LADDER}
HOLD_SECOND = "runs on the second account (campaign/manifest_second.yaml)"
# 2026-11-29 (user): the 8 leave-one-out GADAR folds again with the 6 IPC-2023
# learning-track domains added to TRAINING (configs/p3_loo_jcx_no_<d>, Table 1
# GADAR+ext). Priority above the ladder. Sized from the smoke run
# (campaign/reports/p3_smoke.txt, 2026-11-29, V100): peak RSS 34 GB, 273 s/epoch
# -> 500 epochs ~38 h, so only 2-day allocations can take one. Account 1 gets 3
# (dgx2 at 2 days = 6 of its 8 GPU-days, the rest left to the gz jobs); account
# 2 the other 5, two at once now and three as the ladder frees its workers.
EXT_FOLDS_MAIN = ["spanner", "miconic", "rovers"]
EXT_FOLDS_SECOND = ["manyblocks", "visitall", "grid", "logistics", "gripper"]
EXT_HOURS = 39
EXT_MEM_GB = 60
SECOND_SHARE |= {f"p3_loo_jcx_no_{d}" for d in EXT_FOLDS_SECOND}
# 2026-12-04 (user): bigger-data pilot (configs/p4_loo_jcbig_no_<d>: training
# domains' training problems + test bands). One dgxh GPU for the full 2 days
# per account, SUBMITTED DIRECTLY (campaign/jobs/p4_train.sh, then
# p4_eval.sh afterany), so the jobs are held in both manifests and exist here
# for their done-checks (dashboard, verify_runs). A run stopped by the time
# limit is expected; p4_eval.sh writes campaign/reports/p4_trained/<cfg>.txt
# whatever the stop, and that file is the training done-check.
P4_FOLDS = {"p4_loo_jcbig_no_visitall": "second", "p4_loo_jcbig_no_manyblocks": "second",
            "p4_loo_jcbig_no_spanner": "main", "p4_loo_jcbig_no_miconic": "main",
            "p4_loo_jcbig_no_logistics": "main", "p4_loo_jcbig_no_gripper": "second",
            "p4_loo_jcbig_no_grid": "main"}
# Since 2026-12-06 p4_eval.sh selects nothing (the rule is undecided, user): its
# result is the loss/accuracy/coverage comparison campaign/reports/p4_valsel/<cfg>.txt.
# Visitall's first run (stopped at epoch 50) is archived; its retrain is evaluated
# the same way. No Rovers fold: its goals need 5-6-parameter actions, no training
# domain has more than 4, so it cannot transfer zero-shot.
P4_OLD_EVAL = set()
P4_SINCE = "20261204"
HOLD_P4 = "submitted directly (campaign/jobs/p4_train.sh + p4_eval.sh)"


def protocol_jobs(share="main"):
    # Both gates are satisfied by a report file written outside the campaign
    # (the hold keeps a worker from ever running them; the done check comes
    # first): the end-to-end smoke run, and logs/protocol/collect.sh (SLURM
    # CPU job) that plans Spanner's Val-OOD (~2 h of LAMA) and the extended /
    # typed training sets once, instead of in every job that needs them.
    gate = "gate_p2_smoke"
    collect = "gate_p2_collect"
    jobs = [job(gate, "true", priority=0, est_hours=0.1,
                hold="released by campaign/reports/p2_smoke.txt (end-to-end smoke run)",
                done="python tools/campaign_checks.py file campaign/reports/p2_smoke.txt --since " + P2_SINCE),
            job(collect, "true", priority=0, est_hours=0.1,
                hold="released by campaign/reports/p2_collect.txt (logs/protocol/collect.sh)",
                done="python tools/campaign_checks.py file campaign/reports/p2_collect.txt --since " + P2_SINCE),
            job("gate_p3_collect", "true", priority=0, est_hours=0.1,
                hold="released by campaign/reports/p3_collect.txt (campaign/jobs/p3_collect.sh)",
                done="python tools/campaign_checks.py file campaign/reports/p3_collect.txt --since 20261129")]
    import yaml as _yaml
    def needs_collect(cfg):
        with open(os.path.join(HERE, "..", "configs", cfg + ".yaml")) as f:
            doms = _yaml.safe_load(f)["domains"]
        return "spanner" in doms or "_typed_" in doms
    plan = ([(f"p2_sd_jc_{d}", 0.3, 2) for d in P2_DOMS]
            + [("p2_all8_jc", 0.4, 26)]
            + [(f"p2_loo_jc_no_{d}", 0.4, 20) for d in P2_DOMS]
            + [(f"p2_loo_union_no_{d}", 0.5, 20) for d in P2_DOMS]
            + [(f"p2_sd_gabar_{d}", 0.3, 3) for d in P2_DOMS]
            + [(f"p2_lad_{r}_no_{d}", 0.6, 20) for d in P2_LADDER_FOLDS for r in P2_LADDER]
            + [(f"p2_typed_{s}_{d}", 0.35, 3) for d in ("grid", "logistics") for s in ("jc", "gabar")]
            + [(f"p3_loo_jcx_no_{d}", 0.45, EXT_HOURS) for d in EXT_FOLDS_MAIN + EXT_FOLDS_SECOND])
    for cfg, prio, hours in plan:
        if share == "second" and cfg not in SECOND_SHARE:
            continue
        hold = {"hold": HOLD_SECOND} if share == "main" and cfg in SECOND_SHARE else {}
        multi = not cfg.startswith(("p2_sd_", "p2_typed_"))
        mem = {"min_mem_gb": EXT_MEM_GB if cfg.startswith("p3_") else 70 if cfg == "p2_all8_jc" else 60} if multi else {}
        # p3: training re-plans every problem the collection could not solve
        # (failures are not cached) at 900 s each - ~75 childsnack/floortile
        # problems; the collection (gate_p3_collect) is complete, so fail fast.
        env = "GABAR_PLAN_TIMEOUT=1 " if cfg.startswith("p3_") else ""
        jobs.append(job(f"p2train_{cfg}", f"{env}./train_test_scripts/train_queue.sh cuda:0 configs/{cfg}.yaml",
                        kind="gpu", priority=prio, est_hours=hours,
                        needs=[gate] + ([collect] if needs_collect(cfg) else [])
                              + (["gate_p3_collect"] if cfg.startswith("p3_") else []),
                        done=f"python tools/campaign_checks.py trained {cfg} --since {P2_SINCE}",
                        **hold, **mem))
        jobs.append(job(f"p2eval_{cfg}", f"campaign/jobs/protocol_eval.sh configs/{cfg}.yaml",
                        kind="gpu", priority=0.2, est_hours=1 if hours <= 3 else 3,
                        needs=[f"p2train_{cfg}"],
                        done=f"python tools/campaign_checks.py evaluated {cfg} --suffix _final "
                             f"--since {P2_SINCE} --metrics periodic --min-keys 3", **hold))
    for cfg, acct in P4_FOLDS.items():
        if share == "second" and acct != "second":
            continue
        jobs.append(job(f"p2train_{cfg}", "true", kind="gpu", priority=0.45, est_hours=48,
                        hold=HOLD_P4,
                        done=f"python tools/campaign_checks.py file campaign/reports/p4_trained/{cfg}.txt "
                             f"--since {P4_SINCE}"))
        jobs.append(job(f"p2eval_{cfg}", "true", kind="cpu", priority=0.2, est_hours=6,
                        needs=[f"p2train_{cfg}"], hold=HOLD_P4,
                        done=(f"python tools/campaign_checks.py evaluated {cfg} --suffix _final "
                              f"--since {P4_SINCE} --metrics periodic --min-keys 3")
                        if cfg in P4_OLD_EVAL else
                        f"python tools/campaign_checks.py file campaign/reports/p4_valsel/{cfg}.txt "
                        f"--since 20261206"))
    return jobs


def main():
    jobs = []
    # gates ---------------------------------------------------------------
    # check_ablation_modes exits 1 on a mismatch, so a clean run IS its result
    # (a job with no `done` command is done when its own run exits 0).
    jobs += [
        job("gate_unit_tests", "campaign/jobs/gate_unit_tests.sh", priority=0, est_hours=0.3),
        job("gate_ablation_blocks",
            "python tools/check_ablation_modes.py --domain Manyblocks_ipcc_big --steps 25",
            needs=["gate_unit_tests"], priority=0, est_hours=0.5),
        job("gate_ablation_miconic",
            "python tools/check_ablation_modes.py --domain Miconic_ipcc --steps 25",
            needs=["gate_unit_tests"], priority=0, est_hours=0.5),
        job("gate_ablation_logistics",
            "python tools/check_ablation_modes.py --domain Logistics_ipcc --steps 25",
            needs=["gate_unit_tests"], priority=0, est_hours=0.5),
        # The featurizer against an independent reading of the PDDL text, on all
        # eight domains. The gate that would have caught the dropped effects.
        job("gate_audit_featurizer", "python tools/audit_featurizer.py --problems 2 --steps 20",
            needs=["gate_unit_tests"], priority=0, est_hours=0.5),
        # The rollout speedups against the installed pddlgym fork: same actions,
        # states and graphs on the eight domains. Nothing depends on it; it and
        # gate_golden_rollouts license setting the GABAR_FAST_* switches.
        job("gate_fast_rollout", "python tools/check_fast_rollout.py --problems 2 --steps 15",
            needs=["gate_unit_tests"], priority=0, est_hours=1.0),
        # The recorded rollouts of tests/golden/rollouts: states, actions,
        # relaxed plans and graphs as they were before any speedup.
        job("gate_golden_rollouts", "python tools/golden_rollouts.py check",
            needs=["gate_unit_tests"], priority=0, est_hours=0.5),
        job("gate_fingerprint", "campaign/jobs/gate_fingerprint.sh",
            needs=["gate_unit_tests"], priority=0, est_hours=1.0, min_cpus=4,
            done=f"python tools/campaign_checks.py file campaign/reports/gate_fingerprint.txt --since {SINCE}"),
    ]
    # E0: rule baselines ---------------------------------------------------
    for pol in ("features", "achieve"):
        jobs.append(job(f"e0_{pol}", f"campaign/jobs/e0.sh {pol}", priority=1,
                        est_hours=6, min_cpus=8, needs=["gate_unit_tests"],
                        done=f"python tools/campaign_checks.py globcount "
                             f"'cache/results/e0/{pol}_*.json' 8 --min-keys 2 --since {SINCE}"))
    jobs.append(job("report_e0", "campaign/jobs/report.sh e0", priority=1, est_hours=0.1,
                    needs=["e0_features", "e0_achieve"],
                    done=f"python tools/campaign_checks.py file campaign/reports/e0.txt --since {SINCE}"))
    # E1: GABAR through our pipeline, and the optimal-plan question ---------
    e1 = []
    for dom, est in GABAR.items():
        j = job(f"e1_gabar_{dom}",
                f"WORKERS=$CAMPAIGN_WORKERS ./train_test_scripts/train_then_eval.sh configs/baseline_{dom}.yaml",
                kind="gpu", priority=2, est_hours=est, needs=["gate_unit_tests"],
                done=f"python tools/campaign_checks.py evaluated baseline_{dom} --since {SINCE} --metrics combined")
        if dom in INTERRUPTED:
            j["hold"] = HOLD_INTERRUPTED     # wanted again for E4 (2026-11-27)
        jobs.append(j)
        e1.append(j["id"])
    for cfg, expid in [("baseline_logistics_opt", "baseline_logistics_opt"),
                       ("baseline_rovers_opt", "baseline_rovers_opt"),
                       ("sd_joint_chain_logistics_opt", "sd_joint_chain_logistics_opt"),
                       ("sd_joint_chain_rovers_opt", "sd_joint_chain_rovers_opt")]:
        jobs.append(job(f"e1_{cfg}",
                        f"WORKERS=$CAMPAIGN_WORKERS ./train_test_scripts/train_then_eval.sh configs/{cfg}.yaml",
                        kind="gpu", priority=2, est_hours=5, needs=["gate_unit_tests"],
                        done=f"python tools/campaign_checks.py evaluated {expid} --since {SINCE} --metrics combined"))
        if cfg == "sd_joint_chain_logistics_opt":
            jobs[-1]["hold"] = HOLD_LOGI_OPT
        else:
            e1.append(f"e1_{cfg}")
    # The E1 debug step: published-GABAR code (before any GADAR change) on the
    # two domains our pipeline fails. Decides regression vs. setup.
    for dom, ntest in (("logistics_ipcc", 96), ("rovers_ipcc", 54)):
        rep = f"campaign/reports/e1_gabar_{dom}_prejuly.txt"
        jobs.append(job(f"e1_gabar_{dom.split('_')[0]}_prejuly",
                        f"campaign/jobs/gabar_prejuly.sh {dom} {ntest}",
                        kind="gpu", priority=1, est_hours=12, hold=HOLD_NO_GABAR,
                        done=f"python tools/campaign_checks.py file {rep} --since {SINCE} && "
                             f"grep -qi 'testing model from epoch' {rep}"))
    # The cleanest test of the featurizer fix: single-domain GADAR on exactly the
    # two domains whose schemas were affected, LAMA plans, compared with the
    # September numbers (Miconic 41.2, Rovers 7.4) and with GABAR (99.2 / 82).
    for dom in ("miconic", "rovers"):
        jobs.append(job(f"e1_sd_{dom}_fixed",
                        f"WORKERS=$CAMPAIGN_WORKERS ./train_test_scripts/train_then_eval.sh configs/sd_joint_chain_{dom}.yaml",
                        kind="gpu", priority=2, est_hours=4,
                        needs=["gate_unit_tests", "gate_ablation_miconic", "gate_audit_featurizer"],
                        done=f"python tools/campaign_checks.py evaluated sd_joint_chain_{dom} --since {SINCE} --metrics combined"))
        e1.append(f"e1_sd_{dom}_fixed")
    # E4: why single-domain GADAR trails GABAR in the same pipeline (Miconic
    # 44.5 vs 99.2). A ladder from GABAR's features to GADAR's, at GABAR's
    # batch size; REVIEW_PLAN E4 has the readings. Before E2: ablating a model
    # that E4 may change would measure the wrong model.
    e4 = []
    for cfg in ("sd_union_miconic_bs16", "sd_structural_miconic_bs16",
                "sd_joint_lite_miconic_bs16", "sd_joint_chain_miconic_bs16",
                "sd_joint_chain_miconic_bs16_rs128"):
        jobs.append(job(f"e4_{cfg}",
                        f"WORKERS=$CAMPAIGN_WORKERS ./train_test_scripts/train_then_eval.sh configs/{cfg}.yaml",
                        kind="gpu", priority=1, est_hours=5,
                        done=f"python tools/campaign_checks.py evaluated {cfg} --since {SINCE} --metrics combined"))
        e4.append(jobs[-1]["id"])
    # E5: keep batch 64 (4x faster) and scale the learning rate instead of
    # dropping to batch 16. Visitall is the second check: its batch-64 model
    # also peaked at the last epoch. Readings in REVIEW_PLAN E5.
    e5 = []
    for cfg, hours in (("sd_joint_chain_miconic_lr1e3", 1.5), ("sd_joint_chain_miconic_lr2e3", 1.5),
                       ("sd_joint_chain_visitall_lr1e3", 1.5), ("sd_joint_chain_visitall_lr2e3", 1.5),
                       ("sd_joint_chain_visitall_bs16", 5)):
        jobs.append(job(f"e5_{cfg}",
                        f"WORKERS=$CAMPAIGN_WORKERS ./train_test_scripts/train_then_eval.sh configs/{cfg}.yaml",
                        kind="gpu", priority=1, est_hours=hours,
                        done=f"python tools/campaign_checks.py evaluated {cfg} --since {SINCE} --metrics combined"))
        e5.append(jobs[-1]["id"])
    # Table 1 retrains at batch 16 (E5 reading 2026-11-27: no batch-64 lr
    # within 5 points of batch 16 on both Miconic and Visitall). Miconic and
    # Visitall at batch 16 already exist (E4/E5 configs).
    for dom in ("manyblocks", "gripper", "grid", "logistics", "spanner", "rovers"):
        cfg = f"sd_joint_chain_{dom}_bs16"
        jobs.append(job(f"t1_{cfg}",
                        f"WORKERS=$CAMPAIGN_WORKERS ./train_test_scripts/train_then_eval.sh configs/{cfg}.yaml",
                        kind="gpu", priority=1, est_hours=7,
                        done=f"python tools/campaign_checks.py evaluated {cfg} --since {SINCE} --metrics combined"))
    jobs.append(job("report_e5", "campaign/jobs/report.sh e5", priority=1, est_hours=0.1,
                    needs=e5,
                    done=f"python tools/campaign_checks.py file campaign/reports/e5.txt --since {SINCE}"))
    jobs.append(job("report_e4", "campaign/jobs/report.sh e4", priority=1, est_hours=0.1,
                    needs=e4,
                    done=f"python tools/campaign_checks.py file campaign/reports/e4.txt --since {SINCE}"))
    jobs.append(job("report_e1", "campaign/jobs/report.sh e1", priority=2, est_hours=0.1,
                    needs=[j for j in e1 if "gabar_blocks" not in j and "gabar_grid" not in j
                           and "gabar_gripper" not in j],
                    done=f"python tools/campaign_checks.py file campaign/reports/e1.txt --since {SINCE}"))
    # E2: component ablations ------------------------------------------------
    gates = ["gate_unit_tests", "gate_ablation_blocks", "gate_ablation_miconic",
             "gate_ablation_logistics", "gate_audit_featurizer", "gate_fingerprint"]
    evals = []
    for mode in E2_MODES:
        for fold in FOLDS:
            cfg = f"loo8_{mode}_no_{fold}"
            prio = 3 if mode in E2_CORE else 4
            jobs.append(job(f"e2_train_{mode}_{fold}",
                            f"./train_test_scripts/train_queue.sh cuda:0 configs/{cfg}.yaml",
                            kind="gpu", priority=prio, est_hours=16, needs=gates, hold=HOLD_AFTER_E4,
                            done=f"python tools/campaign_checks.py trained {cfg} --since {SINCE}"))
            # Constrained decoding is the evaluation protocol (RUNS_STATUS
            # 2026-11-27); eval_queue.sh's batched path honours the flag.
            jobs.append(job(f"e2_eval_{mode}_{fold}",
                            f"GABAR_CONSTRAINED_DECODE=1 campaign/jobs/eval_ablation.sh configs/{cfg}.yaml",
                            kind="cpu", priority=prio - 0.5, est_hours=6, min_cpus=16,
                            needs=[f"e2_train_{mode}_{fold}"],
                            done=f"python tools/campaign_checks.py evaluated {cfg} --since {SINCE} --metrics combined && "
                                 f"python tools/campaign_checks.py evaluated {cfg} --since {SINCE} --metrics periodic --suffix _epochs"))
            evals.append(f"e2_eval_{mode}_{fold}")
    jobs.append(job("report_e2", "campaign/jobs/report.sh e2", priority=4, est_hours=0.1,
                    needs=evals,
                    done=f"python tools/campaign_checks.py file campaign/reports/e2.txt --since {SINCE}"))

    # Constrained evaluation of every single-domain model (decision
    # 2026-11-27: constrained decoding is the protocol for every reported
    # system). Separate jobs, results in cache/results/<config>_cdec/, so the
    # unconstrained evaluations the training jobs write stay comparable with
    # everything measured before. Each waits for the job that trains that
    # config, if the manifest has one; a model trained earlier is ready now.
    trainer = {}
    for j in jobs:
        for cfg_path in re.findall(r"configs/([A-Za-z0-9_]+)\.yaml", j["cmd"]):
            if "train_then_eval" in j["cmd"] or "train_queue" in j["cmd"]:
                trainer.setdefault(cfg_path, j["id"])
    CDEC_CONFIGS = (
        [f"baseline_{d}" for d in ("blocks", "gripper", "miconic", "visitall", "grid",
                                    "logistics", "spanner", "rovers")]
        + [f"sd_joint_chain_{d}" for d in ("manyblocks", "gripper", "miconic", "visitall",
                                            "grid", "logistics", "spanner", "rovers")]
        + ["sd_union_miconic_bs16", "sd_structural_miconic_bs16", "sd_joint_lite_miconic_bs16",
           "sd_joint_chain_miconic_bs16",
           "sd_joint_chain_miconic_lr1e3", "sd_joint_chain_miconic_lr2e3",
           "sd_joint_chain_visitall_lr1e3", "sd_joint_chain_visitall_lr2e3",
           "sd_joint_chain_visitall_bs16"]
        + [f"sd_joint_chain_{d}_bs16" for d in ("manyblocks", "gripper", "grid",
                                                 "logistics", "spanner", "rovers")])
    for cfg in CDEC_CONFIGS:
        jobs.append(job(f"cdec_{cfg}",
                        "GABAR_CONSTRAINED_DECODE=1 EXPID_SUFFIX=_cdec METRICS=combined NMODELS=1 "
                        f"DEV=cuda:0 WORKERS=$CAMPAIGN_WORKERS ./train_test_scripts/eval_queue.sh configs/{cfg}.yaml",
                        kind="gpu", priority=1.5, est_hours=1,
                        needs=[trainer[cfg]] if cfg in trainer else [],
                        done=f"python tools/campaign_checks.py evaluated {cfg} --suffix _cdec "
                             f"--since {SINCE} --metrics combined"))

    # Checkpoint-selection test (RUNS_STATUS 2026-11-27 08:00): per-epoch
    # losses are SUMS over batches and the training split is ~9x validation,
    # so the "combined" rule is effectively lowest TRAINING loss and picks
    # overfit checkpoints (Rovers batch 16: validation 15 -> 27 while it picks
    # E460). Evaluate each run's best-VALIDATION checkpoint, constrained.
    # Validation = the 10% held-out training plans, never test problems.
    VAL_CONFIGS = ([f"sd_joint_chain_{d}" for d in ("manyblocks", "gripper", "miconic", "visitall",
                                                    "grid", "logistics", "spanner", "rovers")]
                   + [f"sd_joint_chain_{d}_bs16" for d in ("manyblocks", "gripper", "miconic", "visitall",
                                                           "grid", "logistics", "spanner", "rovers")])
    for cfg in VAL_CONFIGS:
        jobs.append(job(f"cdecval_{cfg}",
                        "GABAR_CONSTRAINED_DECODE=1 EXPID_SUFFIX=_cdec_val METRICS=validation NMODELS=1 "
                        f"DEV=cuda:0 WORKERS=$CAMPAIGN_WORKERS ./train_test_scripts/eval_queue.sh configs/{cfg}.yaml",
                        kind="gpu", priority=1.5, est_hours=1,
                        needs=[trainer[cfg]] if cfg in trainer else [],
                        done=f"python tools/campaign_checks.py evaluated {cfg} --suffix _cdec_val "
                             f"--since {SINCE} --metrics validation"))

    jobs += protocol_jobs()

    manifest = {
        "defaults": {"max_attempts": 2},
        # Stops new GPU jobs once this many GPU-hours have been spent (running
        # jobs count). The plan needs ~400 (21 ablation/reference
        # trainings x 16 h + E1); the rest is headroom for retries.
        "budget": {"gpu_hours": 1400},
        "jobs": jobs,
    }
    path = os.path.join(HERE, "manifest.yaml")
    with open(path, "w") as f:
        f.write("# GENERATED by campaign/make_manifest.py from ICLR27/REVIEW_PLAN.md - edit the\n"
                "# generator, not this file. Read by campaign/worker.py.\n")
        yaml.safe_dump(manifest, f, sort_keys=False, width=200)
    print(f"wrote {path}: {len(jobs)} jobs")
    second = {"defaults": {"max_attempts": 2}, "budget": {"gpu_hours": 700},
              "jobs": protocol_jobs(share="second")}
    path2 = os.path.join(HERE, "manifest_second.yaml")
    with open(path2, "w") as f:
        f.write("# GENERATED by campaign/make_manifest.py - the second account's share\n"
                "# (CAMPAIGN_MANIFEST=campaign/manifest_second.yaml). Disjoint from the\n"
                "# unheld jobs of manifest.yaml.\n")
        yaml.safe_dump(second, f, sort_keys=False, width=200)
    print(f"wrote {path2}: {len(second['jobs'])} jobs")


if __name__ == "__main__":
    main()
