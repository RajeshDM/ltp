#!/usr/bin/env python3
"""Install the "xl" training envs for the bigger-data zero-shot pilot (C1).

    python tools/install_big_domains.py [--pddl-dir <pddlgym/pddl>] [--dry-run]

For each of the eight suite domains <d>:
  <x>.pddl            a byte copy of <d>.pddl
  <x>/                training = <d>/ (training problems) + <d>_test_easy,
                      _test_medium, _test_hard, copied with prefixes te_/tm_/th_
                      (Spanner: training only - LAMA solved 0/150 of its test
                      bands in the reference runs, so they would add no plans)
  <x>_val_id/         byte copies of <d>_val_id / <d>_val_ood, so the
  <x>_val_ood/        protocol's validation (and the checkpoint rule) sees the
                      SAME problems as the p2 runs
where <x> = <d> with its suite suffix replaced by `_xl`. Registered by
pddlgym/__init__.py (_BIG_DOMAINS). The held-out domain of a fold is never
read by training or selection, so zero-shot stays clean; but these models have
trained on their training domains' TEST bands and must never feed an in-domain
table. Every file is recorded in campaign/reports/big_splits_manifest.json.
"""
import argparse
import hashlib
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PDDL = "/nfs/hpc/share/mangannr/PLOI_full_repos/pddlgym/pddlgym/pddl"
DOMS = {"manyblocks_ipcc_big": "manyblocks_xl", "gripper_ipcc": "gripper_xl",
        "miconic_ipcc": "miconic_xl", "visitall_ipcc": "visitall_xl",
        "grid_ipcc": "grid_xl", "logistics_ipcc": "logistics_xl",
        "spanner_ipcc": "spanner_xl", "rovers_ipcc": "rovers_xl"}
BANDS = [("test_easy", "te_"), ("test_medium", "tm_"), ("test_hard", "th_")]
NO_BANDS = {"spanner_ipcc"}


def sha(path):
    return hashlib.sha1(open(path, "rb").read()).hexdigest()[:12]


def copy_dir(src, dst, prefix, files, dry):
    for f in sorted(os.listdir(src)):
        if not f.endswith(".pddl"):
            continue
        out = os.path.join(dst, prefix + f)
        files.append({"src": os.path.relpath(os.path.join(src, f), os.path.dirname(dst)),
                      "dst": os.path.relpath(out, os.path.dirname(dst)), "sha1": sha(os.path.join(src, f))})
        if not dry:
            shutil.copyfile(os.path.join(src, f), out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pddl-dir", default=DEFAULT_PDDL)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    P, manifest = a.pddl_dir, {}
    for d, x in DOMS.items():
        files = []
        for sub in (x, x + "_val_id", x + "_val_ood"):
            if os.path.exists(os.path.join(P, sub)):
                raise SystemExit(f"{sub} exists - move it aside first (never overwrite)")
            if not a.dry_run:
                os.makedirs(os.path.join(P, sub))
        if not a.dry_run:
            shutil.copyfile(os.path.join(P, d + ".pddl"), os.path.join(P, x + ".pddl"))
        copy_dir(os.path.join(P, d), os.path.join(P, x), "", files, a.dry_run)
        if d not in NO_BANDS:
            for band, prefix in BANDS:
                copy_dir(os.path.join(P, f"{d}_{band}"), os.path.join(P, x), prefix, files, a.dry_run)
        for split in ("val_id", "val_ood"):
            copy_dir(os.path.join(P, f"{d}_{split}"), os.path.join(P, f"{x}_{split}"), "", files, a.dry_run)
        n_train = sum(1 for f in files if f["dst"].startswith(x + "/"))
        manifest[x] = {"source": d, "domain_sha1": sha(os.path.join(P, d + ".pddl")),
                       "n_train": n_train, "files": files}
        print(f"{x:16s} training {n_train:4d} problems"
              f"{' (no test bands)' if d in NO_BANDS else ''}")
    if not a.dry_run:
        out = os.path.join(ROOT, "campaign", "reports", "big_splits_manifest.json")
        json.dump(manifest, open(out + ".new", "w"), indent=1)
        os.replace(out + ".new", out)
        print("manifest:", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
