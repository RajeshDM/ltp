#!/usr/bin/env python3
"""Install `<d>_xl_val_band`: the validation split of the bigger-data runs (C1).

The `_xl` envs train on each domain's training problems PLUS its test bands
(tools/install_big_domains.py), so their Val-ID/Val-OOD - byte copies of the
p2 splits, 1-1.5x the training sizes - sit INSIDE the training size range
(Blocks: training 6-9 and 11-40 blocks, Val-OOD 10). They measure nothing
about the large problems the bigger-data runs exist for. Decided 2026-12-06
(user): validate on problems from the band sizes instead.

Per suite domain, COUNT_PER_BAND unused candidates from each of easy, medium
and hard (tools/build_splits.py wrote 100 per band, tools/install_splits.py
installed 50): LAMA-solved only (the loss needs plans), round-robin over
sizes, never a file whose content is in the domain's installed test bands or
its _xl training folder (checked by hash here, not trusted). Files are
prefixed ve_/vm_/vh_ by band.

Spanner has no LAMA-solved band problem (LAMA times out on them) and spanner_xl
trains on its training problems only (3-8 nuts), so its val_band is its
Val-OOD (9-10 nuts), which already lies above its training range.

Registered by the pddlgym fork as PDDLEnv<D>_xlValband... via _PROTOCOL_SPLITS
("val_band", "ValBand"); main.py reads it as `<d>_xl@val_band`.
Writes campaign/reports/val_band_manifest.json. Refuses to overwrite an
installed folder.

    python tools/install_val_band.py [--dry-run] [--pddl-dir DIR]
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from build_splits import PDDL, size_of  # noqa: E402

BUILD = "/nfs/hpc/share/mangannr/di_ltp/splits_build"
COUNT_PER_BAND = 10
BANDS = (("easy", "ve_"), ("medium", "vm_"), ("hard", "vh_"))
DOMAINS = ["manyblocks", "gripper", "miconic", "visitall", "grid", "logistics", "rovers"]


def _h(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def pick(domain, band, taken_hashes):
    cand = os.path.join(BUILD, domain, band)
    res = json.load(open(os.path.join(cand, "solve_results.json")))
    by_size = collections.defaultdict(list)
    for f in sorted(os.listdir(cand)):
        p = os.path.join(cand, f)
        if f.endswith(".pddl") and res.get(f, {}).get("solved") and _h(p) not in taken_hashes:
            by_size[size_of(domain, p)].append(f)
    chosen = []
    while len(chosen) < COUNT_PER_BAND and any(by_size.values()):
        for s in sorted(by_size):
            if by_size[s] and len(chosen) < COUNT_PER_BAND:
                chosen.append((s, by_size[s].pop(0)))
    if len(chosen) < COUNT_PER_BAND:
        raise SystemExit(f"{domain}/{band}: only {len(chosen)} unused solved problems")
    return [dict(file=f, size=s, band=band, lama_plan_length=res[f].get("plan_length"),
                 lama_seconds=res[f].get("seconds")) for s, f in sorted(chosen)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pddl-dir", default=PDDL)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    P, manifest = a.pddl_dir, {}
    big = json.load(open(os.path.join(ROOT, "campaign", "reports", "big_splits_manifest.json")))
    for d in DOMAINS + ["spanner"]:
        xl = f"{d}_xl"
        dest = os.path.join(P, f"{xl}_val_band")
        if os.path.exists(dest):
            raise SystemExit(f"{dest} exists; not overwriting")
        src = big[xl]["source"]
        taken = {_h(p) for p in glob.glob(os.path.join(P, xl, "*.pddl"))}
        for sp in ("test_easy", "test_medium", "test_hard", "val_id", "val_ood"):
            taken |= {_h(p) for p in glob.glob(os.path.join(P, f"{src}_{sp}", "*.pddl"))}
        if d == "spanner":
            rows = [dict(file=os.path.basename(p), size=size_of(d, p), band="val_ood")
                    for p in sorted(glob.glob(os.path.join(P, f"{xl}_val_ood", "*.pddl")))]
            copies = [(os.path.join(P, f"{xl}_val_ood", r["file"]), r["file"]) for r in rows]
        else:
            rows, copies = [], []
            for band, prefix in BANDS:
                for r in pick(d, band, taken):
                    rows.append(r)
                    copies.append((os.path.join(BUILD, d, band, r["file"]), prefix + r["file"]))
        sizes = [r["size"] for r in rows]
        print(f"{xl}_val_band: {len(rows)} problems, sizes {min(sizes)}-{max(sizes)}")
        manifest[xl] = rows
        if not a.dry_run:
            os.makedirs(dest)
            for s, f in copies:
                shutil.copy(s, os.path.join(dest, f))
    if not a.dry_run:
        out = os.path.join(ROOT, "campaign", "reports", "val_band_manifest.json")
        json.dump(manifest, open(out, "w"), indent=1)
        print("wrote", out)


if __name__ == "__main__":
    main()
