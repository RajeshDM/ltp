#!/usr/bin/env python3
"""Install the IPC-2023 learning-track domains we lack as extra TRAINING domains (C1).

    python tools/install_ext_domains.py --src <ipc2023-learning/benchmarks> [--dry-run]

For each of childsnack, ferry, floortile, satellite, sokoban, transport:
  <name>_ipc23.pddl          the domain, rewritten only where pddlgym or the
                             representation cannot read it (below)
  <name>_ipc23/              training = training/easy minus Val-ID
  <name>_ipc23_val_id/       every 5th training/easy problem (20, all sizes)
  <name>_ipc23_val_ood/      the 20 smallest testing/easy problems
testing/medium and testing/hard are never read. The splits are registered by
pddlgym/__init__.py (_EXT_DOMAINS + the _PROTOCOL_SPLITS loop) and every file
is recorded in campaign/reports/ext_splits_manifest.json.

Rewrites (semantics-preserving):
  - grouped typed lists `?a ?b - t` are expanded to `?a - t ?b - t`
    (pddlgym's parser reads one type per variable);
  - transport's type hierarchy (vehicle, package - locatable) is kept: every
    action parameter has a leaf type, so only predicate declarations mention
    `locatable` (audit_featurizer WARNs on it; it changes no edge);
  - sokoban's direction constants (in no schema) move to the problems' objects;
  - childsnack's constant `kitchen` (constants are outside the representation)
    becomes a parameter ?k - place with a static precondition (is_kitchen ?k);
    each problem declares `kitchen - place` and adds (is_kitchen kitchen).
"""
import argparse
import hashlib
import json
import os
import re
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOMS = ["childsnack", "ferry", "floortile", "satellite", "sokoban", "transport"]
N_VAL = 20


def expand_groups(text):
    """`?a ?b - t` -> `?a - t ?b - t` inside every typed variable list."""
    def fix(m):
        names, typ = m.group(1).split(), m.group(2)
        return " ".join(f"{n} - {typ}" for n in names)
    return re.sub(r"((?:\?[\w-]+\s+)+?\?[\w-]+)\s+-\s+([\w-]+)", lambda m: fix(m) if len(m.group(1).split()) > 1 else m.group(0), text)


def rewrite_domain(name, text):
    text = expand_groups(text)
    if name == "childsnack":
        text = re.sub(r"\(:constants[^)]*\)\s*", "", text)
        text = text.replace("(notexist ?s - sandwich)", "(notexist ?s - sandwich)\n    (is_kitchen ?k - place)")
        text = text.replace(":parameters (?s - sandwich ?t - tray)", ":parameters (?s - sandwich ?t - tray ?k - place)")
        text = text.replace("(at ?t kitchen))", "(at ?t ?k)\n        (is_kitchen ?k))")
        assert "kitchen)" not in text.replace("is_kitchen", ""), "childsnack: a constant use was not compiled"
    if name == "sokoban":
        # no schema mentions the four direction constants; they move to the
        # problems' objects (pddlgym re-serializes the task for FD and lists
        # them as objects, which FD rejects next to the domain's :constants)
        text = re.sub(r"\(:constants[^)]*\)\s*", "", text)
        assert "constants" not in text
    return text


def rewrite_problem(name, text):
    if name == "childsnack":
        text = text.replace("(:objects", "(:objects\n    kitchen - place", 1)
        text = text.replace("(:init", "(:init\n    (is_kitchen kitchen)", 1)
    if name == "sokoban":
        text = text.replace("(:objects", "(:objects\n    down up left right - direction", 1)
    return text


def n_objects(path):
    body = open(path).read()
    m = re.search(r"\(:objects(.*?)\)", body, re.S)
    return len([t for t in m.group(1).split() if t != "-"]) if m else 0


def sha(path):
    return hashlib.sha1(open(path, "rb").read()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--pddl-dir", default="/nfs/hpc/share/mangannr/PLOI_full_repos/pddlgym/pddlgym/pddl")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--domains", default=",".join(DOMS), help="comma list (default: all six)")
    args = ap.parse_args()
    old = os.path.join(ROOT, "campaign", "reports", "ext_splits_manifest.json")
    manifest = json.load(open(old)) if os.path.exists(old) else {}
    for d in args.domains.split(","):
        name = f"{d}_ipc23"
        train = sorted(os.listdir(os.path.join(args.src, d, "training", "easy")), key=lambda f: int(re.sub(r"\D", "", f) or 0))
        val_id = train[2::5][:N_VAL]
        tr = [f for f in train if f not in val_id]
        test_easy = os.listdir(os.path.join(args.src, d, "testing", "easy"))
        val_ood = sorted(test_easy, key=lambda f: (n_objects(os.path.join(args.src, d, "testing", "easy", f)), f))[:N_VAL]
        splits = {name: ("training/easy", tr), f"{name}_val_id": ("training/easy", val_id),
                  f"{name}_val_ood": ("testing/easy", val_ood)}
        manifest[name] = {"source": f"ipc2023-learning/benchmarks/{d}", "splits": {}}
        print(f"{name}: train {len(tr)}, val_id {len(val_id)}, val_ood {len(val_ood)} "
              f"(objects: train <= {max(n_objects(os.path.join(args.src, d, 'training/easy', f)) for f in tr)}, "
              f"val_ood {min(n_objects(os.path.join(args.src, d, 'testing/easy', f)) for f in val_ood)}-"
              f"{max(n_objects(os.path.join(args.src, d, 'testing/easy', f)) for f in val_ood)})")
        if args.dry_run:
            continue
        dom_out = os.path.join(args.pddl_dir, name + ".pddl")
        open(dom_out, "w").write(rewrite_domain(d, open(os.path.join(args.src, d, "domain.pddl")).read()))
        manifest[name]["domain_sha"] = sha(dom_out)
        for folder, (sub, files) in splits.items():
            dest = os.path.join(args.pddl_dir, folder)
            if os.path.isdir(dest):
                shutil.move(dest, dest + ".old_ext")
            os.makedirs(dest)
            for f in files:
                out = os.path.join(dest, f"{d}_{'test_' if sub.startswith('testing') else ''}{f}")
                open(out, "w").write(rewrite_problem(d, open(os.path.join(args.src, d, sub, f)).read()))
            manifest[name]["splits"][folder] = {"from": sub, "files": sorted(os.listdir(dest))}
    if not args.dry_run:
        out = os.path.join(ROOT, "campaign", "reports", "ext_splits_manifest.json")
        json.dump(manifest, open(out, "w"), indent=1)
        print("manifest ->", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
