#!/usr/bin/env python3
"""Install the IPC 2023 learning-track benchmark as domains ipc2023_<d> (C1).

    python tools/install_ipc2023.py                 # downloads the benchmark (git)
    python tools/install_ipc2023.py --src <clone of ipc2023-learning/benchmarks>

Writes data/ipc2023 (ploi/ipc2023.py registers it; the pddlgym fork is not
touched). Per domain:

    ipc2023_<d>.pddl              the domain
    ipc2023_<d>/                  training/easy without the 20 below
    ipc2023_<d>_val_id/           10 of training/easy, over all sizes
    ipc2023_<d>_val_ood/          10 of the 30 largest of training/easy: the loss
                                  that picks the checkpoint
    ipc2023_<d>_test_easy|medium|hard/   testing/*, all 30 each
    reference_steps.json          best published plan length per test problem

No test problem is used for training or validation. (The largest training
problems are only sampled, not all held out, so that models still train on them.)

The PDDL is changed only where pddlgym cannot read it, without changing the
problem: see rewrite_domain / rewrite_problem in tools/install_ext_domains.py,
and here blocksworld's bare one-literal precondition and its `- object` in an
untyped domain. The result is compared with campaign/reports/
ipc2023_manifest.json, so every machine has the same files.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
from install_ext_domains import rewrite_domain, rewrite_problem  # noqa: E402
from ploi import ipc2023  # noqa: E402

URL = "https://github.com/ipc2023-learning/benchmarks"
COMMIT = "19d6a8ad4b354328154a2cc1f1a95f7c09fa9db6"
MANIFEST = os.path.join(ROOT, "campaign", "reports", "ipc2023_manifest.json")


def number(filename):
    return int(re.sub(r"\D", "", filename))


def split_training(files):
    """(train, val_id, val_ood): files are numbered by size, p01 the smallest."""
    files = sorted(files, key=number)
    val_ood = files[-30:][1::3]
    rest = [f for f in files if f not in val_ood]
    val_id = [rest[round((i + 0.5) * len(rest) / 10 - 0.5)] for i in range(10)]
    return [f for f in rest if f not in val_id], val_id, val_ood


def domain_text(d, text):
    text = rewrite_domain(d, text)
    if d == "blocksworld":
        text = re.sub(r"(:precondition\s+)(\((?!and\b)[^()]*\))", r"\1(and \2)", text)
    return text


def problem_text(d, text):
    text = rewrite_problem(d, text)
    if d == "blocksworld":
        text = text.replace(" - object)", ")")
    return text


def install(src, dest):
    """Writes everything; returns {folder: [files, sha1]}."""
    bounds = json.load(open(os.path.join(src, "solutions", "upper_bounds.json")))
    manifest, steps = {}, {}
    for d in ipc2023.DOMAINS:
        name = ipc2023.PREFIX + d
        with open(os.path.join(src, d, "domain.pddl")) as f:
            text = domain_text(d, f.read())
        with open(os.path.join(dest, name + ".pddl"), "w") as f:
            f.write(text)
        manifest[name + ".pddl"] = [1, hashlib.sha1(text.encode()).hexdigest()]
        easy = [f for f in os.listdir(os.path.join(src, d, "training", "easy")) if f.endswith(".pddl")]
        train, val_id, val_ood = split_training(easy)
        folders = {"": ("training/easy", train), "_val_id": ("training/easy", val_id),
                   "_val_ood": ("training/easy", val_ood)}
        for band in ("easy", "medium", "hard"):
            folders["_test_" + band] = (f"testing/{band}", [f"p{i:02d}.pddl" for i in range(1, 31)])
        for suffix, (sub, files) in folders.items():
            folder, digest = name + suffix, hashlib.sha1()
            os.makedirs(os.path.join(dest, folder))
            for f in sorted(files):
                with open(os.path.join(src, d, sub, f)) as g:
                    text = problem_text(d, g.read())
                with open(os.path.join(dest, folder, f), "w") as g:
                    g.write(text)
                digest.update(f"{f} {len(text)} ".encode() + text.encode())
                if sub.startswith("testing"):
                    steps[f"{folder}/{f}"] = bounds[f"{d}/{sub}/{f}"]
            manifest[folder] = [len(files), digest.hexdigest()]
        print(f"{name}: " + ", ".join(f"{s.lstrip('_') or 'train'} {len(fs)}" for s, (_, fs) in folders.items()))
    with open(os.path.join(dest, "reference_steps.json"), "w") as f:
        json.dump(steps, f, indent=0)
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", help="an existing clone; default: download")
    ap.add_argument("--write-manifest", action="store_true", help="record the result as the expected one")
    args = ap.parse_args()
    dest = ipc2023.data_dir()
    if os.path.exists(dest):
        sys.exit(f"{dest} exists; caches and results refer to it. Move it away to install again.")
    partial = dest + ".partial"
    shutil.rmtree(partial, ignore_errors=True)
    os.makedirs(partial)
    src = args.src
    if not src:
        src = os.path.join(partial, "download")
        subprocess.run(["git", "clone", "-q", URL, src], check=True)
        subprocess.run(["git", "-C", src, "checkout", "-q", COMMIT], check=True)
    manifest = install(src, partial)
    shutil.rmtree(os.path.join(partial, "download"), ignore_errors=True)
    if args.write_manifest:
        with open(MANIFEST, "w") as f:
            json.dump({"source": URL, "commit": COMMIT, "folders": manifest}, f, indent=0)
    expected = json.load(open(MANIFEST))["folders"]
    wrong = sorted(k for k in expected.keys() | manifest.keys() if expected.get(k) != manifest.get(k))
    if wrong:
        sys.exit(f"NOT installed: differs from {os.path.relpath(MANIFEST, ROOT)} in {wrong[:5]} "
                 f"(files left in {partial})")
    os.rename(partial, dest)
    print(f"installed {len(manifest)} files/folders in {dest}, identical to the manifest")


if __name__ == "__main__":
    main()
