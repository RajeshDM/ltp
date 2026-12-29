#!/bin/bash
# Per-folder checksums of the problem folders the 2026-11 protocol uses (both
# accounts must match; campaign/sync_second.sh compares them). Arg: pddlgym root.
P=$1/pddlgym/pddl
cd "$P" || exit 1
md5sum ../__init__.py | awk '{print "__init__.py", $1}'
for b in manyblocks_ipcc_big gripper_ipcc miconic_ipcc visitall_ipcc grid_ipcc logistics_ipcc spanner_ipcc rovers_ipcc grid_typed_ipcc logistics_typed_ipcc; do
  [ -f $b.pddl ] && echo "$b.pddl $(md5sum < $b.pddl | cut -c1-12)"
  for s in "" _val_id _val_ood _test_easy _test_medium _test_hard; do
    d=$b$s; [ -d $d ] || { echo "$d MISSING"; continue; }
    echo "$d $(ls $d | grep -c '\.pddl$') $(cd $d && ls | grep '\.pddl$' | sort | xargs cat | md5sum | cut -c1-12)"
  done
done
# Bigger-data pilot envs (tools/install_big_domains.py): training + Val splits.
for b in manyblocks_xl gripper_xl miconic_xl visitall_xl grid_xl logistics_xl spanner_xl rovers_xl; do
  [ -f $b.pddl ] && echo "$b.pddl $(md5sum < $b.pddl | cut -c1-12)"
  for s in "" _val_id _val_ood; do
    d=$b$s; [ -d $d ] || { echo "$d MISSING"; continue; }
    echo "$d $(ls $d | grep -c '\.pddl$') $(cd $d && ls | grep '\.pddl$' | sort | xargs cat | md5sum | cut -c1-12)"
  done
done
# IPC-2023 extra training domains (tools/install_ext_domains.py): no test bands.
for b in childsnack_ipc23 ferry_ipc23 floortile_ipc23 satellite_ipc23 sokoban_ipc23 transport_ipc23; do
  [ -f $b.pddl ] && echo "$b.pddl $(md5sum < $b.pddl | cut -c1-12)"
  for s in "" _val_id _val_ood; do
    d=$b$s; [ -d $d ] || { echo "$d MISSING"; continue; }
    echo "$d $(ls $d | grep -c '\.pddl$') $(cd $d && ls | grep '\.pddl$' | sort | xargs cat | md5sum | cut -c1-12)"
  done
done
