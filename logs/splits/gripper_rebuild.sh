#!/bin/bash
set -eu
cd /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp
source /nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh && conda activate di_ltp_1
B=/nfs/hpc/share/mangannr/di_ltp/splits_build
# candidates are generated on cn-e03 (the compiled generator fails silently on some share nodes)
python tools/solve_split_candidates.py --build $B --domain gripper --splits easy,medium --timeout 600 --workers 15
python tools/install_splits.py --build $B --domains gripper --replace --dry-run --skip-typed
