#!/bin/bash
# helpful_agree.sh JSONL STEM OUT: logs/blocks_dive/helpful_agree.py on a preempt node
cd /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp
source /nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh && conda activate di_ltp_1
export PYTHONHASHSEED=0
python logs/blocks_dive/helpful_agree.py "$1" "$2" --per-band 12 --every 5 --max-steps 500 ${4:+--epoch $4} > "$3" 2>&1
