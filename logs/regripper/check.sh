cd /nfs/hpc/share/mangannr/di_ltp/1_di_ltp/ltp; source /nfs/hpc/share/mangannr/anaconda3/etc/profile.d/conda.sh; conda activate di_ltp_1
R=$(awk 'NR==1{print $1}' campaign/SELECTION_RULE)
for b in $(cat logs/regripper/configs.txt); do
 e=$(python tools/select_checkpoint.py --config configs/$b.yaml --expid $b --rule $R --print-epoch 2>/dev/null)
 old=$(python - $b <<'PY'
import json,glob,sys
E=set()
for f in sorted(glob.glob(f"cache/results/{sys.argv[1]}_final/results_*.json")):
  for k,v in json.load(open(f)).get("results",{}).items():
    if "ripper" in k: E|={e["epoch"] for e in v}
print(sorted(E))
PY
)
 echo "$b sel=$e old=$old"
done
