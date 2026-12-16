#!/bin/bash
#SBATCH --job-name=pg-hn
#SBATCH --partition=dgx
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/pg-sali-%j.out
# PolypGen (test-only) inference with the seeded SALI reference checkpoints.
# Usage: sbatch scripts/pg_sali.sh 2021   (then 2022, 2023)
set -u
SEED=${1:?give seed: 2021, 2022 or 2023}
R=${REPO_ROOT:-$PWD}
PY=${PY:-$(dirname $R)/envs/sali/bin/python}
D=$R/repos/SALI_hn/snapshot/SALI_hn_seeded_$SEED
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
echo "seed $SEED  host $(hostname)  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# 1. sanity check: SALI's own test dataloader on the converted PolypGen folders
cd $R/repos/SALI
$PY -c "
import sys; sys.path[:0]=['.','dataloaders']
from types import SimpleNamespace as S
from dataloaders import test_dataloader
for sp in ['Positive','Negative']:
    o=S(trainsize=352,testsize=352,pretrained_weights=None,dataset_root='$R/data_ext/PolypGen_vps',mem_freq=5,testsplit=sp)
    L=test_dataloader(o)
    print(sp,'size',L.size)
    print('  first:',L.image_list[0]); print('  gt:',L.gt_list[0])
    print('  case_idx head:',L.case_idx[:6])
    starts=[k for k in range(L.size) if L.case_idx[k]==0]
    print('  sequences (case_idx==0 count):',len(starts))
" || { echo 'DATALOADER CHECK FAILED'; exit 1; }

# 2. inference, best and final checkpoints of this seed
cd $R
status=0
for tag in best final; do
  ck=$D/h3_s${SEED}_${tag}.pth
  if [ ! -f "$ck" ]; then echo "missing $ck"; status=1; continue; fi
  echo "== $ck  $(date)"
  $PY -u scripts/sali_infer_ext.py --dataset_root $R/data_ext/PolypGen_vps \
      --splits Positive Negative --ckpt "$ck" \
      --raw --out_root $R/preds_ext/PolypGen/raw_h3_s${SEED}_${tag} || status=1
done
echo "exit status $status  $(date)"
exit $status
