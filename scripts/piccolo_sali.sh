#!/bin/bash
#SBATCH --job-name=pic-sali
#SBATCH --partition=dgx
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/pic-sali-%j.out
# PICCOLO (test-only) inference with the seeded SALI checkpoints, best and final.
# Usage (from the vps-repro folder):
#   sbatch scripts/piccolo_sali.sh ref 2021      # reference recipe; then 2022, 2023
#   sbatch scripts/piccolo_sali.sh hn  2021      # hard-negative model; then 2022, 2023
# Optional third argument: splits to run (default "Test"), e.g. "Test Validation Train".
set -u
MODEL=${1:?give model: ref or hn}
SEED=${2:?give seed: 2021, 2022 or 2023}
SPLITS=${3:-Test}
R=${REPO_ROOT:-$PWD}
PY=${ENV_ROOT:-$R/../envs}/sali/bin/python
DATA=$R/data_ext/PICCOLO_vps
case $MODEL in
  ref) D=$R/repos/SALI/snapshot/SALI_paper30_seeded_$SEED; PRE=s${SEED} ;;
  hn)  D=$R/repos/SALI_hn/snapshot/SALI_hn_seeded_$SEED;   PRE=h3_s${SEED} ;;
  *)   echo "model must be ref or hn"; exit 1 ;;
esac
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
echo "model $MODEL  seed $SEED  splits $SPLITS  host $(hostname)  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# 1. sanity check: SALI's own test dataloader must find every PICCOLO frame
cd $R/repos/SALI
$PY -c "
import sys; sys.path[:0]=['.','dataloaders']
from types import SimpleNamespace as S
from dataloaders import test_dataloader
for sp in '$SPLITS'.split():
    o=S(trainsize=352,testsize=352,pretrained_weights=None,dataset_root='$DATA',mem_freq=5,testsplit=sp)
    L=test_dataloader(o)
    print(sp,'size',L.size,' sequences',sum(1 for k in range(L.size) if L.case_idx[k]==0))
    print('  first:',L.image_list[0]); print('  gt:',L.gt_list[0])
    assert L.size>0, 'dataloader found no frames: rerun piccolo_to_vps.py with --jpg'
" || { echo 'DATALOADER CHECK FAILED'; exit 1; }

# 2. inference (raw probabilities, as for PolypGen)
cd $R
status=0
for tag in best final; do
  ck=$D/${PRE}_${tag}.pth
  if [ ! -f "$ck" ]; then echo "missing $ck"; status=1; continue; fi
  echo "== $ck  $(date)"
  $PY -u scripts/sali_infer_ext.py --dataset_root $DATA --splits $SPLITS --ckpt "$ck" \
      --raw --out_root $R/preds_ext/PICCOLO/raw_${PRE}_${tag} || status=1
done
for tag in best final; do
  echo "$tag maps: $(find $R/preds_ext/PICCOLO/raw_${PRE}_${tag} -name '*.png' 2>/dev/null | wc -l)"
done
echo "exit status $status  $(date)"
exit $status
