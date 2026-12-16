#!/bin/bash
#SBATCH --job-name=pic-pns
#SBATCH --partition=dgx
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/pic-pns-%j.out
# PNS+ (released checkpoint) on all PICCOLO splits. Usage, from the vps-repro folder:
#   sbatch scripts/piccolo_pnsplus.sh
set -e
R=${REPO_ROOT:-$PWD}
BASE=${WORK_ROOT:-$(dirname $R)}
export CUDA_HOME=$BASE/envs/cuda117
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
source $BASE/envs/sali/bin/activate
echo "python: $(which python)  host $(hostname)  $(date)"
cd $R/repos/VPS/lib/module/PNS && ls self_cuda_backend.cpython-310*.so
python -c "import sys; sys.path.insert(0,'.'); import torch, self_cuda_backend; print('self_cuda_backend import OK')"
cd $R
python -u scripts/piccolo_pns_prep.py
python -u scripts/run_pnsplus_piccolo.py
for s in Test Validation Train; do echo "$s $(find preds_ext/PICCOLO/PNSPlus/$s -name '*.png' | wc -l)"; done
echo "done $(date)"
