#!/bin/bash
#SBATCH --job-name=pg-pns
#SBATCH --partition=dgx
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/pg-pns-%j.out
# Build the PNS+ CUDA module for Python 3.10 (sali env), then run PNS+ on PolypGen.
set -e
BASE=${BASE:-$(dirname ${REPO_ROOT:-$PWD})}
R=$BASE/vps-repro
export CUDA_HOME=$BASE/envs/cuda117
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export CPATH=$CUDA_HOME/include/python3.10:${CPATH:-}
export TORCH_CUDA_ARCH_LIST="8.0"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
source $BASE/envs/sali/bin/activate
echo "python: $(which python)  $(python --version)"; nvcc --version | tail -1
cd $R/repos/VPS/lib/module/PNS
if ! ls self_cuda_backend.cpython-310*.so >/dev/null 2>&1; then
  python setup.py build_ext --inplace
fi
ls -l self_cuda_backend*.so
python -c "import sys; sys.path.insert(0,'.'); import torch, self_cuda_backend; print('self_cuda_backend import OK')"
cd $R
python -u scripts/run_pnsplus_ext.py
for s in Positive Negative; do echo "$s $(find preds_ext/PolypGen/PNSPlus/$s -name '*.png' | wc -l)"; done
echo "done $(date)"
