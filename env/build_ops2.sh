#!/bin/bash
#SBATCH --job-name=cuda-build
#SBATCH --partition=dgx
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=cuda-build-%j.out
set -e
BASE=$WORK_ROOT
CONDA=conda
export CONDA_PKGS_DIRS=$BASE/conda_pkgs
export CONDA_REPORT_ERRORS=false
if [ ! -x $BASE/envs/cuda117/bin/nvcc ]; then
  $CONDA create -y -p $BASE/envs/cuda117 -c nvidia/label/cuda-11.7.1 cuda-toolkit=11.7
fi
export CUDA_HOME=$BASE/envs/cuda117
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
if [ ! -f $CUDA_HOME/include/python3.10/Python.h ]; then $CONDA install -y -p $CUDA_HOME python=3.10; fi
export CPATH=$CUDA_HOME/include/python3.10:$CPATH
nvcc --version
source $BASE/envs/sali/bin/activate
export TORCH_CUDA_ARCH_LIST="8.0"
cd $BASE/vps-repro/repos/SALI/lib/ops_align
python setup.py clean --all
python setup.py build develop
echo "build finished"
