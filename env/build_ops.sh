#!/bin/bash
#SBATCH --job-name=build-ops
#SBATCH --partition=dgx
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=build-%j.out
source /etc/profile.d/modules.sh 2>/dev/null || true
module load cuda/11.8
source $ENV_ROOT/sali/bin/activate
export TORCH_CUDA_ARCH_LIST="8.0"
cd $REPO_ROOT/repos/SALI/lib/ops_align
python setup.py clean --all
python setup.py build develop
echo "build finished"
