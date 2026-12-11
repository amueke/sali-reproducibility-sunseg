#!/bin/bash
#SBATCH --job-name=sali448-s2023
#SBATCH --partition=dgx
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=sali448-seeded-2023-%j.out
source /etc/profile.d/modules.sh 2>/dev/null || true
source $ENV_ROOT/sali/bin/activate
cd $REPO_ROOT/repos/SALI
mkdir -p ./snapshot/SALI_448_seeded_2023/
python -u train_video.py --epoch 31 --batchsize 14 --trainsize 448 --seed 2023 --dataset_root ./datasets/SUN-SEG --save_path ./snapshot/SALI_448_seeded_2023/
status=$?
echo "train exit status $status"
exit $status
