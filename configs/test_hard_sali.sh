#!/bin/bash
#SBATCH --job-name=sali-test
#SBATCH --partition=dgx
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=sali-test-%j.out
source /etc/profile.d/modules.sh 2>/dev/null || true
module load cuda/11.8
source $ENV_ROOT/sali/bin/activate
cd $REPO_ROOT/repos/SALI
python test_video.py --dataset_root ./datasets/SUN-SEG --testsplit TestHardDataset/Unseen --pth_path ./snapshot/Net_epoch_8_best.pth
echo "test finished"
