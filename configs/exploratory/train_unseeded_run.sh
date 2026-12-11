#!/bin/bash
#SBATCH --job-name=sali-base10-r2
#SBATCH --partition=dgx
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=sali-base10-r2-%j.out
source /etc/profile.d/modules.sh 2>/dev/null || true
source $ENV_ROOT/sali/bin/activate
cd $REPO_ROOT/repos/SALI
mkdir -p ./snapshot/SALI_baseline_run2/
python -u train_video.py --epoch 11 --batchsize 8 --trainsize 352 --dataset_root ./datasets/SUN-SEG --save_path ./snapshot/SALI_baseline_run2/
status=$?
echo "train exit status $status"
exit $status
