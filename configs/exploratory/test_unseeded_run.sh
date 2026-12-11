#!/bin/bash
#SBATCH --job-name=sali-run2-test
#SBATCH --partition=dgx
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=sali-run2-test-%j.out
source /etc/profile.d/modules.sh 2>/dev/null || true
source $ENV_ROOT/sali/bin/activate
cd $REPO_ROOT/repos/SALI
cp snapshot/SALI_baseline_run2/Net_epoch_8_best.pth snapshot/SALI_baseline_run2/run2_epoch8_best.pth
status=0
for ck in snapshot/SALI_baseline_run2/Net_epoch_10.pth snapshot/SALI_baseline_run2/run2_epoch8_best.pth; do
  echo "== $ck"
  python -u test_video.py --dataset_root ./datasets/SUN-SEG --testsplit TestHardDataset/Unseen --pth_path $ck || status=1
done
echo "test exit status $status"
exit $status
