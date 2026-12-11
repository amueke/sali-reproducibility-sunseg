#!/bin/bash
#SBATCH --job-name=sali-test-s2021
#SBATCH --partition=dgx
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=sali-test-seeded-2021-%j.out
source /etc/profile.d/modules.sh 2>/dev/null || true
source $ENV_ROOT/sali/bin/activate
cd $REPO_ROOT/repos/SALI
D=snapshot/SALI_paper30_seeded_2021
cp $D/Net_epoch_30.pth $D/s2021_final.pth
cp $D/Net_epoch_1_best.pth $D/s2021_best.pth
status=0
for ck in $D/s2021_final.pth $D/s2021_best.pth; do
  echo "== $ck"
  python -u test_video.py --dataset_root ./datasets/SUN-SEG --testsplit TestHardDataset/Unseen --pth_path $ck || status=1
done
echo "test exit status $status"
exit $status
