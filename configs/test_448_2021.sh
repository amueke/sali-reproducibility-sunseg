#!/bin/bash
#SBATCH --job-name=t448-s2021
#SBATCH --partition=dgx
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=test-448-s2021-%j.out
source /etc/profile.d/modules.sh 2>/dev/null || true
source $ENV_ROOT/sali/bin/activate
cd $REPO_ROOT/repos/SALI
D=snapshot/SALI_448_seeded_2021
cp $D/Net_epoch_30.pth $D/t448_s2021_final.pth
cp $D/Net_epoch_6_best.pth $D/t448_s2021_best.pth
status=0
for k in final best; do
  for sp in TestHardDataset/Unseen TestEasyDataset/Unseen; do
    echo "== $k $sp"
    python -u test_video.py --dataset_root ./datasets/SUN-SEG --testsplit $sp --pth_path $D/t448_s2021_$k.pth --testsize 448 --trainsize 448 || status=1
  done
done
echo "test exit status $status"
exit $status
