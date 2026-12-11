#!/bin/bash
#SBATCH --job-name=sali-easy-s2022
#SBATCH --partition=dgx
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=sali-easy-seeded-2022-%j.out
source /etc/profile.d/modules.sh 2>/dev/null || true
source $ENV_ROOT/sali/bin/activate
cd $REPO_ROOT/repos/SALI
D=snapshot/SALI_paper30_seeded_2022
status=0
for ck in $D/s2022_final.pth $D/s2022_best.pth; do
  echo "== $ck"
  python -u test_video.py --dataset_root ./datasets/SUN-SEG --testsplit TestEasyDataset/Unseen --pth_path $ck || status=1
done
echo "test exit status $status"
exit $status
