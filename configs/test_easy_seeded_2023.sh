#!/bin/bash
#SBATCH --job-name=sali-easy-s2023
#SBATCH --partition=dgx
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=sali-easy-seeded-2023-%j.out
source /etc/profile.d/modules.sh 2>/dev/null || true
source $ENV_ROOT/sali/bin/activate
cd $REPO_ROOT/repos/SALI
D=snapshot/SALI_paper30_seeded_2023
status=0
for ck in $D/s2023_final.pth $D/s2023_best.pth; do
  echo "== $ck"
  python -u test_video.py --dataset_root ./datasets/SUN-SEG --testsplit TestEasyDataset/Unseen --pth_path $ck || status=1
done
echo "test exit status $status"
exit $status
