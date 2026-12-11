#!/bin/bash
#SBATCH --job-name=tedge-s2023
#SBATCH --partition=dgx
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=test-edge-s2023-%j.out
source /etc/profile.d/modules.sh 2>/dev/null || true
source $ENV_ROOT/sali/bin/activate
cd $REPO_ROOT/repos/SALI_edge
D=snapshot/SALI_edge_seeded_2023
B=$(ls -v $D/Net_epoch_*_best.pth | tail -n 1)
echo "best checkpoint: $B"
cp $D/Net_epoch_30.pth $D/e2_s2023_final.pth
cp $B $D/e2_s2023_best.pth
status=0
for k in final best; do
  for sp in TestHardDataset/Unseen TestEasyDataset/Unseen; do
    echo "== $k $sp"
    python -u test_video.py --dataset_root ./datasets/SUN-SEG --testsplit $sp --pth_path $D/e2_s2023_$k.pth --testsize 352 --trainsize 352 || status=1
  done
done
echo "test exit status $status"
exit $status
