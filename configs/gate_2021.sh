#!/bin/bash
#SBATCH --job-name=gate-s2021
#SBATCH --partition=dgx
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=gate-s2021-%j.out
source /etc/profile.d/modules.sh 2>/dev/null || true
source $ENV_ROOT/sali/bin/activate
cd $REPO_ROOT/repos/SALI_gate
R=$REPO_ROOT/repos/SALI/snapshot/SALI_paper30_seeded_2021
cp $R/s2021_best.pth snapshot/g4sel_s2021.pth
cp $R/s2021_best.pth snapshot/g4_s2021_best.pth
cp $R/s2021_final.pth snapshot/g4_s2021_final.pth
best_t=none; best_d=0
for t in none 0.6 0.7 0.8 0.9; do
  if [ "$t" = none ]; then unset MEM_GATE; else export MEM_GATE=$t; fi
  d=$(python -u test_video.py --dataset_root ./datasets/SUN-SEG --testsplit TestHardDataset/Seen --pth_path snapshot/g4sel_s2021.pth | grep "meandice on frames" | sed 's/.*://')
  echo "tau $t seen_dice $d"
  if python -c "import sys; sys.exit(0 if float('$d') > float('$best_d') else 1)"; then best_t=$t; best_d=$d; fi
done
echo "chosen tau $best_t (seen dice $best_d)"
if [ "$best_t" = none ]; then unset MEM_GATE; else export MEM_GATE=$best_t; fi
status=0
for k in best final; do
  for sp in TestHardDataset/Unseen TestEasyDataset/Unseen; do
    echo "== $k $sp tau $best_t"
    python -u test_video.py --dataset_root ./datasets/SUN-SEG --testsplit $sp --pth_path snapshot/g4_s2021_$k.pth || status=1
  done
done
echo "gate exit status $status"
exit $status
