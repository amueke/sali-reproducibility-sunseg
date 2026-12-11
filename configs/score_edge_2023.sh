#!/bin/bash
#SBATCH --job-name=scedge-s2023
#SBATCH --partition=dgx
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=score-edge-s2023-%j.out
source /etc/profile.d/modules.sh 2>/dev/null || true
source $ENV_ROOT/sali/bin/activate
cd $REPO_ROOT
status=0
for k in best final; do
  T=e2_s2023_$k
  mkdir -p preds_seeded/$T
  ln -sfn $REPO_ROOT/repos/SALI_edge/res/$T/SUN-SEG preds_seeded/$T/SALI
  python -u scripts/eval_resumable.py --pred_set own --pred_root preds_seeded/$T --models SALI --splits TestEasyDataset/Unseen TestHardDataset/Unseen --tag ${T}_v2 --workers 30 || status=1
done
echo "score exit status $status"
exit $status
