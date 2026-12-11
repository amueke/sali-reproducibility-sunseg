#!/usr/bin/env bash
# Run released SALI checkpoint on SUN-SEG Easy-Unseen and Hard-Unseen (WSL2, conda env "sali").
# Usage (from anywhere):  bash $REPO_ROOT/scripts/run_sali.sh
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CKPT="$(ls "$ROOT"/weights/SALI/*.pth 2>/dev/null | head -1)"
[ -z "$CKPT" ] && { echo "No .pth found in $ROOT/weights/SALI/ - download the SALI checkpoint first."; exit 1; }
echo "Checkpoint: $CKPT"
cd "$ROOT/repos/SALI"
for SPLIT in TestEasyDataset/Unseen TestHardDataset/Unseen; do
  echo "=== $SPLIT ==="
  python test_video.py --dataset_root "$ROOT/data/SUN-SEG" --testsplit "$SPLIT" \
         --pth_path "$CKPT" --testsize 352 --mem_freq 5 2>&1 | tee -a "$ROOT/notes/sali_inference.log"
  NAME="$(basename "$CKPT" .pth)"
  SRC="res/$NAME/SUN-SEG/$SPLIT"
  DST="$ROOT/preds/own/SALI/$SPLIT"
  mkdir -p "$DST"
  cp -r "$SRC"/. "$DST"/
  echo "Copied $(find "$DST" -name '*.png' | wc -l) maps to $DST"
done
echo "Done. Next (Windows, Anaconda Prompt): python scripts\\eval_resumable.py --pred_set own --models SALI --workers 16"
