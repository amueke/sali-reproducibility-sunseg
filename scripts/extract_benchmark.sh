#!/usr/bin/env bash
# Extract the Easy-/Hard-Unseen maps of the 13 benchmark competitors from Benchmark.tar
# onto WSL's own disk (~/vps_bench), which is much faster than writing to C:.
# Usage (WSL):  bash $REPO_ROOT/scripts/extract_benchmark.sh
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TAR="$ROOT/preds/released/Benchmark.tar"
DEST="$HOME/vps_bench"
MODELS="2015-MICCAI-UNet 2018-TMI-UNet++ 2019-TPAMI-COSNet 2020-AAAI-PCSA 2020-MICCAI-23DCNN 2020-MICCAI-ACSNet 2020-MICCAI-PraNet 2020-TIP-MATNet 2021-ICCV-DCFNet 2021-ICCV-FSNet 2021-MICCAI-PNSNet 2021-MICCAI-SANet 2021-NIPS-AMD"
mkdir -p "$DEST"
PATTERNS=()
for m in $MODELS; do PATTERNS+=("Benchmark/$m/TestEasyDataset/Unseen/*" "Benchmark/$m/TestHardDataset/Unseen/*"); done
echo "Extracting 13 models (Unseen splits only) to $DEST ... (about 5-15 minutes)"
tar -xf "$TAR" -C "$DEST" --strip-components=1 --warning=no-unknown-keyword --wildcards \
    --exclude='*/._*' --exclude='*.DS_Store' "${PATTERNS[@]}"
echo "Maps per model (expected 12351 / 8640; MATNet and FSNet have a few fewer, handled at scoring):"
for m in $MODELS; do
  e=$(find "$DEST/$m/TestEasyDataset/Unseen" -name '*.png' | wc -l)
  h=$(find "$DEST/$m/TestHardDataset/Unseen" -name '*.png' | wc -l)
  echo "  $m  Easy $e  Hard $h"
done
echo "Next: bash $ROOT/scripts/run_benchmark_eval.sh"
