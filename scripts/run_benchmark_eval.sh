#!/usr/bin/env bash
# Score the 13 benchmark competitors with the official VPS toolbox (post-fix), resumable.
# Usage (WSL, env 'sali'):  bash $REPO_ROOT/scripts/run_benchmark_eval.sh [workers]
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
W="${1:-20}"
cd "$ROOT"
python scripts/eval_resumable.py --pred_set released --pred_root "$HOME/vps_bench" --tag benchmark13 \
  --models 2015-MICCAI-UNet 2018-TMI-UNet++ 2020-MICCAI-ACSNet 2020-MICCAI-PraNet 2021-MICCAI-SANet \
           2019-TPAMI-COSNet 2020-AAAI-PCSA 2020-MICCAI-23DCNN 2020-TIP-MATNet 2021-ICCV-DCFNet \
           2021-ICCV-FSNet 2021-MICCAI-PNSNet 2021-NIPS-AMD \
  --skip_missing --workers "$W" 2>&1 | tee -a "$ROOT/notes/benchmark_eval.log"
