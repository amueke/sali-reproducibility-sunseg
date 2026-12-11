"""
Wrapper around the official VPS evaluation toolbox (repos/VPS/eval/vps_evaluator.py).

Why a wrapper: the official script hard-codes a fixed list of allowed model names
(so 'SALI' is rejected), uses relative default paths, and only reports maxEm/maxDice
by default. This calls the SAME eval_engine_vps() code unchanged, but lets us:
  - pass any model folder name (PNSPlus, SALI, ...)
  - point at our project folders
  - report both mean and max E-measure / Dice
  - write results into results/eval_raw/<tag>/

Run on Linux / WSL / macOS (the toolbox splits paths on '/', so native Windows Python fails).

Usage (from project root):
  python scripts/run_eval.py --pred_set own --models PNSPlus SALI
  python scripts/run_eval.py --pred_set released --models PNSPlus SALI
"""
import argparse, os, sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.join(ROOT, 'repos', 'VPS', 'eval')

p = argparse.ArgumentParser()
p.add_argument('--pred_set', choices=['own', 'released'], default='own')
p.add_argument('--models', nargs='+', default=['PNSPlus', 'SALI'])
p.add_argument('--splits', nargs='+', default=['TestEasyDataset/Unseen', 'TestHardDataset/Unseen'])
p.add_argument('--metrics', nargs='+',
               default=['Smeasure', 'meanEm', 'maxEm', 'wFmeasure', 'meanDice', 'maxDice'])
p.add_argument('--gt_root', default=os.path.join(ROOT, 'data', 'SUN-SEG'))
a = p.parse_args()

pred_root = os.path.join(ROOT, 'preds', a.pred_set)
tag = a.pred_set + '_' + '-'.join(a.models)
out_dir = os.path.join(ROOT, 'results', 'eval_raw', tag) + '/'
os.makedirs(out_dir, exist_ok=True)

# integrity check: every GT case folder must exist in the prediction folder
for split in a.splits:
    gt_cases = set(os.listdir(os.path.join(a.gt_root, split, 'GT')))
    for m in a.models:
        pdir = os.path.join(pred_root, m, split)
        if not os.path.isdir(pdir):
            sys.exit(f'Missing predictions: {pdir}')
        missing = gt_cases - set(os.listdir(pdir))
        if missing:
            sys.exit(f'{m} {split}: {len(missing)} case folders missing, e.g. {sorted(missing)[:3]}')

sys.path.insert(0, EVAL_DIR)
os.chdir(EVAL_DIR)              # metrics.py is imported relative to the eval folder
import vps_evaluator           # official code, unmodified

opt = SimpleNamespace(gt_root=a.gt_root, pred_root=pred_root, metric_list=a.metrics,
                      data_lst=[a.splits], model_lst=[a.models], txt_name=tag, check_integrity=False)
vps_evaluator.eval_engine_vps(opt, out_dir)
print('Results written to', out_dir)
