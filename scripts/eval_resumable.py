"""
Score prediction maps with the OFFICIAL VPS toolbox (repos/VPS/eval @4b2d87e, includes the
July-2024 frame-sorting fix). Runs natively on Windows, Linux or WSL, uses many CPU cores, and
can be stopped and restarted (per-case results are cached in results/eval_cache/).

What is official and unchanged: evaluator() and metrics.py (S-measure, E-measure, weighted F,
Dice). What this script replicates line-for-line from eval_engine_vps(): frame sorting, dropping
the first and last frame of every case, and averaging per case then over cases.
What it changes: paths are normalised to '/' (the original crashes on Windows), any model folder
name is allowed, and several cases are scored in parallel.

Usage (from the project folder):
  python scripts/eval_resumable.py --pred_set released --models PNSPlus SALI
  python scripts/eval_resumable.py --pred_set own --models PNSPlus SALI --workers 16
"""
import os
# one math thread per worker process: avoids 16 processes x 32 threads fighting over the CPU
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, glob, json, time, argparse
import numpy as np
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace('\\', '/')
sys.path.insert(0, ROOT + '/repos/VPS/eval')
METRICS = ['Smeasure', 'meanEm', 'maxEm', 'wFmeasure', 'meanFm', 'meanSen', 'maxSen', 'meanDice', 'maxDice']

def sort_official(lst):  # copied from eval_engine_vps()
    try:
        lst.sort(key=lambda name: (int(name.split('/')[-2]), int(name.split('/')[-1].rstrip('.png'))))
    except:
        lst.sort(key=lambda name: (int(name.split("/")[-2].split('case')[1].split('_')[0]),
                                   0 if not len(name.split('/')[-2].split('_')) > 1 else int(name.split('/')[-2].split('_')[1]),
                                   int(name.split('/')[-1].split('-')[0].split('_')[-1]),
                                   int(name.split('/')[-1].split('_a')[1].split('_')[0]),
                                   int(name.split('/')[-1].split('_image')[1].split('.png')[0])))
    return lst

def run_case(job):
    gt_src, pred_src, case, out, skip_missing = job
    f = f'{out}/{case}.json'
    if os.path.exists(f): return case
    import io, contextlib
    import cv2; cv2.setNumThreads(1)
    from vps_evaluator import evaluator
    g = [x.replace('\\', '/') for x in glob.glob(f'{gt_src}/{case}/*.png')]
    g = sort_official(g)[1:-1]
    p = [x.replace(gt_src, pred_src) for x in g]
    n_missing = 0
    if skip_missing:
        keep = [i for i, x in enumerate(p) if os.path.isfile(x)]
        n_missing = len(p) - len(keep)
        g = [g[i] for i in keep]; p = [p[i] for i in keep]
    with contextlib.redirect_stderr(io.StringIO()):          # silence per-frame progress bars
        r = evaluator(gt_pth_lst=g, pred_pth_lst=p, metrics=METRICS)
    d = {k: np.asarray(v).tolist() for k, v in r.items()}
    d['_n_frames'] = len(g); d['_n_missing_skipped'] = n_missing
    json.dump(d, open(f + '.tmp', 'w'))
    os.replace(f + '.tmp', f)
    return case

def aggregate(out, cases):  # same as eval_engine_vps(): mean over cases, then max/mean over thresholds
    rs = [json.load(open(f'{out}/{c}.json')) for c in cases]
    res = {}
    for m in METRICS:
        if m.startswith('max'):    res[m] = float(np.mean([r[m] for r in rs], axis=0).max())
        elif m.startswith('mean'): res[m] = float(np.mean([r[m] for r in rs], axis=0).mean())
        else:                      res[m] = float(np.mean([r[m] for r in rs]))
    return res

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred_set', choices=['own', 'released'], default='released')
    ap.add_argument('--models', nargs='+', default=['PNSPlus', 'SALI'])
    ap.add_argument('--splits', nargs='+', default=['TestEasyDataset/Unseen', 'TestHardDataset/Unseen'])
    ap.add_argument('--pred_root', default=None, help='override prediction root (default: preds/<pred_set>)')
    ap.add_argument('--tag', default=None, help='name used for cache/result files (default: pred_set)')
    ap.add_argument('--skip_missing', action='store_true',
                    help='score only frames that have a prediction map (default: stop on a missing map)')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 4))
    a = ap.parse_args()
    gt_root = f'{ROOT}/data/SUN-SEG'
    pred_root = os.path.expanduser(a.pred_root).replace('\\', '/') if a.pred_root else f'{ROOT}/preds/{a.pred_set}'
    tagname = a.tag or a.pred_set
    jobs, plan = [], []
    for m in a.models:
        for s in a.splits:
            gt_src, pred_src = f'{gt_root}/{s}/GT', f'{pred_root}/{m}/{s}'
            if not os.path.isdir(pred_src): sys.exit(f'Missing predictions: {pred_src}')
            cases = sorted(os.listdir(gt_src))
            miss = [c for c in cases if not os.path.isdir(f'{pred_src}/{c}')]
            if miss: sys.exit(f'{m} {s}: {len(miss)} case folders missing, e.g. {miss[:3]}')
            out = f'{ROOT}/results/eval_cache/{tagname}/{m}/{s.replace("/", "-")}'
            os.makedirs(out, exist_ok=True)
            plan.append((m, s, out, cases))
            jobs += [(gt_src, pred_src, c, out, a.skip_missing) for c in cases if not os.path.exists(f'{out}/{c}.json')]
    total = sum(len(p[3]) for p in plan)
    print(f'{len(jobs)} of {total} cases left to score, using {a.workers} worker processes', flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, c in enumerate(pool.imap_unordered(run_case, jobs), 1):
            print(f'  [{i}/{len(jobs)}] {c}  ({(time.time() - t0) / 60:.1f} min)', flush=True)
    rows = []
    for m, s, out, cases in plan:
        r = aggregate(out, cases)
        cj = [json.load(open(f'{out}/{c}.json')) for c in cases]
        r['frames_scored'] = sum(x.get('_n_frames', 0) for x in cj)
        r['missing_skipped'] = sum(x.get('_n_missing_skipped', 0) for x in cj)
        rows.append({'Method': m, 'Split': s, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}})
    tag = f'{tagname}_{"-".join(a.models)}' if len(a.models) <= 3 else f'{tagname}_{len(a.models)}models'
    os.makedirs(f'{ROOT}/results/eval_raw', exist_ok=True)
    with open(f'{ROOT}/results/eval_raw/{tag}.csv', 'w') as f:
        f.write(','.join(rows[0].keys()) + '\n')
        for r in rows: f.write(','.join(str(v) for v in r.values()) + '\n')
    print('\n' + open(f'{ROOT}/results/eval_raw/{tag}.csv').read())
    print(f'Saved to results/eval_raw/{tag}.csv  (toolbox commit 4b2d87e, post-fix)')
