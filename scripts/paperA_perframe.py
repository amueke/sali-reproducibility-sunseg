"""Paper A: per-frame analysis of every prediction set on SUN-SEG Hard-Unseen.

Writes results/paperA/perframe_hard.csv.gz (one row per model set x frame) and
results/paperA/case_meta.csv. Frames: all frames of each clip except the first and last
(as the official toolbox scores them). Binarisation threshold 0.5 (pixel >= 128).

Error types for failed frames (Dice < 0.5), rebuilt from the October analysis:
  miss_wrong : no overlap with the polyp (hit == False)
  over       : overlap, recall >= 0.5, precision < 0.5
  under      : overlap, recall < 0.5, precision >= 0.5
  partial    : overlap, recall < 0.5, precision < 0.5
Step 0 applies these rules to the October file (results/failure_analysis/frames_hard_SALI.csv)
and prints the shares, which should match 32 / 30 / 20 / 18 % (over / miss_wrong / under / partial).
"""
import csv, glob, gzip, os, sys, collections
import numpy as np
from PIL import Image
from multiprocessing import Pool

ROOT = os.environ.get('REPO_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPLIT = 'TestHardDataset/Unseen'
OUT = os.path.join(ROOT, 'results', 'paperA')
os.makedirs(OUT, exist_ok=True)


def err_type(dice, hit, recall, precision):
    if dice >= 0.5:
        return 'ok'
    if not hit:
        return 'miss_wrong'
    if recall >= 0.5 and precision < 0.5:
        return 'over'
    if recall < 0.5 and precision >= 0.5:
        return 'under'
    if recall < 0.5 and precision < 0.5:
        return 'partial'
    return 'other'          # recall and precision >= 0.5 but Dice < 0.5 cannot happen; kept as a check


# ---- Step 0: check the rules against the October analysis --------------------------------
old = os.path.join(ROOT, 'results/failure_analysis/frames_hard_SALI.csv')
meta = {}
if os.path.exists(old):
    rows = list(csv.DictReader(open(old)))
    c = collections.Counter()
    for r in rows:
        t = err_type(float(r['dice']), r['hit'] == 'True', float(r['recall']), float(r['precision']))
        c[t] += 1
        meta.setdefault(r['case'], (r['path'], r['morph'], r['size_mm'], r['loc']))
    bad = sum(v for k, v in c.items() if k != 'ok')
    print('STEP0 October file: frames', len(rows), 'failed', bad)
    for k in ('over', 'miss_wrong', 'under', 'partial', 'other'):
        print(f'STEP0 {k:10s} {c[k]:5d}  {100 * c[k] / max(bad, 1):5.1f}%')
    with open(os.path.join(OUT, 'case_meta.csv'), 'w') as f:
        f.write('case,path,morph,size_mm,loc,small_flat\n')
        for k, (p, m, s, l) in sorted(meta.items()):
            sf = int(m.startswith('IIa') and m == 'IIa' and int(s) <= 7)
            f.write(f'{k},{p},{m},{s},{l},{sf}\n')
    print('STEP0 small-flat cases:', sorted(k for k, v in meta.items() if v[1] == 'IIa' and int(v[2]) <= 7))
else:
    print('STEP0 October file not found; skipping the rule check')


# ---- Model sets -----------------------------------------------------------------------------
def find_split(base):
    hits = [p for p in glob.glob(os.path.join(base, '**', ''), recursive=True)
            if p.rstrip('/').endswith(SPLIT)]
    return sorted(hits, key=len)[0].rstrip('/') if hits else None


sets = {}
for d in sorted(glob.glob(os.path.join(ROOT, 'preds_seeded', '*'))):       # SALI seeds and changes
    p = find_split(os.path.join(d, 'SALI') + '/')
    if p:
        sets['SALI:' + os.path.basename(d)] = p
p = find_split(os.path.join(ROOT, 'preds/own/PNSPlus') + '/')
if p:
    sets['PNSPlus_own'] = p
for d in sorted(glob.glob(os.path.join(ROOT, 'preds/released/Benchmark', '*'))):
    p = find_split(d + '/')
    if p:
        sets['bench:' + os.path.basename(d)] = p
print('MODEL SETS', len(sets))
for k, v in sets.items():
    print('  ', k, '->', v)

data = find_split(os.path.join(ROOT, 'repos/SALI/datasets/SUN-SEG') + '/')
gt_dir = os.path.join(data, 'GT')
items = []
for case in sorted(os.listdir(gt_dir)):
    names = sorted(os.listdir(os.path.join(gt_dir, case)))
    for n in names[1:-1]:
        items.append((case, os.path.splitext(n)[0]))
print('FRAMES', len(items))
KEYS = list(sets)


def load(path, size=None):
    im = Image.open(path).convert('L')
    if size and im.size != size:
        im = im.resize(size, Image.BILINEAR)
    return np.asarray(im) >= 128


def score(it):
    case, stem = it
    g = load(os.path.join(gt_dir, case, stem + '.png'))
    size = (g.shape[1], g.shape[0]); npx = g.size; ga = int(g.sum())
    out = []
    for k in KEYS:
        p = os.path.join(sets[k], case, stem + '.png')
        if not os.path.exists(p):
            out.append((k, case, stem, '', '', '', '', ga / npx, '', '', 'missing')); continue
        q = load(p, size); pa = int(q.sum()); tp = int((g & q).sum())
        d = 1.0 if pa + ga == 0 else 2 * tp / (pa + ga)
        rec = tp / ga if ga else float(pa == 0)
        prec = tp / pa if pa else 0.0
        hit = tp > 0
        fp = (pa - tp) / npx
        out.append((k, case, stem, f'{d:.4f}', f'{rec:.4f}', f'{prec:.4f}', int(hit), f'{ga / npx:.5f}',
                    f'{pa / npx:.5f}', f'{fp:.5f}', err_type(d, hit, rec, prec)))
    return out


if __name__ == '__main__':
    with Pool(int(os.environ.get('SLURM_CPUS_PER_TASK', 8))) as pool:
        res = pool.map(score, items, chunksize=32)
    outp = os.path.join(OUT, 'perframe_hard.csv.gz')
    miss = collections.Counter()
    with gzip.open(outp, 'wt') as f:
        f.write('set,case,frame,dice,recall,precision,hit,gt_frac,pred_frac,fp_frac,err\n')
        for rows in res:
            for r in rows:
                if r[-1] == 'missing':
                    miss[r[0]] += 1
                f.write(','.join(str(x) for x in r) + '\n')
    for k in KEYS:
        if miss[k]:
            print('MISSING', k, miss[k], 'of', len(items))
    print('saved', outp)
