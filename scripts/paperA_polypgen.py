"""Paper A: per-frame scoring of every PolypGen prediction set (same rules as paperA_perframe.py).

Sets: every folder preds_ext/PolypGen/<set>/ holding Positive/ and/or Negative/.
GT:   data_ext/PolypGen_vps/{Positive,Negative}/GT/<seq>/<idx>.png
All frames are scored (pos column = index in sequence, n = sequence length, so first/last can be
dropped later). Threshold 0.5 (pixel >= 128). Writes results/paperA/perframe_polypgen.csv.gz.
"""
import csv, glob, gzip, os, collections
import numpy as np
from PIL import Image
from multiprocessing import Pool

ROOT = os.environ.get('REPO_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data_ext', 'PolypGen_vps')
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
    return 'other'


sets = {os.path.basename(d.rstrip('/')): d.rstrip('/')
        for d in sorted(glob.glob(os.path.join(ROOT, 'preds_ext', 'PolypGen', '*', '')))
        if os.path.isdir(os.path.join(d, 'Positive')) or os.path.isdir(os.path.join(d, 'Negative'))}
KEYS = list(sets)
print('MODEL SETS', len(KEYS), KEYS)

items = []
for split in ('Positive', 'Negative'):
    gdir = os.path.join(DATA, split, 'GT')
    for seq in sorted(os.listdir(gdir)):
        names = sorted(os.listdir(os.path.join(gdir, seq)))
        for i, n in enumerate(names):
            items.append((split, seq, os.path.splitext(n)[0], i, len(names)))
print('FRAMES', len(items))


def load(path, size=None):
    im = Image.open(path).convert('L')
    if size and im.size != size:
        im = im.resize(size, Image.BILINEAR)
    return np.asarray(im) >= 128


def score(it):
    split, seq, stem, pos, n = it
    g = load(os.path.join(DATA, split, 'GT', seq, stem + '.png'))
    size = (g.shape[1], g.shape[0]); npx = g.size; ga = int(g.sum())
    out = []
    for k in KEYS:
        p = os.path.join(sets[k], split, seq, stem + '.png')
        base = (k, split, seq, stem, pos, n)
        if not os.path.exists(p):
            out.append(base + ('', '', '', '', f'{ga / npx:.5f}', '', '', 'missing')); continue
        q = load(p, size); pa = int(q.sum()); tp = int((g & q).sum())
        d = 1.0 if pa + ga == 0 else 2 * tp / (pa + ga)
        rec = tp / ga if ga else float(pa == 0)
        prec = tp / pa if pa else 0.0
        hit = tp > 0
        fp = (pa - tp) / npx
        e = err_type(d, hit, rec, prec) if ga else ('tn' if pa == 0 else 'fp')
        out.append(base + (f'{d:.4f}', f'{rec:.4f}', f'{prec:.4f}', int(hit), f'{ga / npx:.5f}',
                           f'{pa / npx:.5f}', f'{fp:.5f}', e))
    return out


if __name__ == '__main__':
    with Pool(int(os.environ.get('SLURM_CPUS_PER_TASK', 8))) as pool:
        res = pool.map(score, items, chunksize=16)
    outp = os.path.join(OUT, 'perframe_polypgen.csv.gz')
    miss = collections.Counter()
    summ = collections.defaultdict(list)
    with gzip.open(outp, 'wt') as f:
        f.write('set,split,seq,frame,pos,n,dice,recall,precision,hit,gt_frac,pred_frac,fp_frac,err\n')
        for rows in res:
            for r in rows:
                if r[-1] == 'missing':
                    miss[r[0]] += 1; continue
                f.write(','.join(str(x) for x in r) + '\n')
                summ[(r[0], r[1], float(r[10]) > 0)].append(r)
    for k in KEYS:
        if miss[k]:
            print('MISSING', k, miss[k], 'of', len(items))
        pos = summ[(k, 'Positive', True)]
        d = np.array([float(r[6]) for r in pos])
        empt = summ[(k, 'Positive', False)] + summ[(k, 'Negative', False)]
        fpr = np.mean([r[-1] == 'fp' for r in empt]) if empt else float('nan')
        print(f'{k:14s} pos-frames {len(d):5d}  meanDice@0.5 {d.mean():.3f}  fail {np.mean(d < .5):.3f}'
              f'  | empty-GT frames {len(empt):5d}  any-FP rate {fpr:.3f}')
    print('saved', outp)
