"""Paper A: per-frame scoring of every PICCOLO prediction set (same rules as paperA_polypgen.py).

Sets: every folder preds_ext/PICCOLO/<set>/ holding Test/, Validation/ or Train/.
GT:   data_ext/PICCOLO_vps/<Split>/GT/<seq>/<idx>.png ; void: .../Void/<seq>/<idx>.png (255 = void).
Each frame is scored twice: on the whole image, and with void pixels (the black border outside
the endoscope image) removed from both prediction and GT, as in PICCOLO's own evaluation.
Threshold 0.5 (pixel >= 128). gt_px = polyp pixels in the mask (0 = empty mask; such frames
are left out of the printed Dice summary). Writes results/paperA/perframe_piccolo.csv.gz and prints a summary.
"""
import glob, gzip, os, collections
import numpy as np
from PIL import Image
from multiprocessing import Pool

ROOT = os.environ.get('REPO_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'data_ext', 'PICCOLO_vps')
OUT = os.path.join(ROOT, 'results', 'paperA')
os.makedirs(OUT, exist_ok=True)
SPLITS = ('Test', 'Validation', 'Train')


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
        for d in sorted(glob.glob(os.path.join(ROOT, 'preds_ext', 'PICCOLO', '*', '')))
        if any(os.path.isdir(os.path.join(d, s)) for s in SPLITS)}
KEYS = list(sets)
print('MODEL SETS', len(KEYS), KEYS)

items = []
for split in SPLITS:
    gdir = os.path.join(DATA, split, 'GT')
    if not os.path.isdir(gdir):
        continue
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


def metrics(g, q, npx):
    ga, pa, tp = int(g.sum()), int(q.sum()), int((g & q).sum())
    d = 1.0 if pa + ga == 0 else 2 * tp / (pa + ga)
    rec = tp / ga if ga else float(pa == 0)
    prec = tp / pa if pa else 0.0
    return d, rec, prec, tp > 0, ga / npx, pa / npx, (pa - tp) / npx


def score(it):
    split, seq, stem, pos, n = it
    g = load(os.path.join(DATA, split, 'GT', seq, stem + '.png'))
    vp = os.path.join(DATA, split, 'Void', seq, stem + '.png')
    v = load(vp) if os.path.exists(vp) else np.zeros_like(g)
    keep = ~v
    size = (g.shape[1], g.shape[0])
    out = []
    for k in KEYS:
        p = os.path.join(sets[k], split, seq, stem + '.png')
        if not os.path.exists(p):
            out.append((k, split, seq, stem, pos, n) + ('',) * 16 + ('missing',)); continue
        q = load(p, size)
        a = metrics(g, q, g.size)
        b = metrics(g[keep], q[keep], int(keep.sum()))
        out.append((k, split, seq, stem, pos, n, int(g.sum()),
                     f'{a[0]:.4f}', f'{a[1]:.4f}', f'{a[2]:.4f}', int(a[3]), f'{a[4]:.5f}', f'{a[5]:.5f}', f'{a[6]:.5f}',
                     f'{b[0]:.4f}', f'{b[1]:.4f}', f'{b[2]:.4f}', int(b[3]), f'{b[5]:.5f}', f'{b[6]:.5f}',
                     f'{float((q & v).sum()) / g.size:.5f}', err_type(a[0], a[3], a[1], a[2]),
                     err_type(b[0], b[3], b[1], b[2])))
    return out


if __name__ == '__main__':
    with Pool(int(os.environ.get('SLURM_CPUS_PER_TASK', 8))) as pool:
        res = pool.map(score, items, chunksize=16)
    outp = os.path.join(OUT, 'perframe_piccolo.csv.gz')
    hdr = ('set,split,seq,frame,pos,n,gt_px,dice,recall,precision,hit,gt_frac,pred_frac,fp_frac,'
           'dice_nv,recall_nv,precision_nv,hit_nv,pred_frac_nv,fp_frac_nv,pred_in_void,err,err_nv')
    miss = collections.Counter(); summ = collections.defaultdict(list)
    with gzip.open(outp, 'wt') as f:
        f.write(hdr + '\n')
        for rows in res:
            for r in rows:
                if r[-1] == 'missing':
                    miss[r[0]] += 1; continue
                f.write(','.join(str(x) for x in r) + '\n')
                summ[r[0]].append(r)
    for k in KEYS:
        rs = summ[k]
        if miss[k]:
            print('MISSING', k, miss[k], 'of', len(items))
        if not rs:
            continue
        rs = [r for r in rs if r[6] > 0]
        d = np.array([float(r[7]) for r in rs]); dn = np.array([float(r[14]) for r in rs])
        seqd = collections.defaultdict(list)
        for r in rs:
            seqd[(r[1], r[2])].append(float(r[14]))
        sm = np.mean([np.mean(x) for x in seqd.values()])
        print(f'{k:18s} frames {len(d):5d}  Dice {d.mean():.3f}  Dice(no void) {dn.mean():.3f}'
              f'  fail(no void) {np.mean(dn < .5):.3f}  per-seq Dice {sm:.3f}  seqs {len(seqd)}')
    print('saved', outp)
