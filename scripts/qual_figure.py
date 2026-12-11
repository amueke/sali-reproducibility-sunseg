"""Qualitative figure for the CSCI paper.

Selection rule (fixed before looking): seed 2022 (median seed), all scored Hard-Unseen frames
(first and last frame of each clip dropped, as in the toolbox), ranked by per-frame Dice difference
paper recipe (with weight decay, best checkpoint) minus released code (no weight decay, best checkpoint);
frames at the 10th, 50th and 90th percentiles are shown. Dice at threshold 0.5.
"""
import glob, os, sys
import numpy as np
from PIL import Image, ImageFilter
from multiprocessing import Pool

ROOT = os.environ.get('REPO_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPLIT = 'TestHardDataset/Unseen'
SEED = '2022'
TAGS = {'wd_best': f's{SEED}_best', 'wd_final': f's{SEED}_final', 'nowd_best': f'nw_s{SEED}_best'}


def find_dir(base, must):
    hits = [p for p in glob.glob(os.path.join(base, '**', ''), recursive=True)
            if p.rstrip('/').endswith(must)]
    if not hits:
        sys.exit(f'not found: {must} under {base}')
    return sorted(hits, key=len)[0].rstrip('/')


data = find_dir(os.path.join(ROOT, 'repos/SALI/datasets/SUN-SEG/'), SPLIT)
gt_dir, fr_dir = os.path.join(data, 'GT'), os.path.join(data, 'Frame')
pred_dirs = {k: find_dir(os.path.join(ROOT, 'preds_seeded', t, 'SALI/'), SPLIT) for k, t in TAGS.items()}
print('GT:', gt_dir)
for k, v in pred_dirs.items():
    print(k, ':', v)

items = []
for case in sorted(os.listdir(gt_dir)):
    names = sorted(os.listdir(os.path.join(gt_dir, case)))
    for n in names[1:-1]:
        items.append((case, os.path.splitext(n)[0]))
print('frames:', len(items))


def load_mask(path, size=None):
    im = Image.open(path).convert('L')
    if size and im.size != size:
        im = im.resize(size, Image.BILINEAR)
    return np.asarray(im) >= 128


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


def score(it):
    case, stem = it
    g = load_mask(os.path.join(gt_dir, case, stem + '.png'))
    size = (g.shape[1], g.shape[0])
    out = {}
    for k, d in pred_dirs.items():
        p = os.path.join(d, case, stem + '.png')
        out[k] = dice(g, load_mask(p, size)) if os.path.exists(p) else np.nan
    return case, stem, out


if __name__ == '__main__':
    with Pool(int(os.environ.get('SLURM_CPUS_PER_TASK', 8))) as pool:
        rows = pool.map(score, items, chunksize=64)

    ok = [r for r in rows if not any(np.isnan(v) for v in r[2].values())]
    print('frames with all predictions:', len(ok))
    diff = np.array([r[2]['wd_best'] - r[2]['nowd_best'] for r in ok])
    order = np.argsort(diff, kind='stable')
    picks = {q: ok[order[int(round(q / 100 * (len(ok) - 1)))]] for q in (10, 50, 90)}

    with open(os.path.join(ROOT, 'results', f'qual_perframe_s{SEED}.csv'), 'w') as f:
        f.write('case,frame,' + ','.join(TAGS) + '\n')
        for c, s, o in ok:
            f.write(f'{c},{s},' + ','.join(f'{o[k]:.4f}' for k in TAGS) + '\n')

    T = 288

    def tile(case, stem, pred_key=None, show_gt=False):
        fr = glob.glob(os.path.join(fr_dir, case, stem + '.*'))[0]
        img = Image.open(fr).convert('RGB')
        g = load_mask(os.path.join(gt_dir, case, stem + '.png'), img.size)
        base = np.asarray(img).astype(float)
        if pred_key:
            p = load_mask(os.path.join(pred_dirs[pred_key], case, stem + '.png'), img.size)
            base[p] = 0.55 * base[p] + 0.45 * np.array([30, 110, 255])
        if show_gt or pred_key:
            gi = Image.fromarray((g * 255).astype(np.uint8))
            dil = np.asarray(gi.filter(ImageFilter.MaxFilter(7))) > 0
            ero = np.asarray(gi.filter(ImageFilter.MinFilter(7))) > 0
            base[dil & ~ero] = [40, 220, 60]
        out = Image.fromarray(base.clip(0, 255).astype(np.uint8))
        w, h = out.size
        return out.resize((T, int(T * h / w)))

    cols = [dict(), dict(show_gt=True), dict(pred_key='wd_best'),
            dict(pred_key='wd_final'), dict(pred_key='nowd_best')]
    tiles = [[tile(c, s, **kw) for kw in cols] for (c, s, o) in picks.values()]
    th = tiles[0][0].size[1]
    gap = 6
    canvas = Image.new('RGB', (5 * T + 4 * gap, 3 * th + 2 * gap), 'white')
    for i, row in enumerate(tiles):
        for j, t in enumerate(row):
            canvas.paste(t.resize((T, th)), (j * (T + gap), i * (th + gap)))
    outp = os.path.join(ROOT, 'results', f'qual_panel_s{SEED}.png')
    canvas.save(outp)
    print('saved', outp)
    print('SELECTED percentile,case,frame,' + ','.join(TAGS))
    for q, (c, s, o) in picks.items():
        print(f'SELECTED {q},{c},{s},' + ','.join(f'{o[k]:.4f}' for k in TAGS))
