#!/usr/bin/env python3
"""Convert PolypGen sequence data into a SUN-SEG-style layout for test-only inference.

Output (default data_ext/PolypGen_vps):
  Positive/Frame/seqN/00000.jpg ...   Positive/GT/seqN/00000.png ...
  Negative/Frame/seqN_neg/00000.jpg   Negative/GT/seqN_neg/00000.png (all-zero)
  index.csv  : split, seq, idx, orig_frame_no, src_image, src_mask, h, w, gt_frac
Frames are ordered by their original frame number. JPEG masks are binarised at >127.
Images are copied (not symlinked) so the folder is self-contained.
"""
import argparse, csv, re, shutil
from pathlib import Path
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--src', default='data_ext/PolypGen/PolypGen2021_MultiCenterData_v3/sequenceData')
ap.add_argument('--out', default='data_ext/PolypGen_vps')
args = ap.parse_args()
src, out = Path(args.src), Path(args.out)

def frame_no(p):
    nums = re.findall(r'(\d+)', p.stem)
    return int(nums[-1]) if nums else -1

def natkey(s):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]

rows, problems = [], []
mask_vals = {'pure_binary': 0, 'needed_threshold': 0}

# ---- positive sequences ----
for seqdir in sorted((src / 'positive').iterdir(), key=lambda p: natkey(p.name)):
    if not seqdir.is_dir():
        continue
    s = seqdir.name
    imgs = sorted([p for p in (seqdir / f'images_{s}').iterdir() if p.suffix.lower() in ('.jpg', '.png')],
                  key=frame_no)
    mdir = seqdir / f'masks_{s}'
    (out / 'Positive/Frame' / s).mkdir(parents=True, exist_ok=True)
    (out / 'Positive/GT' / s).mkdir(parents=True, exist_ok=True)
    for k, ip in enumerate(imgs):
        mp = mdir / f'{ip.stem}_mask.jpg'
        if not mp.exists():
            cands = list(mdir.glob(f'{ip.stem}*mask*.jpg')) + list(mdir.glob(f'{ip.stem}*.png'))
            if not cands:
                problems.append(f'no mask for {ip}')
                continue
            mp = cands[0]
        im = Image.open(ip).convert('RGB')
        m = np.array(Image.open(mp).convert('L'))
        u = np.unique(m)
        mask_vals['pure_binary' if set(u.tolist()) <= {0, 255} else 'needed_threshold'] += 1
        mb = (m > 127).astype(np.uint8) * 255
        if mb.shape[:2] != (im.height, im.width):
            problems.append(f'size mismatch {ip.name}: img {im.size} mask {mb.shape}')
            mb = np.array(Image.fromarray(mb).resize(im.size, Image.NEAREST))
        name = f'{k:05d}'
        shutil.copy2(ip, out / 'Positive/Frame' / s / f'{name}{ip.suffix.lower()}')
        Image.fromarray(mb).save(out / 'Positive/GT' / s / f'{name}.png')
        rows.append(['positive', s, k, frame_no(ip), str(ip), str(mp), im.height, im.width,
                     round(float((mb > 0).mean()), 6)])

# ---- negative-only sequences (empty GT) ----
for seqdir in sorted((src / 'negativeOnly').iterdir(), key=lambda p: natkey(p.name)):
    if not seqdir.is_dir():
        continue
    s = seqdir.name
    imgs = sorted([p for p in seqdir.rglob('*') if p.suffix.lower() in ('.jpg', '.png')
                   and 'mask' not in p.name.lower()], key=frame_no)
    (out / 'Negative/Frame' / s).mkdir(parents=True, exist_ok=True)
    (out / 'Negative/GT' / s).mkdir(parents=True, exist_ok=True)
    for k, ip in enumerate(imgs):
        im = Image.open(ip).convert('RGB')
        name = f'{k:05d}'
        shutil.copy2(ip, out / 'Negative/Frame' / s / f'{name}{ip.suffix.lower()}')
        Image.fromarray(np.zeros((im.height, im.width), np.uint8)).save(out / 'Negative/GT' / s / f'{name}.png')
        rows.append(['negative', s, k, frame_no(ip), str(ip), '', im.height, im.width, 0.0])

with open(out / 'index.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['split', 'seq', 'idx', 'orig_frame_no', 'src_image', 'src_mask', 'h', 'w', 'gt_frac'])
    w.writerows(rows)

# ---- summary ----
pos = [r for r in rows if r[0] == 'positive']
neg = [r for r in rows if r[0] == 'negative']
print(f'positive: {len(set(r[1] for r in pos))} seqs, {len(pos)} frames')
print(f'negative: {len(set(r[1] for r in neg))} seqs, {len(neg)} frames')
print('mask values:', mask_vals)
gf = np.array([r[8] for r in pos])
if len(gf):
    print(f'positive frames with empty GT after threshold: {(gf == 0).sum()}')
    print('gt_frac bins (<1%, 1-5%, >5%):', int((gf < .01).sum()), int(((gf >= .01) & (gf <= .05)).sum()), int((gf > .05).sum()))
sizes = sorted(set((r[6], r[7]) for r in rows))
print('image sizes (h,w):', sizes[:10], '...' if len(sizes) > 10 else '')
gaps = []
for s in sorted(set(r[1] for r in pos), key=natkey):
    fn = [r[3] for r in pos if r[1] == s]
    d = np.diff(fn)
    if len(d):
        gaps.append((s, int(np.median(d)), int(d.max())))
print('frame-number gaps per seq (median, max):', gaps)
print(f'problems: {len(problems)}')
for p in problems[:20]:
    print('  ', p)
