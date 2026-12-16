#!/usr/bin/env python3
"""Convert the PICCOLO dataset (release 0.1) into a SUN-SEG-style layout for test-only inference.

Input  (--src, default data_ext/PICCOLO):
  <split>/polyps/LLL_VPn_frameNNNN.png
  <split>/masks/LLL_VPn_frameNNNN_Corrected.tif
  <split>/void/LLL_VPn_frameNNNN_Void.tif          (black border outside the endoscope image)
  with <split> in test, validation, train (any that are present).

Output (--out, default data_ext/PICCOLO_vps):
  <Split>/Frame/LLL_VPn/00000.png ...   frames, ordered by original frame number
  <Split>/GT/LLL_VPn/00000.png ...      binary masks (0/255)
  <Split>/Void/LLL_VPn/00000.png ...    void masks (0/255, 255 = void), for scoring with void excluded
  index.csv : split, seq, lesion, video, idx, orig_frame_no, src_image, h, w, gt_frac, void_frac

One sequence = one lesion seen in one video (LLL_VPn). Frames are copied, not linked.
Use --jpg to write frames as JPEG (quality 95) if the SALI dataloader only reads .jpg.
"""
import argparse, csv, re, shutil
from pathlib import Path
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--src', default='data_ext/PICCOLO')
ap.add_argument('--out', default='data_ext/PICCOLO_vps')
ap.add_argument('--jpg', action='store_true')
args = ap.parse_args()
src, out = Path(args.src), Path(args.out)

PAT = re.compile(r'^(\d+)_(VP\d+)_frame(\d+)$')


def binarise(path, problems):
    a = np.array(Image.open(path))
    if a.ndim == 3:
        a = a[..., 0]
    vals = np.unique(a)
    thr = 0 if a.max() <= 1 else 127
    return (a > thr).astype(np.uint8) * 255, tuple(vals[:4].tolist())


rows, problems, mask_vals, void_vals = [], [], {}, {}
for split in ['test', 'validation', 'train']:
    sd = src / split
    if not (sd / 'polyps').is_dir():
        continue
    Split = split.capitalize()
    frames = {}
    for p in sorted((sd / 'polyps').iterdir()):
        m = PAT.match(p.stem)
        if not m or p.suffix.lower() not in ('.png', '.jpg', '.tif'):
            problems.append(f'unexpected file {p}')
            continue
        lesion, video, fno = m.group(1), m.group(2), int(m.group(3))
        frames.setdefault(f'{lesion}_{video}', []).append((fno, p))
    for seq, lst in sorted(frames.items()):
        lst.sort()
        for sub in ('Frame', 'GT', 'Void'):
            (out / Split / sub / seq).mkdir(parents=True, exist_ok=True)
        for k, (fno, ip) in enumerate(lst):
            mp = sd / 'masks' / f'{ip.stem}_Corrected.tif'
            vp = sd / 'void' / f'{ip.stem}_Void.tif'
            if not mp.exists():
                problems.append(f'no mask for {ip.name}')
                continue
            im = Image.open(ip).convert('RGB')
            mb, mv = binarise(mp, problems)
            mask_vals[mv] = mask_vals.get(mv, 0) + 1
            if mb.shape != (im.height, im.width):
                problems.append(f'mask size {mb.shape} vs image {im.size} for {ip.name}')
                mb = np.array(Image.fromarray(mb).resize(im.size, Image.NEAREST))
            if vp.exists():
                vb, vv = binarise(vp, problems)
                void_vals[vv] = void_vals.get(vv, 0) + 1
                if vb.shape != mb.shape:
                    vb = np.array(Image.fromarray(vb).resize(im.size, Image.NEAREST))
            else:
                problems.append(f'no void mask for {ip.name}')
                vb = np.zeros_like(mb)
            name = f'{k:05d}'
            if args.jpg:
                im.save(out / Split / 'Frame' / seq / f'{name}.jpg', quality=95)
            else:
                im.save(out / Split / 'Frame' / seq / f'{name}.png')
            Image.fromarray(mb).save(out / Split / 'GT' / seq / f'{name}.png')
            Image.fromarray(vb).save(out / Split / 'Void' / seq / f'{name}.png')
            lesion, video = seq.split('_')
            rows.append([Split, seq, lesion, video, k, fno, str(ip), im.height, im.width,
                         round(float((mb > 0).mean()), 6), round(float((vb > 0).mean()), 6)])

out.mkdir(parents=True, exist_ok=True)
with open(out / 'index.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['split', 'seq', 'lesion', 'video', 'idx', 'orig_frame_no', 'src_image', 'h', 'w',
                'gt_frac', 'void_frac'])
    w.writerows(rows)

# ---- summary ----
for Split in sorted(set(r[0] for r in rows)):
    rs = [r for r in rows if r[0] == Split]
    print(f'{Split}: {len(set(r[1] for r in rs))} sequences, {len(set(r[2] for r in rs))} lesions, {len(rs)} frames')
print('mask value sets (first 4 values -> frames):', mask_vals)
print('void value sets (first 4 values -> frames):', void_vals)
gf = np.array([r[9] for r in rows]); vf = np.array([r[10] for r in rows])
if len(gf):
    print(f'frames with empty GT: {(gf == 0).sum()}')
    print('gt_frac bins (<1%, 1-5%, >5%):', int((gf < .01).sum()), int(((gf >= .01) & (gf <= .05)).sum()), int((gf > .05).sum()))
    print(f'void_frac: median {np.median(vf):.3f}, max {vf.max():.3f}  (if near 1, the void mask is inverted)')
print('image sizes (h,w):', sorted(set((r[7], r[8]) for r in rows)))
gaps = []
for s in sorted(set(r[1] for r in rows)):
    d = np.diff([r[5] for r in rows if r[1] == s])
    if len(d):
        gaps.append((s, int(np.median(d)), int(d.max())))
print('frame-number gaps per sequence (median, max):', gaps)
print(f'problems: {len(problems)}')
for p in problems[:20]:
    print('  ', p)
