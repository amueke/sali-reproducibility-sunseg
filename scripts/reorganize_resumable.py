"""Resumable version of repos/VPS/utils/reorganize.py (same mapping logic).
Moves SUN-Positive/<case>/<img>.jpg -> SUN-SEG-Annotation/<split>/Frame/<seg_case>/<img>.jpg
for every GT mask. Skips frames already moved, so it can be re-run safely."""
import os, glob, shutil, sys
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SUN = 'data/SUN-Positive/'; SEG = 'data/SUN-SEG-Annotation/'
gts = glob.glob(SEG + 'Test*/*/GT/*/*.png') + glob.glob(SEG + 'TrainDataset/GT/*/*.png')
print('GT masks:', len(gts), flush=True)
moved = done = missing = 0
for i, g in enumerate(gts):
    parts = g.split('/')
    seg_case, img = parts[-2], parts[-1][:-4]
    sun_case = seg_case.split('_')[0]
    split = g.split(SEG)[1].split('/GT')[0]
    src = os.path.join(SUN, sun_case, img + '.jpg')
    dst_dir = os.path.join(SEG, split, 'Frame', seg_case); dst = os.path.join(dst_dir, img + '.jpg')
    if os.path.exists(dst): done += 1
    elif os.path.exists(src):
        os.makedirs(dst_dir, exist_ok=True); shutil.move(src, dst); moved += 1
    else: missing += 1; print('MISSING', src, flush=True)
    if i % 2000 == 0: print(i, 'moved', moved, 'already', done, 'missing', missing, flush=True)
print('FINISHED moved', moved, 'already', done, 'missing', missing, flush=True)
