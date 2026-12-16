"""Paper A: per-frame timing and resolution for PICCOLO, used by paperA_confound.py.

Reads data_ext/PICCOLO_vps/index.csv (written by piccolo_to_vps.py) and writes
results/paperA/piccolo_frame_info.csv with one row per annotated frame:
  split, seq, frame (5-digit index), orig_no (source video frame number),
  gap_prev / gap_next (source frames to the previous / next annotated frame in the same sequence; empty at the ends),
  w, h (image size).
"""
import os
import pandas as pd

ROOT = os.environ.get('REPO_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ix = pd.read_csv(os.path.join(ROOT, 'data_ext', 'PICCOLO_vps', 'index.csv'))
ix = ix.sort_values(['split', 'seq', 'idx'])
out = pd.DataFrame({'split': ix.split, 'seq': ix.seq, 'frame': ix.idx.map('{:05d}'.format),
                    'orig_no': ix.orig_frame_no})
grp = out.groupby(['split', 'seq']).orig_no
out['gap_prev'] = grp.diff().astype('Int64')
out['gap_next'] = (-grp.diff(-1)).astype('Int64')
out['w'], out['h'] = ix.w.values, ix.h.values
p = os.path.join(ROOT, 'results', 'paperA', 'piccolo_frame_info.csv')
out.to_csv(p, index=False)
print('wrote', p, len(out), 'frames;', out.groupby(['w', 'h']).size().to_dict())
