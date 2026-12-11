"""Parallel, resumable frame move (same mapping as repos/VPS/utils/reorganize.py).
Usage: python scripts/reorganize_fast.py [time_limit_seconds]"""
import os, glob, shutil, sys, time, json
from concurrent.futures import ThreadPoolExecutor
t0 = time.time(); LIMIT = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SUN = 'data/SUN-Positive/'; SEG = 'data/SUN-SEG-Annotation/'
cache = os.path.expanduser('~/gt_map.json')
if os.path.exists(cache):
    m = json.load(open(cache))
else:
    m = {}
    for g in glob.glob(SEG + 'Test*/*/GT/*/*.png') + glob.glob(SEG + 'TrainDataset/GT/*/*.png'):
        p = g.split('/'); seg_case, img = p[-2], p[-1][:-4]
        m[img] = [seg_case.split('_')[0], g.split(SEG)[1].split('/GT')[0], seg_case]
    json.dump(m, open(cache, 'w'))
print('map', len(m), 'built in', round(time.time() - t0), 's', flush=True)
todo = []
for case in os.listdir(SUN):
    for f in os.listdir(os.path.join(SUN, case)):
        img = f[:-4]
        if img in m: todo.append((os.path.join(SUN, case, f), os.path.join(SEG, m[img][1], 'Frame', m[img][2])))
print('remaining to move', len(todo), flush=True)
for d in {d for _, d in todo}: os.makedirs(d, exist_ok=True)
def mv(t):
    if time.time() - t0 > LIMIT: return 0
    shutil.move(t[0], t[1]); return 1
with ThreadPoolExecutor(32) as ex: n = sum(ex.map(mv, todo))
print('moved this run', n, 'left', len(todo) - n, flush=True)
