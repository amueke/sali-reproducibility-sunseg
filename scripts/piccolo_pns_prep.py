"""Build data_ext/PICCOLO_vps_pns: symlinks to data_ext/PICCOLO_vps with the frame names PNS+'s
test code can sort (repos/VPS/scripts/my_test.py sorts by the numbers in
'<x>_<k>-1_a<k>_ayy_image<idx>.jpg'), as was done for PolypGen (data_ext/PolypGen_vps_pns).
Sequence k gets the number k (1, 2, ...) within its split; idx keeps the frame index.
"""
import os, csv
ROOT = os.environ.get('REPO_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, 'data_ext', 'PICCOLO_vps')
DST = os.path.join(ROOT, 'data_ext', 'PICCOLO_vps_pns')
rows = []
for split in ('Test', 'Validation', 'Train'):
    fdir = os.path.join(SRC, split, 'Frame')
    if not os.path.isdir(fdir):
        continue
    for k, seq in enumerate(sorted(os.listdir(fdir)), 1):
        for sub, ext in (('Frame', '.jpg'), ('GT', '.png')):
            os.makedirs(os.path.join(DST, split, sub, seq), exist_ok=True)
        for f in sorted(os.listdir(os.path.join(fdir, seq))):
            idx = os.path.splitext(f)[0]
            new = f'pc_{k}-1_a{k}_ayy_image{idx}'
            for sub, ext in (('Frame', '.jpg'), ('GT', '.png')):
                src = os.path.join(SRC, split, sub, seq, idx + ext)
                dst = os.path.join(DST, split, sub, seq, new + ext)
                if not os.path.exists(src):
                    raise SystemExit(f'missing {src}')
                if not os.path.lexists(dst):
                    os.symlink(src, dst)
            rows.append((split, seq, k, idx, new))
with open(os.path.join(DST, 'name_map.csv'), 'w', newline='') as f:
    csv.writer(f).writerows([('split', 'seq', 'k', 'idx', 'pns_name')] + rows)
for s in ('Test', 'Validation', 'Train'):
    print(s, sum(r[0] == s for r in rows), 'frames')
