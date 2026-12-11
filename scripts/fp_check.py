import os, glob, sys, csv, numpy as np, cv2
from multiprocessing import Pool
R = os.environ.get('REPO_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GT = f'{R}/data/SUN-SEG/TestHardDataset/Unseen/GT'
SUB = {'case10_1','case10_2','case14_3','case14_6','case30','case36_1','case36_3','case52','case100'}
MODELS = {f'ref_{s}': f'{R}/repos/SALI/res/s{s}_best/SUN-SEG/TestHardDataset/Unseen' for s in (2021, 2022, 2023)}
MODELS.update({f'hn_{s}': f'{R}/repos/SALI_hn/res/h3_s{s}_best/SUN-SEG/TestHardDataset/Unseen' for s in (2021, 2022, 2023)})
def case_stats(args):
    name, pdir, case = args
    g = sorted(glob.glob(f'{GT}/{case}/*.png'), key=lambda x: int(x.split('_image')[-1].split('.png')[0]))[1:-1]
    rows = []
    for gp in g:
        gt = cv2.imread(gp, 0) > 127
        pr = cv2.imread(gp.replace(GT, pdir), 0)
        if pr is None: continue
        if pr.shape != gt.shape: pr = cv2.resize(pr, gt.shape[::-1])
        pr = pr > 127
        tp = (pr & gt).sum(); fp = (pr & ~gt).sum(); fn = (~pr & gt).sum()
        rows.append((fp / gt.size, tp / max(tp + fp, 1), tp / max(tp + fn, 1), int(pr.any() and tp == 0)))
    return name, case, rows
if __name__ == '__main__':
    cases = sorted(os.listdir(GT))
    jobs = [(n, p, c) for n, p in MODELS.items() for c in cases]
    acc = {}
    with Pool(30) as pool:
        for name, case, rows in pool.imap_unordered(case_stats, jobs):
            for grp in ['all'] + (['subset'] if case in SUB else []):
                acc.setdefault((name, grp), []).extend(rows)
    out = open(f'{R}/results/fp_check.csv', 'w')
    out.write('model,group,frames,fp_area_pct,precision,recall,wrong_object_pct\n')
    for (name, grp), rows in sorted(acc.items()):
        a = np.array(rows)
        line = f'{name},{grp},{len(a)},{100*a[:,0].mean():.3f},{100*a[:,1].mean():.1f},{100*a[:,2].mean():.1f},{100*a[:,3].mean():.1f}'
        out.write(line + '\n'); print(line)
