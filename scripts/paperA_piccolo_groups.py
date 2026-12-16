"""Paper A: PICCOLO results by lesion type, from results/paperA/perframe_piccolo.csv.gz and the
PICCOLO clinical metadata (converted to data_ext/PICCOLO/piccolo_metadata.csv).

Small, flat = Paris 0-IIa (incl. 0-IIa/c) and size <= 7 mm, as on SUN-SEG.
Sensitivity group adds 0-IIb <= 7 mm. Lesions without size or Paris class count as 'other'.
Frame-level Dice without the void border (dice_nv); failure = Dice < 0.5.
Frames with an empty mask are excluded from Dice and reported as false-positive checks.
Model families: ref = raw_s<seed>_<ckpt>, hn = raw_h3_s<seed>_<ckpt>; any other set (PNSPlus) is its own family.
Writes results/paperA/piccolo_by_lesion.csv and prints the summary.
"""
import os, re, gzip
import numpy as np, pandas as pd

ROOT = os.environ.get('REPO_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pf = pd.read_csv(os.path.join(ROOT, 'results', 'paperA', 'perframe_piccolo.csv.gz'))
md = pd.read_csv(os.path.join(ROOT, 'data_ext', 'PICCOLO', 'piccolo_metadata.csv'))
md['sf'] = md.paris_code.isin(['IIa', 'IIa/c']) & (md.size_mm <= 7)
md['sf_b'] = md.paris_code.isin(['IIa', 'IIa/c', 'IIb']) & (md.size_mm <= 7)
md['size_bin'] = np.select([md.size_mm <= 5, md.size_mm <= 10, md.size_mm > 10], ['<=5', '6-10', '>10'], 'unknown')
md['paris_grp'] = md.paris_code.replace({'IIa/c': 'IIa', 'Ips': 'Ip/Ips', 'Ip': 'Ip/Ips'}).fillna('unknown')

m = re.compile(r'raw_(h3_)?s(\d+)_(best|final)')
def fam(s):
    x = m.match(s)
    return (('hn' if x.group(1) else 'ref') + '_' + x.group(3)) if x else s   # e.g. PNSPlus (one released model)
pf['family'] = pf.set.map(fam)
pf['seed'] = pf.set.map(lambda s: int(m.match(s).group(2)) if m.match(s) else 0)
pf = pf.merge(md[['seq', 'sf', 'sf_b', 'size_bin', 'paris_grp', 'size_mm', 'paris_code', 'histology']], on='seq', how='left')
assert pf.sf.notna().all(), 'sequence missing from metadata'
# frames whose mask is empty (polyp out of view): kept out of Dice and failure rates,
# reported separately as false-positive checks, as for PolypGen's polyp-free frames
emp = pf[pf.gt_px == 0]
pf = pf[pf.gt_px > 0].copy()
pf['fail'] = pf.dice_nv < 0.5
if len(emp):
    print('empty-mask frames per set:', len(emp) // emp.set.nunique(), ' any-FP rate (pred outside void):')
    e = emp.assign(fp=emp.pred_frac_nv > 0).groupby('family').fp.mean()
    print((100 * e).round(1).to_string())

rng = np.random.default_rng(0)


def perm_p(a, b, n=20000):
    """two-sided permutation test on the difference of lesion means"""
    obs = np.mean(a) - np.mean(b); x = np.r_[a, b]; k = len(a); c = 0
    for _ in range(n):
        rng.shuffle(x); c += abs(x[:k].mean() - x[k:].mean()) >= abs(obs) - 1e-12
    return (c + 1) / (n + 1)


print('splits:', sorted(pf.split.unique()), ' lesions:', pf.seq.nunique(),
      ' small-flat lesions:', pf[pf.sf].seq.nunique(), ' frames per set:', len(pf) // pf.set.nunique())
for grp in ['sf', 'sf_b']:
    print(f'\n=== group: {"0-IIa <= 7 mm" if grp == "sf" else "0-IIa or 0-IIb <= 7 mm"} ===')
    print(f'{"model":10s} {"fail_sf":>8s} {"fail_oth":>8s} {"ratio":>6s} {"%frames_sf":>10s} {"%fails_sf":>9s} '
          f'{"Dice_sf":>8s} {"Dice_oth":>8s}  per-seed %fails_sf')
    for fam, g in pf.groupby('family'):
        per = []
        for sd, h in g.groupby('seed'):
            fs, fo = h[h[grp]].fail.mean(), h[~h[grp]].fail.mean()
            per.append((fs, fo, h[grp].mean(), h[h.fail][grp].mean(), h[h[grp]].dice_nv.mean(), h[~h[grp]].dice_nv.mean()))
        a = np.array(per)
        mu = a.mean(0)
        print(f'{fam:10s} {100*mu[0]:8.1f} {100*mu[1]:8.1f} {mu[0]/max(mu[1],1e-9):6.2f} {100*mu[2]:10.1f} '
              f'{100*mu[3]:9.1f} {100*mu[4]:8.1f} {100*mu[5]:8.1f}  {np.round(100*a[:,3],1).tolist()}')

# per lesion (mean over frames, then over seeds), and lesion-level test
les = (pf.groupby(['family', 'seq', 'seed']).agg(dice=('dice_nv', 'mean'), fail=('fail', 'mean'))
         .groupby(['family', 'seq']).mean().reset_index()
         .merge(md[['seq', 'set', 'sf', 'sf_b', 'size_mm', 'paris_code', 'size_bin', 'paris_grp', 'histology']], on='seq'))
les['frames'] = les.seq.map(pf[pf.set == pf.set.iloc[0]].groupby('seq').size())
out = os.path.join(ROOT, 'results', 'paperA', 'piccolo_by_lesion.csv')
les.to_csv(out, index=False, float_format='%.4f')
print('\n=== lesion level (mean over seeds): Dice, small-flat vs other ===')
for fam, g in les.groupby('family'):
    a, b = g[g.sf].dice.values, g[~g.sf].dice.values
    print(f'{fam:10s} small-flat {100*a.mean():5.1f} (n={len(a)})  other {100*b.mean():5.1f} (n={len(b)})  '
          f'diff {100*(a.mean()-b.mean()):+5.1f}  permutation p={perm_p(a, b):.3f}')
print('\n=== lesion-level Dice by size and Paris class (ref_best) ===')
g = les[les.family == 'ref_best']
print(g.groupby('size_bin').dice.agg(['count', 'mean']).round(3).to_string())
print(g.groupby('paris_grp').dice.agg(['count', 'mean']).round(3).to_string())
print('\n=== per lesion, ref_best ===')
print(g.sort_values('dice')[['seq', 'set', 'frames', 'size_mm', 'paris_code', 'histology', 'dice', 'fail']].round(3).to_string(index=False))
print('saved', out)
