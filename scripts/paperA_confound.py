"""Paper A: lesion type vs failure, adjusted for apparent polyp size (Section 4.8, odds-ratio table).

Failure = frame Dice < 0.5 (PICCOLO: Dice outside the void border, dice_nv); frames with an empty mask
are excluded. Logistic GEE clustered by lesion (PICCOLO: sequence; SUN-SEG: case), independence working
correlation as primary, exchangeable as a check. Reference group: protruded lesions (Paris Is, Ip, Isp/Ips).

Covariates
  both datasets : apparent size = log(mask area / image area) and its square
  PICCOLO only  : frame gap to the nearest annotated neighbour (min of previous/next, in source frames),
                  binned <=30 / 31-100 / >100; high resolution (1920x1080 vs 854x480)
Groups
  small flat : Paris 0-IIa, 0-IIa/c or 0-IIb (SUN-SEG: IIa incl. LST-NG), size <= 7 mm
  large flat : same classes, size > 7 mm
  protruded  : Is, Ip, Isp/Ips
  cancer     : PICCOLO lesions without Paris class (all invasive adenocarcinomas)
Models: SALI best checkpoints (frame failure averaged over the three seeds) and PNS+ (released weights).
Also prints raw failure rates by group with 95% bootstrap CIs over lesions.

Inputs (not distributed; see README):
  results/paperA/perframe_piccolo.csv.gz, results/paperA/piccolo_frame_info.csv,
  data_ext/PICCOLO/piccolo_metadata.csv, results/paperA/perframe_hard.csv.gz, results/paperA/case_meta.csv
Requires pandas, numpy, statsmodels.
"""
import os, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf

ROOT = os.environ.get('REPO_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = lambda *p: os.path.join(ROOT, *p)
REF = "C(grp, Treatment('protruded'))"
rng = np.random.default_rng(0)


def gee(d, form, cov):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = smf.gee(form, 'les', d, family=sm.families.Binomial(), cov_struct=cov).fit(maxiter=500)
    return r


def report(name, d, form, keys):
    # frame failure averaged over seeds (a share in [0, 1]); raw rates and bootstrap use the same averages
    d = d.groupby(keys, as_index=False, observed=True).agg(
        fail=('fail', 'mean'), **{c: (c, 'first') for c in d.columns if c not in keys + ['fail', 'set']})
    print(f'\n--- {name}: {d.les.nunique()} lesions, {len(d)} frames')
    raw = d.groupby('grp').fail.mean()
    for gname in ['small_flat', 'large_flat', 'protruded', 'cancer']:
        if gname not in raw:
            continue
        les = d[d.grp == gname].les.unique()
        by = {l: x.fail.values for l, x in d[d.grp == gname].groupby('les')}
        bs = [np.concatenate([by[l] for l in rng.choice(les, len(les))]).mean() for _ in range(2000)]
        print(f'  raw failure {gname:11s} {100*raw[gname]:5.1f}%  (95% CI {100*np.percentile(bs,2.5):.1f}-'
              f'{100*np.percentile(bs,97.5):.1f}, {len(les)} lesions)')
    for cname, cov in [('independence', sm.cov_struct.Independence()), ('exchangeable', sm.cov_struct.Exchangeable())]:
        r = gee(d, form, cov)
        ci, p = np.exp(r.conf_int()), np.exp(r.params)
        for k in p.index:
            if k.startswith(REF) or k.startswith('C(gap'):
                lab = k.split('[T.')[1].rstrip(']')
                print(f'  OR ({cname:12s}) {lab:14s} {p[k]:5.2f} [{ci.loc[k,0]:.2f}, {ci.loc[k,1]:.2f}]')


# ---------------- PICCOLO
md = pd.read_csv(R('data_ext', 'PICCOLO', 'piccolo_metadata.csv'))
flat = md.paris_code.isin(['IIa', 'IIa/c', 'IIb'])
prot = md.paris_code.isin(['Is', 'Ip', 'Ips'])
md['grp'] = np.select([flat & (md.size_mm <= 7), flat & (md.size_mm > 7), prot],
                      ['small_flat', 'large_flat', 'protruded'], 'cancer')
assert (md[md.grp == 'cancer'].histology == 'Invasive adenocarcinoma').all()

pf = pd.read_csv(R('results', 'paperA', 'perframe_piccolo.csv.gz'))
fi = pd.read_csv(R('results', 'paperA', 'piccolo_frame_info.csv'), dtype={'frame': str})
pf['frame'] = pf.frame.astype(str).str.zfill(5)
pf = pf.merge(fi, on=['split', 'seq', 'frame'], how='left').merge(md[['seq', 'grp']], on='seq')
assert pf.w.notna().all(), 'frame info missing'
pf = pf[pf.gt_px > 0].copy()                      # gt_px, not the rounded gt_frac
pf['fail'] = (pf.dice_nv < 0.5).astype(int)
pf['la'] = np.log(pf.gt_px / (pf.w * pf.h)); pf['la2'] = pf.la ** 2
pf['gap'] = pd.cut(pf[['gap_prev', 'gap_next']].min(axis=1), [-1, 30, 100, 1e9],
                   labels=['a<=30', 'b31-100', 'c>100'])
pf['hires'] = (pf.w > 1000).astype(int)
pf['les'] = pf.seq
FORM_P = f"fail ~ {REF} + la + la2 + C(gap) + hires"
print('=== PICCOLO (reference: protruded) ===')
KP = ['split', 'seq', 'frame']
report('SALI best, 3 seeds', pf[pf.set.str.match(r'raw_s\d+_best$')], FORM_P, KP)
report('PNS+', pf[pf.set == 'PNSPlus'], FORM_P, KP)

# ---------------- SUN-SEG Hard-Unseen
cm = pd.read_csv(R('results', 'paperA', 'case_meta.csv'))
fl = cm.morph.str.startswith('II')
cm['grp'] = np.select([fl & (cm.size_mm <= 7), fl & (cm.size_mm > 7)], ['small_flat', 'large_flat'], 'protruded')
sf = pd.read_csv(R('results', 'paperA', 'perframe_hard.csv.gz')).merge(cm[['case', 'grp']], on='case')
sf = sf[sf.gt_frac > 0].copy()
sf['fail'] = (sf.dice < 0.5).astype(int)
sf['la'] = np.log(sf.gt_frac); sf['la2'] = sf.la ** 2
sf['les'] = sf.case
FORM_S = f"fail ~ {REF} + la + la2"
print('\n=== SUN-SEG Hard-Unseen (reference: protruded) ===')
KS = ['case', 'frame']
report('SALI best, 3 seeds', sf[sf.set.str.match(r'SALI:s\d+_best$')], FORM_S, KS)
report('PNS+', sf[sf.set == 'PNSPlus_own'], FORM_S, KS)
