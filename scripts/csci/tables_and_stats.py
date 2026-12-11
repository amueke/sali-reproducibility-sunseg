"""Reproduce Tables 2-6 of the CSCI 2026 paper from results/per_seed_scores.csv.

Usage:  python scripts/csci/tables_and_stats.py
Prints each table; values are percentages, mean +/- sample SD over seeds 2021-2023.
Paired effects: two-sided paired t-test, 2 df, 95% CI from the t distribution.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.environ.get('REPO_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
d = pd.read_csv(os.path.join(ROOT, 'results', 'per_seed_scores.csv'))
pub = pd.read_csv(os.path.join(ROOT, 'results', 'published.csv'))

METRICS = [('Smeasure', 'S_alpha'), ('meanEm', 'E_phi (mean)'), ('wFmeasure', 'F_beta^w'),
           ('meanFm', 'F_beta (mean)'), ('meanSen', 'Sen (mean)'), ('maxDice', 'Dice (max)')]
SPLITS = ['Easy-Unseen', 'Hard-Unseen']


def sel(config, ckpt, split):
    return d[(d.config == config) & (d.checkpoint == ckpt) & (d.Split == split)].sort_values('seed')


def msd(x):
    x = 100 * np.asarray(x, float)
    return f'{x.mean():.1f} ± {x.std(ddof=1):.1f}'


def paired(a, b):
    diff = 100 * (np.asarray(a, float) - np.asarray(b, float))
    m, se = diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff))
    h = stats.t.ppf(0.975, len(diff) - 1) * se
    p = stats.ttest_rel(a, b).pvalue
    return m, m - h, m + h, p, int((diff > 0).sum())


def table(rows, title):
    print(f'\n{title}')
    print(pd.DataFrame(rows).to_string(index=False))


# Table 2: published vs three-seed reproduction (best-on-validation)
rows = []
for sp in SPLITS:
    r = {'Split': sp, 'Model': 'Ours, 3 seeds'}
    for c, n in METRICS:
        r[n] = msd(sel('published_recipe', 'best', sp)[c])
    rows.append(r)
table(rows, 'Table 2 (reproduction rows; published values in results/published.csv)')

# Table 3: with vs without weight decay (best-on-validation)
rows = []
for sp in SPLITS:
    for cfg, lab in [('published_recipe', '1e-4'), ('no_weight_decay', '0 (as in code)')]:
        r = {'Split': sp, 'Weight decay': lab}
        for c, n in METRICS:
            r[n] = msd(sel(cfg, 'best', sp)[c])
        rows.append(r)
table(rows, 'Table 3')


def effect_rows(cfg_a, ck_a, cfg_b, ck_b):
    rows = []
    for sp in SPLITS:
        a, b = sel(cfg_a, ck_a, sp), sel(cfg_b, ck_b, sp)
        assert list(a.seed) == list(b.seed)
        for c, n in METRICS:
            m, lo, hi, p, k = paired(a[c], b[c])
            rows.append({'Split': sp, 'Metric': n, 'Mean diff.': f'{m:+.1f}',
                         '95% CI': f'{lo:.1f} to {hi:.1f}', 'p': f'{p:.3f}', 'Seeds > 0': f'{k} of 3'})
    return rows


table(effect_rows('published_recipe', 'best', 'no_weight_decay', 'best'),
      'Weight-decay effect (with minus without), best-on-validation (Section 4.2)')

# Table 4: best vs final checkpoint
rows = []
for sp in SPLITS:
    for ck in ['best', 'final']:
        r = {'Split': sp, 'Checkpoint': ck}
        for c, n in METRICS:
            r[n] = msd(sel('published_recipe', ck, sp)[c])
        rows.append(r)
table(rows, 'Table 4')

table(effect_rows('published_recipe', 'best', 'published_recipe', 'final'),
      'Table 5 (best minus final)')

# Table 6: metric variants
rows = []
for sp in SPLITS:
    x = sel('published_recipe', 'best', sp)
    rows.append({'Split': sp, 'Frames scored': int(x.frames_scored.iloc[0]),
                 'E_phi mean vs max': f'{100*x.meanEm.mean():.1f} vs {100*x.maxEm.mean():.1f}',
                 'Dice mean vs max': f'{100*x.meanDice.mean():.1f} vs {100*x.maxDice.mean():.1f}',
                 'Sen max': f'{100*x.maxSen.mean():.1f}'})
table(rows, 'Table 6')

# Final-epoch Hard-Unseen Dice with and without weight decay (Section 4.2 text)
for cfg in ['published_recipe', 'no_weight_decay']:
    x = sel(cfg, 'final', 'Hard-Unseen')
    print(f'\nFinal-epoch Hard-Unseen Dice, {cfg}: {msd(x.maxDice)}  per seed {list((100*x.maxDice).round(1))}')
