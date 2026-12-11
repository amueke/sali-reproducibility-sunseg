"""Figures 2, 3, 5, 6 and 7 of the CSCI 2026 paper, from the files in results/.

Usage:  python scripts/csci/make_figs.py [out_dir]     (default: figures/)
Fig. 1 is a TikZ diagram (fig1_overview.tex, compile with pdflatex).
Fig. 4 shows SUN frames and is made on the cluster by scripts/qual_figure.py;
its images are not distributed here.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.environ.get('REPO_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'figures')
os.makedirs(OUT, exist_ok=True)
R = lambda f: os.path.join(ROOT, 'results', f)

d = pd.read_csv(R('per_seed_scores.csv'))
pub = pd.read_csv(R('published.csv'))
val = pd.read_csv(R('validation_curves_hard_seen.csv'))

plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'axes.grid': True, 'axes.grid.axis': 'y',
                     'grid.color': '#e5e5e5', 'axes.axisbelow': True})
BLUE, GREY, SEEDC, RED = '#2f6db5', '#9ea7b3', '#7aa6cf', '#d1495b'
SEEDS, MARK = [2021, 2022, 2023], ['o', 's', '^']
SPLITS = ['Easy-Unseen', 'Hard-Unseen']


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def sel(cfg, ck, sp):
    return d[(d.config == cfg) & (d.checkpoint == ck) & (d.Split == sp)].set_index('seed').loc[SEEDS]


def pubv(sp, metric):
    r = pub[(pub.Method == 'SALI') & (pub.Split == sp) & (pub.Metric == metric)]
    return 100 * float(r.Published.iloc[0])


# Fig. 2: published vs three-seed reproduction
MET = [('Smeasure', 'S_alpha', r'S$_\alpha$'), ('meanEm', 'E_phi_mean', r'E$_\phi^{mn}$'),
       ('wFmeasure', 'F_beta_w', r'F$_\beta^w$'), ('meanFm', 'F_beta_mean', r'F$_\beta^{mn}$'),
       ('meanSen', 'Sen_mean', 'Sen'), ('maxDice', 'Dice_max', 'Dice')]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
x, w = np.arange(len(MET)), 0.36
for ax, sp in zip(axs, SPLITS):
    s = sel('published_recipe', 'best', sp)
    ax.bar(x - w / 2, [pubv(sp, m[1]) for m in MET], w, color=GREY, label='Published')
    ax.bar(x + w / 2, [100 * s[m[0]].mean() for m in MET], w, color=BLUE, label='Ours (3 seeds)',
           yerr=[100 * s[m[0]].std(ddof=1) for m in MET], capsize=3)
    ax.set_xticks(x, [m[2] for m in MET]); ax.set_title(sp); ax.set_ylim(70, 95)
axs[0].set_ylabel('Score (%)')
axs[0].legend(loc='upper center', bbox_to_anchor=(1.05, 1.28), ncol=2, frameon=False)
save(fig, 'fig2_published_vs_reproduced')


def slope(ax, a, b, labels, title, pub_line=None):
    for sd, mk in zip(SEEDS, MARK):
        ax.plot([0, 1], [a[sd], b[sd]], color=SEEDC, marker=mk, ms=7, lw=1.6, label=f'seed {sd}')
    ax.plot([0, 1], [np.mean(list(a.values)), np.mean(list(b.values))], color='k', lw=3, label='mean')
    if pub_line is not None:
        ax.axhline(pub_line, color=RED, ls='--', lw=1.3, label=f'published ({pub_line:.1f})')
    ax.set_xticks([0, 1], labels); ax.set_xlim(-0.3, 1.3); ax.set_title(title)


# Fig. 3: with vs without weight decay, Hard-Unseen Dice
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
lab = ['Without WD\n(as in released code)', 'With WD\n(as in paper)']
for ax, ck, t in zip(axs, ['best', 'final'], ['Best-on-validation checkpoint', 'Final epoch (30)']):
    slope(ax, 100 * sel('no_weight_decay', ck, 'Hard-Unseen').maxDice,
          100 * sel('published_recipe', ck, 'Hard-Unseen').maxDice, lab, t, pubv('Hard-Unseen', 'Dice_max'))
axs[0].set_ylabel('Hard-Unseen Dice, max (%)')
axs[0].legend(loc='upper center', bbox_to_anchor=(1.1, 1.3), ncol=5, frameon=False)
save(fig, 'fig3_weight_decay')

# Fig. 5: Hard-Seen validation Dice per epoch
fig, ax = plt.subplots(figsize=(7, 3.6))
for sd, mk, c in zip(SEEDS, MARK, ['#1f4e8c', '#4f8fd6', '#9dc3ea']):
    v = val[val.seed == sd].sort_values('epoch')
    ax.plot(v.epoch, 100 * v.val_dice, color=c, lw=1.6, label=f'seed {sd}')
    b = v.loc[v.val_dice.idxmax()]            # first maximum is kept
    f = v.iloc[-1]
    ax.plot(b.epoch, 100 * b.val_dice, marker=mk, color=c, ms=8)
    ax.plot(f.epoch, 100 * f.val_dice, marker=mk, color=c, ms=8, mfc='white')
ax.set_xlabel('Epoch'); ax.set_ylabel('Hard-Seen validation Dice (%)'); ax.legend(frameon=False)
save(fig, 'fig5_val_curves')

# Fig. 6: final epoch vs best-on-validation, Dice
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
for ax, sp in zip(axs, SPLITS):
    slope(ax, 100 * sel('published_recipe', 'final', sp).maxDice,
          100 * sel('published_recipe', 'best', sp).maxDice, ['Final epoch', 'Best on validation'], sp)
axs[0].set_ylabel('Dice, max (%)')
axs[0].legend(loc='upper center', bbox_to_anchor=(1.1, 1.3), ncol=4, frameon=False)
save(fig, 'fig6_checkpoint_effect')

# Fig. 7: mean vs max variants of E_phi and Dice
fig, ax = plt.subplots(figsize=(7, 3.4))
groups = [(sp, m) for sp in SPLITS for m in ['Em', 'Dice']]
x = np.arange(len(groups))
for off, var, c in [(-0.18, 'mean', GREY), (0.18, 'max', BLUE)]:
    vals = [100 * sel('published_recipe', 'best', sp)[f'{var}{m}'].mean() for sp, m in groups]
    ax.bar(x + off, vals, 0.36, color=c, label=f'{var} variant')
    for xi, v in zip(x + off, vals):
        ax.text(xi, v + 0.15, f'{v:.1f}', ha='center', fontsize=9)
ax.set_xticks(x, [f'{sp}\n' + (r'E$_\phi$' if m == 'Em' else 'Dice') for sp, m in groups])
ax.set_ylim(78, 94); ax.set_ylabel('Score (%)')
ax.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, 1.15))
save(fig, 'fig7_metric_variants')
print('figures written to', OUT)
