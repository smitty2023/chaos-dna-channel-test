"""Figure 2: per-channel distributions (native protocol); Figure 3: greyscale dilution curve."""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = (PKG + r'/results/')
F = (PKG + r'/figures/')
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 8})
d = pd.read_csv(R + 'exp1_channel_metrics.csv')
d = d[(d.protocol == 'native') | (d.dataset.isin(['Cataract', 'ChestXray']))]
order = ['MESSIDOR', 'Cataract', 'HAM10000', 'PlantVillage', 'COVID-CT', 'CBIS-DDSM', 'MIAS', 'ChestXray']
cols = {'R': '#c0392b', 'G': '#27ae60', 'B': '#2c5aa0'}
mets = [('entropy', 'Shannon entropy (bits)'), ('corr_mean', 'Adjacent-pixel correlation'), ('mean', 'Mean intensity')]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
for ax, (m, lab) in zip(axes, mets):
    for i, ds in enumerate(order):
        g = d[d.dataset == ds]
        for j, c in enumerate('RGB'):
            v = g[g.channel == c][m].dropna().to_numpy()
            bp = ax.boxplot(v, positions=[i + (j - 1) * 0.26], widths=0.22, patch_artist=True, showfliers=False,
                            medianprops=dict(color='black', lw=0.8), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
            bp['boxes'][0].set(facecolor=cols[c], alpha=0.75, lw=0.5)
    ax.axvline(3.5, color='grey', lw=0.6, ls='--')
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=45, ha='right', fontsize=7)
    ax.set_ylabel(lab); ax.tick_params(labelsize=7)
    if m == 'corr_mean':
        ax.set_ylim(0.8, 1.0)
axes[0].text(1.5, axes[0].get_ylim()[1], 'colour', ha='center', va='top', fontsize=7, style='italic')
axes[0].text(5.5, axes[0].get_ylim()[1], 'greyscale', ha='center', va='top', fontsize=7, style='italic')
h = [plt.Rectangle((0, 0), 1, 1, fc=cols[c], alpha=0.75) for c in 'RGB']
fig.legend(h, ['R', 'G', 'B'], loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout()
fig.savefig(F + 'fig2_channels.pdf', bbox_inches='tight'); fig.savefig(F + 'fig2_channels.png', dpi=300, bbox_inches='tight')

ex = json.load(open(R + 'exp1_extra_results.json'))
dl = pd.DataFrame(ex['dilution'])
fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.6), sharey=True)
for ax, (m, lab) in zip(axes, [('entropy', 'Entropy'), ('corr_mean', 'Adjacent-pixel correlation')]):
    g = dl[dl.metric == m]
    ax.plot(100 * g.grey_share, 100 * g.oneway_sig_rate, 'o--', color='black', ms=4, lw=1, label='pooled one-way ANOVA')
    ax.plot(100 * g.grey_share, 100 * g.rm_sig_rate, 's-', color='#2c5aa0', ms=4, lw=1, label='repeated-measures ANOVA (GG)')
    ax.axvline(65, color='grey', lw=0.6, ls=':')
    ax.text(66, 50, '65% greyscale\n(pooled set)', fontsize=8, color='grey')
    ax.set_xlabel('Greyscale images in a 100-image MESSIDOR sample (%)'); ax.set_title(lab, fontsize=9.5)
    ax.set_ylim(-3, 103)
axes[0].set_ylabel('Samples with p < 0.05 (%)'); axes[0].legend(fontsize=8, frameon=False, loc='lower left')
fig.tight_layout()
fig.savefig(F + 'fig3_dilution.pdf', bbox_inches='tight'); fig.savefig(F + 'fig3_dilution.png', dpi=300, bbox_inches='tight')
print('ok')
