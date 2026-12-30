"""
exp2_robust.py - robustness checks for H2 on the stored security results (no new encryption).

1. Within each structure, a linear mixed model  metric ~ C(adaptation) + C(key) + (1 | image), fitted by ML;
   the adaptation effect is tested by a likelihood-ratio test against the model without it. Run on all five
   adaptation levels and on the pure policies A0, A1, A3.
2. A rank-based check: Friedman test across the adaptation levels within each structure (image as block).
3. Margin sensitivity: the paired TOST of each adaptive level against A0 repeated at 0.5x and 2x the
   declared margins.
Output: results/exp2_robust.json
"""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

R = (PKG + r'/results/')
MARG = {'npcr_b0': 0.05, 'npcr_min': 0.05, 'uaci_b0': 0.10}
LEVELS = ['A0', 'A0H', 'A1', 'A2', 'A3']
PURE = ['A0', 'A1', 'A3']


def tost(d, m):
    n = len(d); mu = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return float(abs(mu) >= m)
    return float(max(stats.t.sf((mu + m) / se, n - 1), stats.t.cdf((mu - m) / se, n - 1)))


def lrt(g, metric):
    g = g.rename(columns={metric: 'y'})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        full = smf.mixedlm('y ~ C(A) + C(key)', g, groups=g['unit']).fit(reml=False)
        red = smf.mixedlm('y ~ C(key)', g, groups=g['unit']).fit(reml=False)
    stat = 2 * (full.llf - red.llf); dof = g['A'].nunique() - 1
    return dict(lr=float(stat), df=int(dof), p=float(stats.chi2.sf(max(stat, 0.0), dof)))


if __name__ == '__main__':
    df = pd.read_csv(R + 'exp2_security.csv')
    df = df[df.cipher.str.match(r'^A[0-3]H?-S[123]$')].copy()
    df['npcr_min'] = df[[f'npcr_b{b}' for b in range(8)]].min(axis=1)
    df['A'] = df.cipher.str.split('-').str[0]; df['S'] = df.cipher.str.split('-').str[1]
    df['unit'] = df.dataset + '_' + df.img.astype(str)
    out = {'mixed': [], 'friedman': [], 'tost_sensitivity': []}
    for s in ('S1', 'S2', 'S3'):
        gs = df[df.S == s]
        for metric in ('npcr_b0', 'npcr_min', 'uaci_b0'):
            for name, lv in (('all', LEVELS), ('pure', PURE)):
                g = gs[gs.A.isin(lv)]
                out['mixed'].append(dict(structure=s, metric=metric, levels=name, **lrt(g, metric)))
                w = g.pivot_table(index='unit', columns='A', values=metric)[lv].dropna()
                fr = stats.friedmanchisquare(*[w[c].to_numpy() for c in lv])
                out['friedman'].append(dict(structure=s, metric=metric, levels=name, n=len(w),
                                            chi2=float(fr.statistic), p=float(fr.pvalue)))
            base = gs[gs.A == 'A0'].set_index('unit')[metric]
            for a in LEVELS[1:]:
                d = (gs[gs.A == a].set_index('unit')[metric] - base).dropna().to_numpy()
                for k in (0.5, 1.0, 2.0):
                    p = tost(d, MARG[metric] * k)
                    out['tost_sensitivity'].append(dict(structure=s, metric=metric, adaptation=a, margin_factor=k,
                                                        margin=MARG[metric] * k, p=p, equivalent=p < 0.05))
    json.dump(out, open(R + 'exp2_robust.json', 'w'), indent=1)
    m = pd.DataFrame(out['mixed']); f = pd.DataFrame(out['friedman']); t = pd.DataFrame(out['tost_sensitivity'])
    print(m.round(4).to_string()); print(f.round(4).to_string())
    print(t.pivot_table(index=['structure', 'metric', 'adaptation'], columns='margin_factor', values='equivalent').to_string())
