"""
exp2_analysis.py - summaries and inference for the factorial security experiment.

* per-cipher summary of conventional criteria and structural measures
* two-way repeated-measures ANOVA (adaptation x structure, image as subject) on the 15 family ciphers
* paired TOST equivalence of each adaptive level against uniform A0 within each structure,
  with margins declared in Section 3.4 before the analysis:
      NPCR +-0.05 pp, UACI +-0.10 pp, entropy +-0.001 bit, key-sensitivity NPCR +-0.05 pp,
      minimum-over-bit-planes NPCR +-0.05 pp
"""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import json
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.anova import AnovaRM

R = (PKG + r'/results/')
LE = json.load(open(R + 'local_entropy_calibration.json'))
MARG = {'npcr_b0': 0.05, 'uaci_b0': 0.10, 'entropy': 0.001, 'keysens_npcr_min': 0.05, 'npcr_min': 0.05}


def tindex(g):
    return float(np.mean([g[f'dep_{b}_{ob}'].mean() for b in range(8) for ob in range(b)]))


def tost(d, m):
    n = len(d); mu = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return float(abs(mu) < m), mu
    return float(max(stats.t.sf((mu + m) / se, n - 1), stats.t.cdf((mu - m) / se, n - 1))), mu


if __name__ == '__main__':
    df = pd.read_csv(R + 'exp2_security.csv')
    df['npcr_min'] = df[[f'npcr_b{b}' for b in range(8)]].min(axis=1)
    df['corr_max'] = df[['corr_h', 'corr_v', 'corr_d']].abs().max(axis=1)
    rows = []
    for c, g in df.groupby('cipher', sort=False):
        rows.append(dict(cipher=c, n=len(g), lossless=g.lossless.mean(),
                         entropy=g.entropy.mean(),
                         local_entropy_pass=g.local_entropy.dropna().between(LE['lo_2_5'], LE['hi_97_5']).mean(),
                         chi2_pass=(g.chi2_p > 0.05).mean(), corr_max=g.corr_max.mean(),
                         npcr_b0=g.npcr_b0.mean(), npcr_b0_pass=(g.npcr_b0 >= g.npcr_crit).mean(),
                         uaci_b0=g.uaci_b0.mean(), uaci_b0_pass=((g.uaci_b0 >= g.uaci_lo) & (g.uaci_b0 <= g.uaci_hi)).mean(),
                         npcr_b7=g.npcr_b7.mean(), npcr_min=g.npcr_min.mean(),
                         allplane_pass=(g[[f'npcr_b{b}' for b in range(8)]].min(axis=1) >= g.npcr_crit).mean(),
                         keysens=g.keysens_npcr_mean.mean(), keysens_pass=(g.keysens_npcr_min >= 99.0).mean(),
                         diff_key_identical=g.diff_key_identical.mean(), tindex=tindex(g),
                         enc_ms=g.enc_ms.median(), dec_ms=g.dec_ms.median()))
    S = pd.DataFrame(rows); S.to_csv(R + 'exp2_summary.csv', index=False)
    print(S.round(4).to_string())

    fam = df[df.cipher.str.match(r'^A[0-9]')].copy()
    fam['A'] = fam.cipher.str.split('-').str[0]; fam['S'] = fam.cipher.str.split('-').str[1]
    fam['subject'] = fam.dataset + '_' + fam.img.astype(str)
    anova = {}
    for m in ['npcr_b0', 'npcr_min', 'uaci_b0', 'entropy', 'keysens_npcr_min', 'diff_key_identical']:
        a = AnovaRM(fam, m, 'subject', within=['A', 'S']).fit().anova_table
        out = {}
        for eff, r in a.iterrows():
            F, d1, d2 = r['F Value'], r['Num DF'], r['Den DF']
            out[eff] = dict(F=float(F), df1=float(d1), df2=float(d2), p=float(r['Pr > F']), eta_p=float(F * d1 / (F * d1 + d2)))
        anova[m] = out
        print(m, {k: (round(v['F'], 2), f"{v['p']:.2e}", round(v['eta_p'], 3)) for k, v in out.items()})
    eq = []
    for s in ('S1', 'S2', 'S3'):
        base = fam[(fam.A == 'A0') & (fam.S == s)].set_index('subject')
        for a in ('A0H', 'A1', 'A2', 'A3'):
            other = fam[(fam.A == a) & (fam.S == s)].set_index('subject')
            for m, mg in MARG.items():
                d = (other[m] - base.loc[other.index, m]).to_numpy()
                p, mu = tost(d, mg)
                eq.append(dict(structure=s, adaptation=a, metric=m, mean_diff=float(mu), margin=mg, tost_p=p, equivalent=bool(p < 0.05)))
    E = pd.DataFrame(eq); E.to_csv(R + 'exp2_equivalence.csv', index=False)
    print(E.pivot_table(index=['structure', 'adaptation'], columns='metric', values='equivalent').to_string())
    # modality-wise (A3 vs A0 per modality, S3) for the modality question
    mod = []
    for ds, g in fam[fam.S == 'S3'].groupby('dataset'):
        b = g[g.A == 'A0'].set_index('subject'); o = g[g.A == 'A3'].set_index('subject')
        for m in ('npcr_b0', 'uaci_b0', 'npcr_min'):
            p, mu = tost((o[m] - b.loc[o.index, m]).to_numpy(), MARG[m])
            mod.append(dict(dataset=ds, metric=m, mean_diff=float(mu), tost_p=p))
    json.dump({'anova': anova, 'modality_tost_S3': mod}, open(R + 'exp2_inference.json', 'w'), indent=1)
    print(pd.DataFrame(mod).round(4).to_string())
