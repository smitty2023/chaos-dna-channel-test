"""
exp7_diagnostics.py - revision: sphericity/normality diagnostics for H1 and multiplicity control for
H1 and H2 (reviewer R1-4, R2-10, R2-11).

Outputs (results/):
  exp7_anova_diagnostics.csv  Mauchly W/p, Greenhouse-Geisser and Huynh-Feldt epsilon, GG- and
                              HF-corrected rm-ANOVA p, sphericity-free Hotelling T^2 p, Shapiro min p,
                              per colour collection x metric x protocol.
  exp7_tost_corrected.csv     H2 TOST equivalence with Holm and Benjamini-Hochberg adjusted p.
  expS2_tost_margins.csv      H2 S3 equivalence decision at half, base and double the declared margins.
Reads the stored per-image metric files; computes nothing from images.
"""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
R = _os.path.join(PKG, 'results') + '/'


def mauchly(X):
    n, k = X.shape
    C = np.array([[1, -1, 0], [1, 1, -2]], float)
    C = (C.T / np.linalg.norm(C, axis=1)).T
    Y = X @ C.T; S = np.cov(Y, rowvar=False); p = k - 1
    W = np.linalg.det(S) / (np.trace(S) / p) ** p
    d = 1 - (2 * p * p + p + 2) / (6 * p * (n - 1)); chi = -(n - 1) * d * np.log(W); df = p * (p + 1) / 2 - 1
    eps_gg = np.trace(S) ** 2 / (p * np.trace(S @ S))
    eps_hf = min(1, (n * p * eps_gg - 2) / (p * (n - 1 - p * eps_gg)))
    return W, stats.chi2.sf(chi, df), eps_gg, eps_hf


def diagnostics():
    cm = pd.read_csv(R + 'exp1_channel_metrics.csv'); rows = []
    for (ds, prot), g in cm.groupby(['dataset', 'protocol']):
        if g['kind'].iloc[0] == 'greyscale':
            continue
        for m in ['entropy', 'corr_mean', 'mean', 'std']:
            X = g.pivot(index='img', columns='channel', values=m)[['R', 'G', 'B']].dropna().values
            W, pm, egg, ehf = mauchly(X); n = len(X); gm = X.mean()
            ss_c = n * ((X.mean(0) - gm) ** 2).sum(); ss_s = 3 * ((X.mean(1) - gm) ** 2).sum()
            ss_e = ((X - gm) ** 2).sum() - ss_c - ss_s; F = (ss_c / 2) / (ss_e / (2 * (n - 1)))
            p_gg = stats.f.sf(F, 2 * egg, 2 * (n - 1) * egg); p_hf = stats.f.sf(F, 2 * ehf, 2 * (n - 1) * ehf)
            Dd = np.c_[X[:, 0] - X[:, 1], X[:, 1] - X[:, 2]]; mu = Dd.mean(0); S = np.cov(Dd, rowvar=False)
            T2 = n * mu @ np.linalg.solve(S, mu); Fh = (n - 2) / (2 * (n - 1)) * T2; p_h = stats.f.sf(Fh, 2, n - 2)
            sw = min(stats.shapiro(X[:, a] - X[:, b]).pvalue for a, b in [(0, 1), (0, 2), (1, 2)])
            rows.append(dict(dataset=ds, protocol=prot, metric=m, n=n, mauchly_W=W, mauchly_p=pm,
                             eps_GG=egg, eps_HF=ehf, F=F, p_GG=p_gg, p_HF=p_hf, p_hotelling=p_h, shapiro_min_p=sw))
    pd.DataFrame(rows).to_csv(R + 'exp7_anova_diagnostics.csv', index=False)


def multiplicity():
    h = pd.read_csv(R + 'exp1_h1_tests.csv'); hc = h[h.kind != 'greyscale']
    fam = pd.concat([hc[['dataset', 'protocol', 'metric']].assign(test=t, p=hc[c].values)
                     for t, c in [('rmANOVA_GG', 'p_gg'), ('Friedman', 'friedman_p'), ('perm', 'perm_p')]])
    for t, g in fam.groupby('test'):
        print(t, 'Holm sig', multipletests(g.p, method='holm')[0].sum(), 'BH sig',
              multipletests(g.p, method='fdr_bh')[0].sum(), 'max p', g.p.max())
    eq = pd.read_csv(R + 'exp2_equivalence.csv')
    eq['holm_p'] = multipletests(eq.tost_p, method='holm')[1]; eq['bh_p'] = multipletests(eq.tost_p, method='fdr_bh')[1]
    eq['equiv_holm'] = eq.holm_p < 0.05
    eq.to_csv(R + 'exp7_tost_corrected.csv', index=False)
    s3 = eq[eq.structure == 'S3']; print('S3 all equivalent (Holm):', bool(s3.equiv_holm.all()), 'max holm p', s3.holm_p.max())


def tost_margin_sensitivity():
    sec = pd.read_csv(R + 'exp2_security.csv'); sec['npcr_min'] = sec[[f'npcr_b{b}' for b in range(8)]].min(axis=1)
    base = {'npcr_b0': 0.05, 'npcr_min': 0.05, 'uaci_b0': 0.10, 'entropy': 0.001, 'keysens_npcr_min': 0.05}

    def tost(x, margin):
        x = np.asarray(x, float); n = len(x); m = x.mean(); se = x.std(ddof=1) / np.sqrt(n)
        if se == 0:
            return 0.0 if abs(m) < margin else 1.0
        return max(stats.t.sf((m + margin) / se, n - 1), stats.t.cdf((m - margin) / se, n - 1))
    rows = []
    for A in ['A0H', 'A1', 'A2', 'A3']:
        for met, mg in base.items():
            a = sec[sec.cipher == f'{A}-S3'].sort_values(['dataset', 'img'])[met].values
            a0 = sec[sec.cipher == 'A0-S3'].sort_values(['dataset', 'img'])[met].values
            n = min(len(a), len(a0)); d = a[:n] - a0[:n]
            rows.append(dict(level=A, metric=met, half=tost(d, mg * 0.5) < 0.05,
                             base=tost(d, mg) < 0.05, double=tost(d, mg * 2) < 0.05))
    eq = pd.DataFrame(rows); eq.to_csv(R + 'expS2_tost_margins.csv', index=False)
    print('S3 equivalence pass counts (of 20):', eq[['half', 'base', 'double']].sum().to_dict())


if __name__ == '__main__':
    diagnostics(); multiplicity(); tost_margin_sensitivity()
