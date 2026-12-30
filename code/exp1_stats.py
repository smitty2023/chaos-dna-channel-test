"""
exp1_stats.py - tests of H1 (channel heterogeneity) with designs that respect the
within-image dependence of R, G and B.

Per dataset x protocol x metric:
  * repeated-measures ANOVA (image as subject) with Greenhouse-Geisser epsilon
  * Friedman test and Kendall's W
  * partial eta^2 (channel effect, subject variance removed)
  * within-image permutation test: channel labels shuffled INSIDE each image (10,000 draws)
  * pairwise Wilcoxon signed-rank tests, Holm-corrected, with median differences
  * TOST equivalence of each channel pair against a pre-declared margin (Section 3.3)
Plus two artefact demonstrations:
  * the pooled one-way ANOVA on the 35 Cataract + 35 CT + 30 X-ray set
  * dilution curve: one-way vs repeated-measures p as greyscale images are mixed into MESSIDOR
"""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import json, sys
import numpy as np
import pandas as pd
from scipy import stats
sys.path.insert(0, (PKG + r'/code'))
OUT = (PKG + r'/results/')
METRICS = ['entropy', 'corr_mean', 'mean', 'std']
# equivalence margins declared before analysis: the smallest channel difference that would
# justify a different cipher parameter set (Section 3.3)
MARGIN = {'entropy': 0.10, 'corr_mean': 0.01, 'mean': 5.0, 'std': 5.0}
rng = np.random.default_rng(42)


def wide(df, metric):
    w = df.pivot_table(index='img', columns='channel', values=metric)
    return w[['R', 'G', 'B']].dropna().to_numpy()


def rm_anova(M):
    n, k = M.shape
    gm = M.mean()
    ss_c = n * ((M.mean(0) - gm) ** 2).sum()
    ss_s = k * ((M.mean(1) - gm) ** 2).sum()
    ss_e = ((M - gm) ** 2).sum() - ss_c - ss_s
    df_c, df_e = k - 1, (k - 1) * (n - 1)
    if ss_e <= 1e-12:
        return dict(F=np.inf if ss_c > 1e-12 else np.nan, p=0.0 if ss_c > 1e-12 else 1.0, eta_p=np.nan, gg=np.nan, p_gg=np.nan)
    F = (ss_c / df_c) / (ss_e / df_e)
    # Greenhouse-Geisser epsilon from the double-centred covariance matrix
    S = np.cov(M, rowvar=False)
    C = np.eye(k) - 1.0 / k
    Sc = C @ S @ C
    eps = np.trace(Sc) ** 2 / ((k - 1) * (Sc ** 2).sum())
    eps = float(min(1.0, max(1.0 / (k - 1), eps)))
    return dict(F=float(F), p=float(stats.f.sf(F, df_c, df_e)), eta_p=float(ss_c / (ss_c + ss_e)),
                gg=eps, p_gg=float(stats.f.sf(F, df_c * eps, df_e * eps)))


def rm_F(M):
    n, k = M.shape; gm = M.mean()
    ss_c = n * ((M.mean(0) - gm) ** 2).sum(); ss_s = k * ((M.mean(1) - gm) ** 2).sum()
    ss_e = ((M - gm) ** 2).sum() - ss_c - ss_s
    return ss_c / max(ss_e, 1e-300)


def within_perm(M, B=10000):
    obs = rm_F(M)
    if not np.isfinite(obs) or obs == 0:
        return 1.0
    cnt = 0
    for _ in range(B):
        P = np.take_along_axis(M, rng.permuted(np.tile(np.arange(3), (len(M), 1)), axis=1), axis=1)
        cnt += rm_F(P) >= obs * (1 - 1e-9)   # tolerance: permutation-invariant F must count as a tie
    return (cnt + 1) / (B + 1)


def tost_paired(d, margin):
    """Two one-sided t-tests on paired differences; returns the larger one-sided p."""
    n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0 if abs(m) < margin else 1.0
    p_low = stats.t.sf((m + margin) / se, n - 1)
    p_up = stats.t.cdf((m - margin) / se, n - 1)
    return float(max(p_low, p_up))


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); adj = np.empty_like(ps); run = 0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def analyse(df):
    rows = []
    for (ds, prot), g in df.groupby(['dataset', 'protocol']):
        for met in METRICS:
            M = wide(g, met)
            r = dict(dataset=ds, protocol=prot, metric=met, n=len(M), kind=g['kind'].iloc[0],
                     rgb_identical_share=float(g.groupby('img')['rgb_identical'].first().mean()),
                     mean_R=M[:, 0].mean(), mean_G=M[:, 1].mean(), mean_B=M[:, 2].mean())
            r.update(rm_anova(M))
            if np.ptp(M, axis=1).max() == 0:
                r.update(friedman_p=1.0, kendall_W=0.0, perm_p=1.0)
            else:
                fr = stats.friedmanchisquare(*M.T)
                r.update(friedman_p=float(fr.pvalue), kendall_W=float(fr.statistic / (len(M) * 2)),
                         perm_p=within_perm(M, 2000 if len(M) > 200 else 10000))
            pw, eq = [], []
            for a, b in ((0, 1), (0, 2), (1, 2)):
                d = M[:, a] - M[:, b]
                pw.append(1.0 if np.all(d == 0) else float(stats.wilcoxon(d).pvalue))
                r[f'med_{"RGB"[a]}{"RGB"[b]}'] = float(np.median(d))
                eq.append(tost_paired(d, MARGIN[met]))
            for lab, p in zip(('RG', 'RB', 'GB'), holm(pw)):
                r[f'wilcoxon_holm_{lab}'] = float(p)
            for lab, p in zip(('RG', 'RB', 'GB'), eq):
                r[f'tost_{lab}'] = p
            r['equivalent_all_pairs'] = bool(max(eq) < 0.05)
            rows.append(r)
            print(f'{ds:12s} {prot:6s} {met:9s} n={len(M):3d} F={r["F"]:.3g} p_gg={r.get("p_gg", np.nan):.2e} '
                  f'W={r["kendall_W"]:.3f} perm={r["perm_p"]:.4f} equiv={r["equivalent_all_pairs"]}', flush=True)
    return pd.DataFrame(rows)


def oneway(df, met):
    return stats.f_oneway(*[df[df.channel == c][met].to_numpy() for c in 'RGB'])


def reproduce_old(df):
    """Pooled design: 35 Cataract + 35 CT + 30 X-ray, all stored-preprocessed in the pkl;
    the 35 CT in that pkl are the pooled-set ones, so the CT rows here come from pkl via ChestXray/Cataract
    plus the matching COVID-CT pkl indices recomputed below."""
    import data
    from exp1_channels import chan_metrics
    d = data._pkl(); rows = []
    for i, (a, s) in enumerate(zip(d['images'], d['sources'])):
        a = np.asarray(a).astype(np.uint8)
        for c, cn in enumerate('RGB'):
            m = chan_metrics(a[..., c]); m['corr_mean'] = np.nanmean([m['corr_h'], m['corr_v'], m['corr_d']])
            rows.append(dict(img=i, src=s, channel=cn, **m))
    old = pd.DataFrame(rows)
    out = {}
    for met in ['entropy', 'corr_mean', 'std', 'mean']:
        f = oneway(old, met)
        rm = rm_anova(old.pivot_table(index='img', columns='channel', values=met)[['R', 'G', 'B']].to_numpy())
        out[met] = dict(oneway_F=float(f.statistic), oneway_p=float(f.pvalue), rm_F=rm['F'], rm_p_gg=rm['p_gg'])
        print('old-design', met, out[met])
    return out


def dilution(df, met='entropy', reps=200):
    col = df[(df.dataset == 'MESSIDOR') & (df.protocol == 'p256')]
    grey = df[(df.dataset == 'COVID-CT') & (df.protocol == 'p256')]
    ci, gi = col.img.unique(), grey.img.unique()
    res = []
    for share in (0.0, 0.25, 0.5, 0.65, 0.8, 0.9):
        p1, p2 = [], []
        for _ in range(reps):
            ng = int(round(100 * share)); nc = 100 - ng
            a = col[col.img.isin(rng.choice(ci, nc, replace=False))]
            b = grey[grey.img.isin(rng.choice(gi, ng, replace=False))].assign(img=lambda x: x.img + 10000)
            m = pd.concat([a, b])
            p1.append(oneway(m, met).pvalue)
            p2.append(rm_anova(m.pivot_table(index='img', columns='channel', values=met)[['R', 'G', 'B']].to_numpy())['p_gg'])
        res.append(dict(grey_share=share, metric=met, oneway_p_median=float(np.median(p1)),
                        oneway_sig_rate=float(np.mean(np.array(p1) < 0.05)),
                        rm_p_median=float(np.median(p2)), rm_sig_rate=float(np.mean(np.array(p2) < 0.05))))
        print(res[-1], flush=True)
    return res


if __name__ == '__main__':
    df = pd.read_csv(OUT + 'exp1_channel_metrics.csv')
    res = analyse(df)
    res.to_csv(OUT + 'exp1_h1_tests.csv', index=False)
    extra = {'old_design': reproduce_old(df)}
    extra['dilution'] = dilution(df, 'entropy') + dilution(df, 'corr_mean')
    ex = pd.read_csv(OUT + 'exp1_extras.csv')
    fr = ex['fov_retained'].dropna()
    extra['messidor_fov_retained'] = dict(n=int(len(fr)), mean=float(fr.mean()), min=float(fr.min()),
                                          p05=float(fr.quantile(0.05)))
    print('FOV retained', extra['messidor_fov_retained'])
    json.dump(extra, open(OUT + 'exp1_extra_results.json', 'w'), indent=1)
