#!/usr/bin/env python3
"""exp15_multiplicity_complete.py  -- Round-2 reviewer response (Comment 6).

Complete multiple-testing-correction statement across the whole confirmatory
test family. Reads the per-test p-values already produced by the pipeline and
applies Holm (family-wise) and Benjamini-Hochberg (FDR) corrections within each
pre-specified family and over the pooled sets.

Confirmatory families:
  (i)   H1 omnibus repeated-measures ANOVA, Greenhouse-Geisser   (28 tests)
  (ii)  H1 channel-pair Wilcoxon signed-rank                     (84 tests)
  (iii) H2 S3 TOST equivalence                                   (20 tests)
Friedman and within-image permutation tests of the H1 omnibus are reported as
robustness checks, not as additional confirmatory families, so the global
"ALL" pool is (i)+(ii)+(iii) = 132 tests.

Confirmatory H1 = the colour collections (channels may differ); the greyscale
collections are null controls and are excluded from the H1 confirmatory set.

Input : results/exp1_h1_tests.csv, results/exp7_anova_diagnostics.csv,
        results/exp7_tost_corrected.csv
Output: results/expS2_multiplicity_complete.csv   (Supplementary Table, Section S2)
"""
import os, numpy as np, pandas as pd

ROOT = os.environ.get("PKG_ROOT",
       os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
R = os.path.join(ROOT, "results")

def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for i, idx in enumerate(o):
        run = max(run, (m - i) * p[idx]); adj[idx] = min(run, 1.0)
    return adj

def bh(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 1.0
    for i in range(m - 1, -1, -1):
        idx = o[i]; run = min(run, m / (i + 1) * p[idx]); adj[idx] = min(run, 1.0)
    return adj

COLOUR = {"colour-medical", "colour-natural"}
h1 = pd.read_csv(os.path.join(R, "exp1_h1_tests.csv"))
h1c = h1[h1["kind"].isin(COLOUR)].copy()                      # 28 confirmatory cells
gg = pd.read_csv(os.path.join(R, "exp7_anova_diagnostics.csv"))["p_GG"].values  # 28
tost = pd.read_csv(os.path.join(R, "exp7_tost_corrected.csv"))
s3 = tost[tost["structure"] == "S3"]["tost_p"].values         # 20

fam = {
    "H1 omnibus rmANOVA-GG":             (gg,                              "lt"),
    "H1 omnibus Friedman":               (h1c["friedman_p"].values,       "lt"),
    "H1 omnibus permutation":            (h1c["perm_p"].values,           "lt"),
    "H1 pairwise Wilcoxon (3 pairs x 28)":(np.concatenate(
         [h1c[c].values for c in ("wilcoxon_holm_RG","wilcoxon_holm_RB","wilcoxon_holm_GB")]), "lt"),
    "H2 TOST equivalence (S3, 20)":      (s3,                             "lt"),
}
# pooled sets: primary = GG (28) + TOST (20); ALL confirmatory = GG + Wilcoxon + TOST
pooled_primary = np.concatenate([gg, s3])
pooled_all = np.concatenate([gg,
    np.concatenate([h1c[c].values for c in ("wilcoxon_holm_RG","wilcoxon_holm_RB","wilcoxon_holm_GB")]),
    s3])
fam["GLOBAL pooled primary (28 H1 + 20 H2)"] = (pooled_primary, "lt")
fam["GLOBAL pooled ALL (132 tests)"]         = (pooled_all, "lt")

ALPHA = 0.05
rows = []
for name, (p, _) in fam.items():
    p = np.asarray(p, float); hp = holm(p); bp = bh(p)
    rows.append(dict(family=name, n=len(p),
                     raw_sig=int((p < ALPHA).sum()),
                     holm_sig=int((hp < ALPHA).sum()), holm_maxp=float(hp.max()),
                     bh_sig=int((bp < ALPHA).sum()),   bh_maxp=float(bp.max())))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(R, "expS2_multiplicity_complete.csv"), index=False)
print(out.to_string(index=False))
