"""
exp1_ci.py - 90% confidence intervals of the paired channel differences (H1).

For every collection, protocol, metric and channel pair, the mean paired difference and its 90% t interval.
A paired TOST at alpha = 0.05 declares equivalence exactly when this interval lies inside the margin, so the
table gives the effect sizes and intervals behind every equivalence decision of exp1_stats.py.
"""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import sys
import numpy as np
import pandas as pd
from scipy import stats
sys.path.insert(0, (PKG + r'/code'))
from exp1_stats import METRICS, MARGIN, wide, tost_paired, OUT

if __name__ == '__main__':
    df = pd.read_csv(OUT + 'exp1_channel_metrics.csv')
    rows = []
    for (ds, prot), g in df.groupby(['dataset', 'protocol']):
        for met in METRICS:
            M = wide(g, met)
            for a, b in ((0, 1), (0, 2), (1, 2)):
                d = M[:, a] - M[:, b]; n = len(d); m = float(d.mean())
                se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
                h = float(stats.t.ppf(0.95, n - 1) * se) if se > 0 else 0.0
                lo, hi = m - h, m + h
                inside = (-MARGIN[met] < lo) and (hi < MARGIN[met])
                p = tost_paired(d, MARGIN[met])
                assert inside == (p < 0.05) or se == 0, (ds, prot, met, a, b)   # CI rule = TOST rule
                rows.append(dict(dataset=ds, protocol=prot, metric=met, pair='RGB'[a] + 'RGB'[b], n=n,
                                 mean_diff=m, ci90_lo=lo, ci90_hi=hi, margin=MARGIN[met], inside_margin=inside))
    out = pd.DataFrame(rows); out.to_csv(OUT + 'exp1_ci.csv', index=False)
    print(out[out.protocol == 'native'].round(4).to_string())
