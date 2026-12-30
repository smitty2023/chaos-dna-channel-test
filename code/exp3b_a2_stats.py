"""exp3b_a2_stats.py - how often does a single-bit chosen-plaintext query leave A2's side information
(rounded per-channel mean, SD and entropy) unchanged?  If it does, the query is encrypted under the
same chaotic parameters as the base image and the plane-recovery attack applies to it unchanged.
Measured on full p256 images (MESSIDOR, HAM10000) and on the 16x16 crops used in exp3."""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import json, sys
import numpy as np
sys.path.insert(0, (PKG + r'/code'))
import data
from cipherlab import channel_stats

OUT = (PKG + r'/results/')
rng = np.random.default_rng(11)
man = data.manifest(); res = []
for ds in ('MESSIDOR', 'HAM10000'):
    for i in range(5):
        img, _ = data.load(man[ds]['items'][i], 'p256')
        h, w = img.shape[:2]
        for name, im in (('p256', img), ('crop16', img[(h - 16) // 2:(h - 16) // 2 + 16, (w - 16) // 2:(w - 16) // 2 + 16].copy())):
            base = [channel_stats(im[..., c]) for c in range(3)]
            for b in range(8):
                same = 0; n = 200
                for _ in range(n):
                    y, x, c = int(rng.integers(im.shape[0])), int(rng.integers(im.shape[1])), int(rng.integers(3))
                    q = im.copy(); q[y, x, c] ^= np.uint8(1 << b)
                    same += channel_stats(q[..., c]) == base[c]
                res.append(dict(dataset=ds, img=i, size=name, H=im.shape[0], W=im.shape[1], bit=b, unchanged=same / n))
import pandas as pd
df = pd.DataFrame(res); df.to_csv(OUT + 'exp3b_a2_stats.csv', index=False)
print(df.groupby(['size', 'bit']).unchanged.mean().unstack().round(3))
