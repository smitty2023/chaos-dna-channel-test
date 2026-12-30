"""
exp6_cost.py - encryption / decryption time and peak Python-heap memory under identical conditions.
Images: three MESSIDOR fundus images resized to 256x256 and 512x512 (Lanczos). Each timing is the
median of 5 runs after one warm-up; peak memory from tracemalloc during one encryption.
Single process, nothing else running.
"""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import sys, time, tracemalloc, platform
import numpy as np
import pandas as pd
from PIL import Image
sys.path.insert(0, (PKG + r'/code'))
import data
from exp2_security import Wrap, KEYS

OUT = (PKG + r'/results/')
CIPHERS = ['A0-S1', 'A0-S2', 'A0-S3', 'A1-S2', 'A1-S3', 'A2-S3', 'A3-S3', 'A0H-S3', 'KEYLESS',
           'AES-CTR', 'ChaCha20', 'AES-CBC', 'ORIG-P1', 'ORIG-P2']

if __name__ == '__main__':
    man = data.manifest(); rows = []
    for side in (256, 512):
        for j in range(3):
            im = Image.open(man['MESSIDOR']['items'][j]['path']).convert('RGB').resize((side, side), Image.LANCZOS)
            img = np.asarray(im, dtype=np.uint8)
            for name in CIPHERS:
                reps = 3 if name.startswith('ORIG') else 5
                w = Wrap(name, KEYS[0], 'fundus')
                c = w.enc(img); w.dec(c, img.shape)
                te, td = [], []
                for _ in range(reps):
                    t = time.perf_counter(); c = w.enc(img); te.append(time.perf_counter() - t)
                    t = time.perf_counter(); r = w.dec(c, img.shape); td.append(time.perf_counter() - t)
                tracemalloc.start(); w.enc(img); peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
                rows.append(dict(side=side, img=j, cipher=name, enc_ms=1e3 * np.median(te), dec_ms=1e3 * np.median(td),
                                 peak_mib=peak / 2 ** 20, lossless=bool(np.array_equal(r, img))))
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT + 'exp6_cost.csv', index=False)
    s = df.groupby(['cipher', 'side'])[['enc_ms', 'dec_ms', 'peak_mib']].median().round(2)
    s['MB_per_s_enc'] = (df.groupby(['cipher', 'side']).apply(lambda g: (g.side.iloc[0] ** 2 * 3 / 2 ** 20) / (g.enc_ms.median() / 1e3))).round(2)
    s.to_csv(OUT + 'exp6_cost_summary.csv')
    print(s)
    print(platform.processor(), platform.python_version(), np.__version__)
