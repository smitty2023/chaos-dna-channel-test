"""
exp1_channels.py - per-image, per-channel statistics under both preprocessing protocols.

Metrics per channel (computed on every pixel, no sub-sampling):
  entropy   Shannon entropy of the 256-bin histogram (bits)
  corr_h/v/d Pearson correlation of all horizontally / vertically / diagonally adjacent pairs
             inside the image (no wrap-around); corr_mean = their average
  mean, std  pixel mean and standard deviation
Also recorded: native mode, whether R==G==B exactly, and for fundus images the share of the
circular field of view (red > 20) that survives the p256 centre crop.
"""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import json, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
from PIL import Image
sys.path.insert(0, (PKG + r'/code'))
import data

OUT = data.ROOT / 'results'


def ent(c):
    h = np.bincount(c.ravel(), minlength=256).astype(np.float64); h /= h.sum(); h = h[h > 0]
    return float(-(h * np.log2(h)).sum())


def pear(a, b):
    a = a.astype(np.float64).ravel(); b = b.astype(np.float64).ravel()
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return np.nan
    return float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb))


def chan_metrics(c):
    return {'entropy': ent(c), 'corr_h': pear(c[:, :-1], c[:, 1:]), 'corr_v': pear(c[:-1], c[1:]),
            'corr_d': pear(c[:-1, :-1], c[1:, 1:]), 'mean': float(c.mean()), 'std': float(c.std())}


def fov_retention(item):
    im = Image.open(item['path']).convert('RGB'); a = np.asarray(im)
    fov = a[..., 0] > 20
    h, w = fov.shape; m = min(h, w)
    crop = np.zeros_like(fov); crop[(h - m) // 2:(h - m) // 2 + m, (w - m) // 2:(w - m) // 2 + m] = True
    return float((fov & crop).sum() / max(fov.sum(), 1))


def job(args):
    ds, i, item, kind, modality = args
    rows = []
    for prot in ('native', 'p256'):
        if 'pkl_index' in item and prot == 'native':
            continue
        a, mode = data.load(item, prot)
        same = bool((a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all())
        for c, cn in enumerate('RGB'):
            r = {'dataset': ds, 'img': i, 'kind': kind, 'modality': modality, 'protocol': prot,
                 'channel': cn, 'native_mode': mode, 'rgb_identical': same, 'H': a.shape[0], 'W': a.shape[1]}
            r.update(chan_metrics(a[..., c]))
            r['corr_mean'] = np.nanmean([r['corr_h'], r['corr_v'], r['corr_d']])
            rows.append(r)
    extra = {'dataset': ds, 'img': i}
    if ds == 'MESSIDOR':
        extra['fov_retained'] = fov_retention(item)
    return rows, extra


if __name__ == '__main__':
    man = data.manifest()
    tasks = [(ds, i, it, v['kind'], v['modality']) for ds, v in man.items() for i, it in enumerate(v['items'])]
    rows, extras = [], []
    with Pool(5) as p:
        for k, (r, e) in enumerate(p.imap_unordered(job, tasks, chunksize=4)):
            rows += r; extras.append(e)
            if k % 200 == 0:
                print(k, '/', len(tasks), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'exp1_channel_metrics.csv', index=False)
    pd.DataFrame(extras).to_csv(OUT / 'exp1_extras.csv', index=False)
    print(df.groupby(['dataset', 'protocol']).size())
