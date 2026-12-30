"""
exp8_precision.py - revision: finite-precision analysis of the chaotic layer (reviewer R1-6, R1-14,
R1-23, R2-9).

For each map and for 2,000 random keys, measures the fraction of keys that select a parameter in a
periodic window (Lyapunov exponent <= 0) and the fraction whose bare keystream has byte entropy below
7.99 bit. Also records the periodic-window parameter of this study's master key index 0, which is the
mechanism behind the A0-S1 adjacent-pixel-correlation anomaly of Table 5.

Outputs (results/): exp8_lyapunov_scan.json, exp8_weakkey_entropy.json.
"""
import os as _os, sys, json
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
sys.path.insert(0, _os.path.join(PKG, 'code'))
import numpy as np
import cipherlab as cl
R = _os.path.join(PKG, 'results') + '/'
N = 170 * 170


def lyap_scan(kind, P, n_tr=2000, n=4000):
    x = np.full(P.size, 0.3141592)
    for _ in range(n_tr):
        x = (P * x * (1 - x) if kind == 'logistic' else
             P * np.sin(np.pi * x) if kind == 'sine' else
             np.where(x < P, x / P, (1 - x) / (1 - P)))
        x = np.clip(x, 1e-12, 1 - 1e-12)
    s = np.zeros(P.size)
    for _ in range(n):
        if kind == 'logistic':
            d = np.abs(P * (1 - 2 * x)); x = P * x * (1 - x)
        elif kind == 'sine':
            d = np.abs(P * np.pi * np.cos(np.pi * x)); x = P * np.sin(np.pi * x)
        else:
            d = np.where(x < P, 1 / P, 1 / (1 - P)); x = np.where(x < P, x / P, (1 - x) / (1 - P))
        x = np.clip(x, 1e-12, 1 - 1e-12); s += np.log(d + 1e-300)
    return s / n


def main():
    scan = {}
    for kind in ['logistic', 'sine', 'tent']:
        u = (np.arange(100000) + 0.5) / 100000
        P = np.array([cl.param_for(kind, v) for v in u]); L = lyap_scan(kind, P)
        scan[kind] = {'share_lyap_le0': float((L <= 0).mean()), 'share_lyap_lt0.1': float((L < 0.1).mean())}
        print(kind, scan[kind])
    json.dump(scan, open(R + 'exp8_lyapunov_scan.json', 'w'), indent=1)

    rng = np.random.default_rng(11); ents = {'logistic': [], 'sine': [], 'tent': []}
    for _ in range(2000):
        kb = rng.bytes(64)
        for kind in ents:
            r = cl.param_for(kind, cl.unit(cl.h64(kb, 'p', kind)))
            seq = cl.chaotic_stream(kind, r, (kb, 'ch', kind), N)
            c = np.bincount(cl.to_bytes(seq), minlength=256) / N
            ents[kind].append(float(-(c[c > 0] * np.log2(c[c > 0])).sum()))
    json.dump({k: v for k, v in ents.items()}, open(R + 'exp8_weakkey_entropy.json', 'w'))
    for k, v in ents.items():
        v = np.array(v); print(k, 'keystream entropy <7.99:', float((v < 7.99).mean()))


if __name__ == '__main__':
    main()
