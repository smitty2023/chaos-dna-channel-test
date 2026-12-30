"""
exp9_sbox.py - revision: cryptographic characterisation of the S3 keyed S-box (reviewer R1-10, R2-8).

For 500 keys (two rounds each), a random permutation sample and the five study keys, computes the
difference-distribution-table maximum (differential uniformity), the Walsh spectrum (nonlinearity and
maximum linear probability), the algebraic degree via the Mobius transform, and the fixed-point count.
The AES S-box is included as a reference.

Output (results/): exp9_sbox_properties.csv.
"""
import os as _os, sys
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
sys.path.insert(0, _os.path.join(PKG, 'code'))
import numpy as np, pandas as pd, hashlib
import cipherlab as cl
R = _os.path.join(PKG, 'results') + '/'
pop = np.array([bin(i).count('1') for i in range(256)])


def ddt_max(S):
    x = np.arange(256); D = np.zeros((256, 256), int)
    for a in range(1, 256):
        D[a] = np.bincount(S[x] ^ S[x ^ a], minlength=256)
    return D[1:].max()


def fwht(F):
    F = F.astype(np.int64).copy(); h = 1
    while h < 256:
        F = F.reshape(F.shape[0], -1, 2 * h); a = F[:, :, :h].copy(); b = F[:, :, h:].copy()
        F[:, :, :h] = a + b; F[:, :, h:] = a - b; F = F.reshape(F.shape[0], 256); h *= 2
    return F


def sbox_props(S):
    S = np.asarray(S, np.int64); du = ddt_max(S); b = np.arange(1, 256)
    comp = pop[(S[None, :] & b[:, None])] & 1
    W = fwht(1 - 2 * comp); maxW = np.abs(W).max(); NL = 128 - maxW // 2; LP = (maxW / 256) ** 2
    A = comp.copy(); h = 1
    while h < 256:
        A = A.reshape(A.shape[0], -1, 2 * h); A[:, :, h:] ^= A[:, :, :h]; A = A.reshape(A.shape[0], 256); h *= 2
    deg = max(pop[np.nonzero(A[i])[0]].max() for i in range(255))
    return dict(DU=int(du), DP=du / 256, NL=int(NL), max_walsh=int(maxW), LP=float(LP), deg=int(deg),
                fixed_points=int((S == np.arange(256)).sum()))


def aes_sbox():
    s = [0] * 256; p = q = 1
    while True:
        p = p ^ ((p << 1) & 0xFF) ^ (0x1B if p & 0x80 else 0)
        q ^= q << 1; q ^= q << 2; q ^= q << 4; q &= 0xFF
        if q & 0x80:
            q ^= 0x09
        x = q ^ (((q << 1) | (q >> 7)) & 0xFF) ^ (((q << 2) | (q >> 6)) & 0xFF) ^ (((q << 3) | (q >> 5)) & 0xFF) ^ (((q << 4) | (q >> 4)) & 0xFF)
        s[p] = x ^ 0x63
        if p == 1:
            break
    s[0] = 0x63
    return np.array(s)


def main():
    rows = [dict(source='AES', key='aes', round=0, **sbox_props(aes_sbox()))]
    rngp = np.random.default_rng(5)
    for i in range(500):
        kb = hashlib.sha512(f'sbox-eval-key-{i}'.encode()).digest()
        for r in (1, 2):
            rows.append(dict(source='keyed', key=i, round=r, **sbox_props(cl.keyed_sbox(kb, f'sbox{r}'))))
    for i in range(1000):
        rows.append(dict(source='uniform random permutation', key=i, round=0, **sbox_props(rngp.permutation(256))))
    for k in [f'tcsst-master-key-{i}' for i in range(5)]:
        kb = hashlib.sha512(k.encode()).digest()
        for r in (1, 2):
            rows.append(dict(source='experiment keys', key=k, round=r, **sbox_props(cl.keyed_sbox(kb, f'sbox{r}'))))
    df = pd.DataFrame(rows); df.to_csv(R + 'exp9_sbox_properties.csv', index=False)
    print(df.groupby('source')[['DU', 'NL', 'LP', 'deg', 'fixed_points']].mean().round(3))


if __name__ == '__main__':
    main()
