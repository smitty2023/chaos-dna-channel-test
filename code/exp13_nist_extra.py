"""
exp13_nist_extra.py - the three NIST SP 800-22 tests not run in exp5 (revision, R2-12):
Binary Matrix Rank (2.5), Maurer's Universal Statistical (2.9) and Linear Complexity (2.10),
validated against the worked examples of the standard and applied with the protocol of exp5
(100 sequences of 10^6 bits per source, >= 96 passes, P-value_T >= 1e-4).

Images: the manifest images when datasets/ is present (as in exp5); otherwise 200 random
256x256 crops of three colour images bundled with scikit-image (retina: a fundus photograph;
immunohistochemistry; rocket), flagged in the output as 'surrogate'.
"""
import os, sys, hashlib, json
import numpy as np
import pandas as pd
from math import erfc, sqrt, log2, exp
from scipy import special, stats
from multiprocessing import Pool
import numba
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cipherlab as CL

PKG = CL.PKG
OUT = os.environ.get('OUT_DIR', os.path.join(PKG, 'results'))
NBITS = 1_000_000; M = 100


# ---------------------------------------------------------------- tests
def _rank_gf2(A):
    A = A.copy(); r = 0; n = A.shape[0]
    for c in range(A.shape[1]):
        p = np.nonzero(A[r:, c])[0]
        if p.size == 0:
            continue
        p = r + p[0]; A[[r, p]] = A[[p, r]]
        h = np.nonzero(A[:, c])[0]; h = h[h != r]; A[h] ^= A[r]; r += 1
        if r == n:
            break
    return r


def matrix_rank_test(bits, Q=32):
    N = bits.size // (Q * Q)
    mats = bits[:N * Q * Q].reshape(N, Q, Q).astype(np.uint8)
    ranks = np.array([_rank_gf2(m) for m in mats])
    FM = (ranks == Q).sum(); FM1 = (ranks == Q - 1).sum(); rest = N - FM - FM1
    p = np.array([0.2888, 0.5776, 0.1336])
    chi = ((np.array([FM, FM1, rest]) - N * p) ** 2 / (N * p)).sum()
    return float(np.exp(-chi / 2))


def universal_test(bits, L=None, Q=None):
    n = bits.size
    table = {6: (5.2177052, 2.954), 7: (6.1962507, 3.125), 8: (7.1836656, 3.238), 9: (8.1764248, 3.311),
             10: (9.1723243, 3.356), 11: (10.170032, 3.384), 12: (11.168765, 3.401), 13: (12.168070, 3.410),
             14: (13.167693, 3.416), 15: (14.167488, 3.419), 16: (15.167379, 3.421), 2: (1.5374383, 1.338),
             3: (2.4016068, 1.901), 4: (3.3112247, 2.358), 5: (4.2534266, 2.705), 1: (0.7326495, 0.690)}
    if L is None:
        L = 7 if n >= 904960 else 6
    if Q is None:
        Q = 10 * 2 ** L
    K = n // L - Q
    w = bits[:(Q + K) * L].reshape(Q + K, L).astype(np.int64) @ (1 << np.arange(L - 1, -1, -1))
    last = np.zeros(2 ** L, np.int64)
    for i in range(Q):
        last[w[i]] = i + 1
    s = 0.0
    for i in range(Q, Q + K):
        s += log2(i + 1 - last[w[i]]); last[w[i]] = i + 1
    f = s / K
    ev, var = table[L]
    c = 0.7 - 0.8 / L + (4 + 32 / L) * K ** (-3 / L) / 15
    sigma = c * sqrt(var / K)
    return float(erfc(abs(f - ev) / (sqrt(2) * sigma)))


@numba.njit(cache=True)
def berlekamp_massey(s):
    n = s.size; b = np.zeros(n, np.uint8); c = np.zeros(n, np.uint8); b[0] = 1; c[0] = 1
    L = 0; m = -1
    for N in range(n):
        d = s[N]
        for i in range(1, L + 1):
            d ^= c[i] & s[N - i]
        if d == 1:
            t = c.copy()
            for i in range(0, n - N + m):
                c[N - m + i] ^= b[i]
            if L <= N // 2:
                L = N + 1 - L; m = N; b = t
    return L


def linear_complexity_test(bits, Mb=500):
    N = bits.size // Mb
    mu = Mb / 2 + (9 + (-1) ** (Mb + 1)) / 36 - (Mb / 3 + 2 / 9) / 2 ** Mb
    nu = np.zeros(7)
    for i in range(N):
        Li = berlekamp_massey(bits[i * Mb:(i + 1) * Mb].astype(np.uint8))
        T = (-1) ** Mb * (Li - mu) + 2 / 9
        k = 0 if T <= -2.5 else 1 if T <= -1.5 else 2 if T <= -0.5 else 3 if T <= 0.5 else 4 if T <= 1.5 else 5 if T <= 2.5 else 6
        nu[k] += 1
    pi = np.array([0.01047, 0.03125, 0.125, 0.5, 0.25, 0.0625, 0.020833])   # constants of the NIST STS code
    chi = ((nu - N * pi) ** 2 / (N * pi)).sum()
    return float(special.gammaincc(3, chi / 2))


def validate():
    # binary expansion of e (SP 800-22 Appendix B) from the series sum 1/k!, in exact integer arithmetic
    prec = 1_000_000 + 64; t = 1 << prec; tot = 0; k = 0
    while t:
        tot += t; k += 1; t //= k
    v = (tot >> 64) - (2 << 1_000_000)           # fractional part of e, 10^6 bits
    s = '10' + bin(v)[2:].zfill(1_000_000)
    full = np.frombuffer(s.encode(), np.uint8) - 48
    off = [o for o in (0, 1, 2) if int((full[o:o + 1_000_000] == 0).sum()) == 499971]   # NIST data.e has 499,971 zeros
    print('e offset', off, flush=True)
    e = full[off[0]:off[0] + 1_000_000]
    res = []
    for name, got, ref in [
            ('Matrix Rank 2.5.8 (e, n=100000)', matrix_rank_test(e[:100000]), 0.532069),
            ('Universal 2.9.8 (e, n=1e6, L=7, Q=1280)', universal_test(e[:1_000_000], 7, 1280), 0.427733),
            ('Linear Complexity 2.10.8 (e, n=1e6, M=1000)', linear_complexity_test(e[:1_000_000], 1000), 0.845406)]:
        res.append(dict(test=name, got=got, ref=ref, ok=abs(got - ref) < 5e-4)); print(res[-1], flush=True)
    return res


# ---------------------------------------------------------------- sources
_IMGS = None


def images():
    global _IMGS
    if _IMGS is not None:
        return _IMGS
    try:
        import data
        man = data.manifest()
        its = man['MESSIDOR']['items'][100:200] + man['HAM10000']['items'][100:200]
        _IMGS = ('manifest', [data.load(it, 'p256')[0] for it in its])
        return _IMGS
    except Exception:
        pass
    from skimage import data as skd
    from PIL import Image
    rng = np.random.default_rng(2026); srcs = [skd.retina(), skd.immunohistochemistry(), skd.rocket()]
    out = []
    for i in range(200):
        a = srcs[i % 3]; h, w = a.shape[:2]; s = int(rng.integers(256, min(h, w) + 1))
        y, x = int(rng.integers(0, h - s + 1)), int(rng.integers(0, w - s + 1))
        out.append(np.asarray(Image.fromarray(a[y:y + s, x:x + s, :3]).resize((256, 256), Image.LANCZOS), np.uint8))
    _IMGS = ('surrogate', out)
    return _IMGS


def seq_bytes(source, k):
    rng = np.random.default_rng(10_000 + k)
    if source == 'urandom':
        return os.urandom(NBITS // 8)
    if source == 'logistic-int256':
        sys.path.insert(0, os.path.join(PKG, 'code/reference_ciphers'))
        from utils.bidirectional_diffusion import derive_keystream
        return derive_keystream(hashlib.sha512(b'k').digest(), NBITS // 8, 0x55, rng.bytes(16)).tobytes()
    if source == 'logistic-lowbits':
        return CL.to_bytes(CL.chaotic_stream('logistic', 3.99987, (b'k', rng.bytes(16)), NBITS // 8)).tobytes()
    _, imgs = images(); out = b''
    for idx in (2 * k, 2 * k + 1):
        img = imgs[idx]; nonce = rng.bytes(16)
        if source == 'PLAINTEXT':
            ct = img
        elif source == 'KEYLESS':
            ct = CL.Keyless().encrypt(img)
        elif source == 'AES-CTR':
            ct, _ = CL.Standard('nist-key', 'AES-CTR').encrypt(img, nonce)
        elif source == 'ORIG-P2':
            sys.path.insert(0, os.path.join(PKG, 'code/reference_ciphers')); sys.path.insert(0, os.path.join(PKG, 'code/reference_ciphers/phase2_adaptive'))
            from phase2_adaptive.adaptive_encryptor_improved import ChannelAdaptiveEncryptorImprovedNoHash
            ct = ChannelAdaptiveEncryptorImprovedNoHash('nist-key').encrypt_image(img, nonce=nonce)
        else:
            a, s = source.split('-'); c = CL.ChaosFamily('nist-key', a, s)
            ct = c.encrypt(img, nonce, c.side_info(img, 'fundus'))
        out += ct.tobytes()
    return out[:NBITS // 8]


TESTS = ['Binary Matrix Rank', "Maurer's Universal", 'Linear Complexity']


def job(args):
    source, k = args
    bits = np.unpackbits(np.frombuffer(seq_bytes(source, k), np.uint8))
    return source, k, {TESTS[0]: matrix_rank_test(bits), TESTS[1]: universal_test(bits), TESTS[2]: linear_complexity_test(bits)}


def main():
    val = validate()
    json.dump(val, open(os.path.join(OUT, 'exp13_nist_extra_validation.json'), 'w'), indent=1)
    sources = sys.argv[1].split(',') if len(sys.argv) > 1 else \
        ['urandom', 'PLAINTEXT', 'KEYLESS', 'AES-CTR', 'A1-S2', 'A1-S3', 'A0-S3', 'ORIG-P2', 'logistic-int256', 'logistic-lowbits']
    kind, _ = images(); print('images:', kind, flush=True)
    rows = []
    with Pool(int(os.environ.get('NWORK', '2'))) as p:
        for s, k, ps in p.imap_unordered(job, [(s, k) for s in sources for k in range(M)]):
            rows.append(dict(source=s, seq=k, images=kind, **ps))
            if len(rows) % 100 == 0:
                print(len(rows), flush=True)
                pd.DataFrame(rows).to_csv(os.path.join(OUT, 'exp13_nist_extra_pvalues.csv'), index=False)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, 'exp13_nist_extra_pvalues.csv'), index=False)
    summ = []
    for s, g in df.groupby('source'):
        for t in TESTS:
            p = g[t].to_numpy(); npass = int((p >= 0.01).sum())
            cnt = np.histogram(p, bins=10, range=(0, 1))[0]
            pt = float(stats.chi2.sf(((cnt - len(p) / 10) ** 2 / (len(p) / 10)).sum(), 9))
            summ.append(dict(source=s, test=t, n=len(p), n_pass=npass, prop_ok=npass >= 96, uniformity_p=pt, unif_ok=pt >= 1e-4, images=kind))
    sm = pd.DataFrame(summ); sm.to_csv(os.path.join(OUT, 'exp13_nist_extra_summary.csv'), index=False)
    print(sm.pivot(index='source', columns='test', values='n_pass'))


if __name__ == '__main__':
    main()
