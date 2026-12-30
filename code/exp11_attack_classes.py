"""
exp11_attack_classes.py - further attack classes against the S3 ciphers (revision: R1-19, R1-10, R2-8,
R1-14). Every test is run under one fixed key and nonce (the deterministic setting of Section 3.4),
with A1-S1 and A1-S2 as positive controls and AES-CTR under nonce reuse as a reference.

  KPA-affine   known-plaintext attack: fit an affine map over GF(2) from ciphertext bits to plaintext
               bits with 8N+1 random known pairs, then decrypt fresh ciphertexts (N = 192 bytes)
  KPA-plane0   the same with N+1 pairs, plane 0 only
  BLR          linearity test per bit-plane: share of output-plane bits with
               E(x)+E(x+a)+E(x+b)+E(x+a+b) = 0 for random x and random differences a, b confined
               to that plane (1.0 = affine on the plane, 0.5 = no linear structure)
  DIFF         differential uniformity: 4,096 random pairs with a fixed one-byte input difference;
               per output byte, chi-square test of the output-difference distribution and the
               largest observed differential probability
  LIN          linear-approximation scan: correlation of 4,000 random single-bit input/output mask
               pairs over 4,096 random plaintexts, against the null SD 1/sqrt(4096)
  RK           related keys: one master-key bit flipped; share of identical bytes between the
               ciphertext differences of two different plaintexts (1/256 when the related-key
               difference depends on the plaintext) and NPCR between the two ciphertexts
Plaintexts are uniform random, as is usual for these tests.
"""
import os, sys, hashlib, json
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cipherlab as CL
from scipy import stats
OUT = os.environ.get('OUT_DIR', os.path.join(CL.PKG, 'results'))
KEY = hashlib.sha512(b'tcsst-master-key-1').digest()
SHAPE_K = (8, 8, 3)        # N = 192 bytes for the known-plaintext attack
SHAPE_D = (16, 16, 3)      # N = 768 bytes for the other tests


def make(name, key=KEY):
    if name == 'AES-CTR':
        s = CL.Standard('x', 'AES-CTR'); s.k = hashlib.sha256(key).digest()
        return lambda m: s.encrypt(m, b'reused')[0]
    a, st = name.split('-'); c = CL.ChaosFamily(key, a, st)
    return lambda m: c.encrypt(m, b'reused', {})


def bits(a):
    return np.unpackbits(a.reshape(a.shape[0], -1), axis=1, bitorder='little')


def gf2_solve_multi(X, Y):
    """Least-squares-free exact solve over GF(2) of X W = Y (X: K x d, full column rank expected)."""
    import galois
    GF = galois.GF(2)
    d = X.shape[1]
    R = np.asarray(GF(np.hstack([X, Y]).astype(np.uint8)).row_reduce(), dtype=np.uint8)
    if not np.array_equal(R[:d, :d], np.eye(d, dtype=np.uint8)):
        return None                       # known pairs do not determine an affine map
    return R[:d, d:]


def kpa(enc, rng, plane0=False, n_test=20):
    N = int(np.prod(SHAPE_K)); d = (N if plane0 else 8 * N) + 1
    M = rng.integers(0, 256, (d + 40,) + SHAPE_K, dtype=np.uint8)
    C = np.stack([enc(m) for m in M])
    mb, cb = bits(M), bits(C)
    if plane0:
        mb = mb.reshape(len(M), N, 8)[:, :, 0]; cb = cb.reshape(len(M), N, 8)[:, :, 0]
    X = np.hstack([cb, np.ones((len(M), 1), np.uint8)])
    W = gf2_solve_multi(X, mb)
    if W is None:
        return dict(rank_ok=False, exact=0, bit_acc=np.nan)
    T = rng.integers(0, 256, (n_test,) + SHAPE_K, dtype=np.uint8)
    tb = bits(np.stack([enc(m) for m in T])); truth = bits(T)
    if plane0:
        tb = tb.reshape(n_test, N, 8)[:, :, 0]; truth = truth.reshape(n_test, N, 8)[:, :, 0]
    pred = (np.hstack([tb, np.ones((n_test, 1), np.uint8)]).astype(np.int64) @ W.astype(np.int64)) & 1
    return dict(rank_ok=True, exact=int((pred == truth).all(axis=1).sum()), bit_acc=float((pred == truth).mean()))


def blr(enc, rng, trials=200):
    out = []
    for j in range(8):
        z = []
        for _ in range(trials):
            x = rng.integers(0, 256, SHAPE_D, dtype=np.uint8)
            a = (rng.integers(0, 2, SHAPE_D) << j).astype(np.uint8); b = (rng.integers(0, 2, SHAPE_D) << j).astype(np.uint8)
            s = enc(x) ^ enc(x ^ a) ^ enc(x ^ b) ^ enc(x ^ a ^ b)
            z.append(1 - ((s >> j) & 1).mean())
        out.append(float(np.mean(z)))
    return out


def diff(enc, rng, n=4096, delta=0x01, pos=(8, 8, 1)):
    N = int(np.prod(SHAPE_D)); D = np.empty((n, N), np.uint8)
    for t in range(n):
        x = rng.integers(0, 256, SHAPE_D, dtype=np.uint8); x2 = x.copy(); x2[pos] ^= delta
        D[t] = (enc(x) ^ enc(x2)).reshape(-1)
    counts = np.stack([np.bincount(D[:, i], minlength=256) for i in range(N)])
    e = n / 256
    p = stats.chi2.sf(((counts - e) ** 2 / e).sum(axis=1), 255)
    return dict(max_dp=float(counts.max() / n), share_bytes_p_lt_0_001=float((p < 1e-3).mean()),
                share_bytes_deterministic=float((counts.max(axis=1) == n).mean()))


def lin(enc, rng, n=4096, pairs=4000):
    N = int(np.prod(SHAPE_D))
    X = rng.integers(0, 256, (n,) + SHAPE_D, dtype=np.uint8)
    xb = bits(X); cb = bits(np.stack([enc(x) for x in X]))
    ii = rng.integers(0, 8 * N, pairs); oo = rng.integers(0, 8 * N, pairs)
    corr = np.abs(1 - 2 * (xb[:, ii] ^ cb[:, oo]).mean(axis=0))
    sd = 1 / np.sqrt(n)
    return dict(max_abs_corr=float(corr.max()), null_sd=sd, share_above_4_5sd=float((corr > 4.5 * sd).mean()))


def related_key(name, rng, trials=40):
    same = []; npcr = []
    for t in range(trials):
        k = bytes(rng.integers(0, 256, 64, dtype=np.uint8)); kb = bytearray(k); bit = int(rng.integers(512))
        kb[bit // 8] ^= 1 << (bit % 8)
        e1, e2 = make(name, k), make(name, bytes(kb))
        x, y = (rng.integers(0, 256, SHAPE_D, dtype=np.uint8) for _ in range(2))
        dx = e1(x) ^ e2(x); dy = e1(y) ^ e2(y)
        same.append(float((dx == dy).mean())); npcr.append(100 * float((dx != 0).mean()))
    return dict(rk_identical_diff_share=float(np.mean(same)), rk_npcr=float(np.mean(npcr)))


def main():
    rng = np.random.default_rng(7)
    rows = []
    for name in ('A1-S1', 'A1-S2', 'A0-S3', 'A1-S3', 'A2-S3', 'AES-CTR'):
        enc = make(name)
        r = dict(cipher=name)
        k1 = kpa(enc, rng); k0 = kpa(enc, rng, plane0=True)
        r.update(kpa_affine_exact=f"{k1['exact']}/20", kpa_affine_bitacc=k1['bit_acc'],
                 kpa_plane0_exact=f"{k0['exact']}/20", kpa_plane0_bitacc=k0['bit_acc'])
        b = blr(enc, rng); r.update({f'blr_plane{j}': b[j] for j in range(8)})
        for delta in (0x01, 0x80):
            dd = diff(enc, rng, delta=delta); r.update({f'diff{delta:02x}_{k}': v for k, v in dd.items()})
        r.update(lin(enc, rng)); r.update(related_key(name, rng))
        rows.append(r); print(r, flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, 'exp11_attack_classes.csv'), index=False)


if __name__ == '__main__':
    main()
