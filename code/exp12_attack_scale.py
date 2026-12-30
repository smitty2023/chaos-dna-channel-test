"""
exp12_attack_scale.py - scalability of the chosen-plaintext attacks (revision: R1-9, R1-21, R2-6).

Part A  Generic bit-plane attack (Section 3.5) on A1-S1 and A1-S2 for square crops of side 16-64,
        with Gaussian elimination in C on 64-bit words (gf2solve.c). Records query time,
        elimination time, the density of every plane matrix and its bandwidth, and checks that
        the recovered crop re-encrypts to the target.
Part B  Equivalent-key attacks that use the public structure of the layers and need O(log N)
        chosen plaintexts, run on full 256x256 and 512x512 images:
          S1  y = prefix-XOR(m[P] xor k) per channel, nonce not used by the chaos layer
              -> 1 + ceil(log2(HW)/8) chosen plaintexts recover (P, k) for every channel
          S2  the bidirectional modular-addition diffusion is affine over Z_256 with a public
              unit-triangular linear part, so it is removed up to an unknown constant e;
              plane 0 then reveals P (log2(HW) queries) and 7 further queries reveal the
              constant -> 1 + log2(HW) + 7 chosen plaintexts under the target's nonce
        The same procedure is run against S3 (expected to fail) and, for S2, with a nonce that
        differs from the target's (expected to fail).
Targets are images bundled with scikit-image (astronaut, coffee), resized; the attacks use only
the cipher's algebra and do not depend on image content.
"""
import os, sys, time, ctypes, json, subprocess
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cipherlab as CL

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('OUT_DIR', os.path.join(CL.PKG, 'results'))
SO = os.path.join(os.environ.get('TMPDIR', '/tmp'), 'gf2solve.so')
if not os.path.exists(SO):
    subprocess.check_call(['gcc', '-O3', '-march=native', '-shared', '-fPIC', os.path.join(HERE, 'gf2solve.c'), '-o', SO])
LIB = ctypes.CDLL(SO)
LIB.gf2_solve.restype = ctypes.c_int
KEY = 'tcsst-master-key-1'


def target_image(side, which='astronaut'):
    from skimage import data as skd
    from PIL import Image
    a = getattr(skd, which)()
    h, w = a.shape[:2]; m = min(h, w)
    a = a[(h - m) // 2:(h - m) // 2 + m, (w - m) // 2:(w - m) // 2 + m]
    return np.asarray(Image.fromarray(a).resize((side, side), Image.LANCZOS), dtype=np.uint8)


def solve_c(A, b):
    n = A.shape[0]; words = (n + 1 + 63) // 64
    M = np.zeros((n, words * 64), np.uint8); M[:, :n] = A; M[:, n] = b
    packed = np.packbits(M.reshape(n, words, 64)[:, :, ::-1], axis=2).reshape(n, words, 8)[:, :, ::-1]
    W = np.ascontiguousarray(packed.reshape(n, words * 8)).view(np.uint64).copy()
    x = np.zeros(n, np.uint8)
    r = LIB.gf2_solve(W.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), n, words, x.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
    return x, r


def plane(a, j):
    return ((a.reshape(-1) >> j) & 1).astype(np.uint8)


def generic_attack(enc, ct, shape):
    N = int(np.prod(shape)); known = np.zeros(N, np.uint8); tq = te = 0.0; dens = []; band = []; q = 0
    for j in range(8):
        t0 = time.time()
        v0 = plane(enc(known.reshape(shape)), j); q += 1
        A = np.empty((N, N), np.uint8)
        for i in range(N):
            x = known.copy(); x[i] |= np.uint8(1 << j)
            A[:, i] = plane(enc(x.reshape(shape)), j) ^ v0; q += 1
        tq += time.time() - t0
        dens.append(float(A.mean()))
        r_, c_ = np.nonzero(A); band.append(float(np.percentile(np.abs(r_ - c_), 95)) / N if r_.size else 0.0)
        t0 = time.time(); u, rank = solve_c(A, plane(ct, j) ^ v0); te += time.time() - t0
        known |= (u << j).astype(np.uint8)
    return known.reshape(shape), q, tq, te, float(np.mean(dens)), float(np.max(band))


# ---------------------------------------------------------------- equivalent-key attacks
def s1_equivalent_key(enc, ct, shape):
    H, W, _ = shape; n = H * W; nb = int(np.ceil(np.log2(n) / 8)); q = 0
    def w_of(c):     # adjacent XOR along each channel's stream
        y = c.reshape(n, 3).astype(np.uint8)
        return y ^ np.vstack([np.zeros((1, 3), np.uint8), y[:-1]])
    k = w_of(enc(np.zeros(shape, np.uint8))); q += 1
    P = np.zeros((n, 3), np.int64); idx = np.arange(n)
    for b in range(nb):
        img = np.repeat(((idx >> (8 * b)) & 255).astype(np.uint8)[:, None], 3, axis=1).reshape(shape)
        P |= (w_of(enc(img)) ^ k).astype(np.int64) << (8 * b); q += 1
    wt = w_of(ct) ^ k
    rec = np.zeros((n, 3), np.uint8)
    for c in range(3):
        rec[P[:, c], c] = wt[:, c]
    return rec.reshape(shape), q


def strip_bidiffuse(c):
    d = c.reshape(-1).astype(np.int64)
    s2 = (d - np.concatenate([d[1:], [0]])) & 0xFF        # R^{-1}
    return ((s2 - np.concatenate([[0], s2[:-1]])) & 0xFF).astype(np.uint8)   # C^{-1}


def s2_equivalent_key(enc, enc_target_nonce_ct, shape):
    H, W, _ = shape; n = H * W; nbits = int(np.ceil(np.log2(n))); q = 0
    def zc(img):
        return strip_bidiffuse(enc(img)).reshape(n, 3)
    z0 = zc(np.zeros(shape, np.uint8)); q += 1
    def adj0(z):
        p = z & 1
        return p ^ np.vstack([np.zeros((1, 3), np.uint8), p[:-1]])
    a0 = adj0(z0)
    P = np.zeros((n, 3), np.int64); idx = np.arange(n)
    for b in range(nbits):
        img = np.repeat(((idx >> b) & 1).astype(np.uint8)[:, None], 3, axis=1).reshape(shape)
        P |= (adj0(zc(img)) ^ a0).astype(np.int64) << b; q += 1
    # constant: queries with U = 2^j at every stream position  (m[P(0)] = 2^j, all else 0)
    a = np.zeros((n, 3), np.uint8)
    for j in range(7):
        img = np.zeros((n, 3), np.uint8)
        for c in range(3):
            img[P[0, c], c] = 1 << j
        dz = (zc(img.reshape(shape)).astype(np.int64) - z0) & 0xFF; q += 1
        a |= ((dz == (256 - (1 << j)) % 256).astype(np.uint8) << j)
    zt = strip_bidiffuse(enc_target_nonce_ct).reshape(n, 3)
    U = (((zt.astype(np.int64) - z0 + a) & 0xFF).astype(np.uint8)) ^ a       # = prefix-XOR(m[P] xor 0)
    t = U ^ np.vstack([np.zeros((1, 3), np.uint8), U[:-1]])
    rec = np.zeros((n, 3), np.uint8)
    for c in range(3):
        rec[P[:, c], c] = t[:, c]
    return rec.reshape(shape), q


def main():
    rows = []
    # ---------------- Part B first (fast)
    for side in (256, 512):
        for which in ('astronaut', 'coffee'):
            m = target_image(side, which)
            for name in ('A0-S1', 'A1-S1', 'A3-S1', 'A0-S2', 'A1-S2', 'A3-S2', 'A1-S3'):
                a, s = name.split('-'); ciph = CL.ChaosFamily(KEY, a, s)
                side_info = ciph.side_info(m, 'fundus')
                for nonce_case in ('same nonce', 'fresh nonce'):
                    qn = b'target' if nonce_case == 'same nonce' else b'query'
                    enc = lambda x: ciph.encrypt(x, qn, side_info)
                    ct = ciph.encrypt(m, b'target', side_info)
                    t0 = time.time()
                    if s == 'S1':
                        rec, q = s1_equivalent_key(enc, ct, m.shape)
                    else:
                        rec, q = s2_equivalent_key(enc, ct, m.shape)
                    dt = time.time() - t0
                    r = dict(part='B equivalent key', cipher=name, image=which, side=side, nonce=nonce_case,
                             method='S1 procedure' if s == 'S1' else 'S2 procedure', queries=q,
                             exact=bool(np.array_equal(rec, m)),
                             bit_accuracy=float(np.mean(np.unpackbits(rec) == np.unpackbits(m))), seconds=dt)
                    rows.append(r); print(r, flush=True)
                    if side == 256 and which == 'astronaut' and nonce_case == 'same nonce':
                        np.savez_compressed(os.path.join(OUT, f'exp12_example_{name}_256.npz'), target=m, ct=ct, rec=rec)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'exp12_attack_scale.csv'), index=False)
    # ---------------- Part A: generic plane attack, growing crops
    for side in (16, 24, 32, 48, 64):
        m = target_image(side)
        for name in ('A1-S1', 'A1-S2'):
            if name == 'A1-S1' and side > 32:
                continue
            a, s = name.split('-'); ciph = CL.ChaosFamily(KEY, a, s)
            enc = lambda x: ciph.encrypt(x, b'target', {})
            ct = enc(m)
            rec, q, tq, te, dens, band = generic_attack(enc, ct, m.shape)
            r = dict(part='A generic plane attack', cipher=name, image='astronaut', side=side, nonce='same nonce',
                     method='bit-plane GF(2)', N=int(m.size), queries=q, exact=bool(np.array_equal(rec, m)),
                     verified=bool(np.array_equal(enc(rec), ct)),
                     bit_accuracy=float(np.mean(np.unpackbits(rec) == np.unpackbits(m))),
                     query_s=tq, elim_s=te, seconds=tq + te, matrix_density=dens, band95_over_N=band)
            rows.append(r); print(r, flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, 'exp12_attack_scale.csv'), index=False)


if __name__ == '__main__':
    main()
