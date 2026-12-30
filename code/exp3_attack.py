"""
exp3_attack.py - chosen-plaintext plane-recovery attack on T-function image ciphers.

Setting: the attacker can obtain encryptions of chosen images under the unknown key with the
same nonce as the target (nonce reuse, or the deterministic mode used for differential testing).
Goal: recover an unknown target image m* from its ciphertext c*.

If ciphertext bit-plane j depends only on plaintext bit-planes 0..j (a T-function, see exp2),
then with planes 0..j-1 of m* already known the map  u (plane j of the input) -> plane j of the
output  is affine over GF(2). It is learned from N+1 chosen plaintexts (N = bytes in the image)
and inverted by Gaussian elimination. Eight planes need 8(N+1) chosen plaintexts in total.
Success is verified by re-encrypting the recovered image and comparing with c*.
"""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import json, os, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd
sys.path.insert(0, (PKG + r'/code'))
import data
from exp2_security import Wrap, KEYS

OUT = (PKG + r'/results/')


def gf2_solve(A, b):
    """Solve A x = b over GF(2). A: (n, n) uint8 {0,1}, b: (n,). Returns (x, rank)."""
    n = A.shape[1]
    M = np.concatenate([A, b[:, None]], axis=1).astype(np.uint8)
    P = np.packbits(M, axis=1)                      # rows as packed bit strings
    rows = P.shape[0]; piv_cols = []; r = 0
    for col in range(n):
        byte, bit = divmod(col, 8); mask = np.uint8(0x80 >> bit)
        cand = np.nonzero(P[r:, byte] & mask)[0]
        if cand.size == 0:
            continue
        p = r + cand[0]
        if p != r:
            P[[r, p]] = P[[p, r]]
        hit = np.nonzero(P[:, byte] & mask)[0]
        hit = hit[hit != r]
        P[hit] ^= P[r]
        piv_cols.append(col); r += 1
        if r == rows:
            break
    U = np.unpackbits(P, axis=1)[:, :n + 1]
    x = np.zeros(n, dtype=np.uint8)
    for i, col in enumerate(piv_cols):
        x[col] = U[i, n]
    return x, r


def plane(arr, j):
    return ((arr.reshape(-1) >> j) & 1).astype(np.uint8)


def attack(w, target_ct, shape):
    N = int(np.prod(shape)); known = np.zeros(N, dtype=np.uint8); queries = 0
    for j in range(8):
        base = known.copy()
        v0 = plane(w.enc(base.reshape(shape)), j); queries += 1
        A = np.empty((N, N), dtype=np.uint8)
        for i in range(N):
            q = base.copy(); q[i] |= np.uint8(1 << j)
            A[:, i] = plane(w.enc(q.reshape(shape)), j) ^ v0; queries += 1
        u, rank = gf2_solve(A, plane(target_ct, j) ^ v0)
        known |= (u << j).astype(np.uint8)
    return known.reshape(shape), queries


def job(args):
    cipher, ds, i, item, modality, side = args
    img, _ = data.load(item, 'p256')
    h, w0 = img.shape[:2]
    m = img[(h - side) // 2:(h - side) // 2 + side, (w0 - side) // 2:(w0 - side) // 2 + side].copy()
    w = Wrap(cipher, KEYS[i % 5], modality)
    ct = w.enc(m)
    t = time.time(); rec, q = attack(w, ct, m.shape); dt = time.time() - t
    verified = bool(np.array_equal(w.enc(rec), ct))
    bits_ok = float(np.mean(np.unpackbits(rec) == np.unpackbits(m)))
    planes_ok = [float(np.mean(plane(rec, j) == plane(m, j))) for j in range(8)]
    if side == 32 or (i == 0 and ds == 'MESSIDOR' and cipher in ('A1-S3', 'ORIG-P2', 'A1-S2')):
        np.savez(OUT + f'exp3_example_{cipher}_{ds}_{i}_{side}.npz', target=m, ct=ct, rec=rec)
    return dict(cipher=cipher, dataset=ds, img=i, side=side, bytes=int(m.size), queries=q,
                exact=bool(np.array_equal(rec, m)), verified=verified, bit_accuracy=bits_ok,
                lsb_accuracy=planes_ok[0], msb_accuracy=planes_ok[7], seconds=dt)


if __name__ == '__main__':
    man = data.manifest()
    fast = ['A0-S1', 'A0-S2', 'A1-S1', 'A1-S2', 'A3-S1', 'A3-S2', 'A2-S1', 'A2-S2', 'A0H-S2',
            'A0-S3', 'A1-S3', 'A2-S3', 'A3-S3', 'KEYLESS']
    slow = ['ORIG-P1', 'ORIG-P2']
    tasks = []
    for ds in ('MESSIDOR', 'HAM10000'):
        mod = man[ds]['modality']
        for i in range(5):
            it = man[ds]['items'][i]
            tasks += [(c, ds, i, it, mod, 16) for c in fast]
            if i < 3:
                tasks += [(c, ds, i, it, mod, 16) for c in slow]
    # one larger demonstration per original cipher (32 x 32 x 3 = 3072 bytes)
    it = man['MESSIDOR']['items'][0]
    tasks += [(c, 'MESSIDOR', 0, it, 'fundus', 32) for c in ('ORIG-P2', 'A1-S2')]
    only = sys.argv[2].split(',') if len(sys.argv) > 2 else None   # re-run a subset and merge
    if only:
        tasks = [t for t in tasks if t[0] in only]
    # resume: each finished task is appended to a part file, so an interrupted run loses nothing
    part = OUT + 'exp3_attack_part_' + ('_'.join(only) if only else 'all') + '.csv'
    done = set()
    if os.path.exists(part):
        pp = pd.read_csv(part, on_bad_lines='skip').dropna(subset=['seconds'])
        pp.to_csv(part, index=False)   # drop a line cut off by a shutdown
        done = set(zip(pp.cipher, pp.dataset, pp.img, pp.side))
    tasks = [t for t in tasks if (t[0], t[1], t[2], t[5]) not in done]
    rows = pd.read_csv(part).to_dict('records') if os.path.exists(part) else []
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 7) as p:
        for r in p.imap_unordered(job, tasks):
            rows.append(r)
            pd.DataFrame([r]).to_csv(part, mode='a', header=not os.path.exists(part), index=False)
            print(r['cipher'], r['dataset'], r['img'], r['side'], 'exact', r['exact'], 'bits', round(r['bit_accuracy'], 3),
                  round(r['seconds'], 1), 's', flush=True)
    df = pd.DataFrame(rows)
    if only:
        old = pd.read_csv(OUT + 'exp3_attack.csv')
        df = pd.concat([old[~old.cipher.isin(only)], df], ignore_index=True)
    df.to_csv(OUT + 'exp3_attack.csv', index=False)
    print(df.groupby(['cipher', 'side'])[['exact', 'verified', 'bit_accuracy', 'lsb_accuracy', 'msb_accuracy', 'queries', 'seconds']].mean().round(3))
