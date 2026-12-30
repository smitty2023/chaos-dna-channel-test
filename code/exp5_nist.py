"""
exp5_nist.py - NIST SP 800-22 under the multi-sequence protocol of Section 4.2 of the standard.

For each source, m = 100 sequences of n = 1,000,000 bits are tested. Sequence k is the
concatenation of the ciphertexts of images 2k and 2k+1 (MESSIDOR then HAM10000, p256), each
encrypted under its own 16-byte nonce from a generator seeded with 10,000 + k (distinct per image). Per test we report
  * the proportion of sequences with p >= 0.01 (acceptable range 0.99 +- 3 sqrt(0.99*0.01/100)
    = 0.9602 to four decimals; as in the NIST STS report, a sample of 100 passes with at least 96), and
  * P-value_T, the chi-square uniformity of the 100 p-values over ten bins (pass if >= 0.0001).
Every test is run once; no sequence is regenerated.

Sources: ORIG-P2, A1-S2, A1-S3, A0-S3, KEYLESS, AES-CTR, the raw plaintext images (negative
control), os.urandom (positive control), and two bare chaotic keystreams: the original
int(256x) logistic quantiser and the low-mantissa quantiser used in cipherlab.
"""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import hashlib, os, sys, json
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy import stats
sys.path.insert(0, (PKG + r'/code'))
import data, nist
import cipherlab as CL

OUT = (PKG + r'/results/')
NBITS = 1_000_000
M = 100
TESTS = ['Frequency (Monobit)', 'Block Frequency', 'Runs', 'Longest Run of Ones', 'FFT (Spectral)',
         'Cumulative Sums (Forward)', 'Cumulative Sums (Backward)', 'Approximate Entropy', 'Serial (1)', 'Serial (2)']


def images():
    man = data.manifest()
    its = man['MESSIDOR']['items'][100:200] + man['HAM10000']['items'][100:200]   # disjoint from exp2
    return its


def seq_bytes(source, k, its):
    rng = np.random.default_rng(10_000 + k)
    out = b''
    if source == 'urandom':
        return os.urandom(NBITS // 8)
    if source in ('logistic-int256', 'logistic-lowbits'):
        if source == 'logistic-int256':
            sys.path.insert(0, (PKG + r'/code/reference_ciphers'))
            from utils.bidirectional_diffusion import derive_keystream
            return derive_keystream(hashlib.sha512(b'k').digest(), NBITS // 8, 0x55, rng.bytes(16)).tobytes()
        return CL.to_bytes(CL.chaotic_stream('logistic', 3.99987, (b'k', rng.bytes(16)), NBITS // 8)).tobytes()
    for idx in (2 * k, 2 * k + 1):
        img, _ = data.load(its[idx], 'p256')
        nonce = rng.bytes(16)
        if source == 'PLAINTEXT':
            ct = img
        elif source == 'KEYLESS':
            ct = CL.Keyless().encrypt(img)
        elif source == 'AES-CTR':
            ct, _ = CL.Standard('nist-key', 'AES-CTR').encrypt(img, nonce)
        elif source == 'ORIG-P2':
            sys.path.insert(0, (PKG + r'/code/reference_ciphers')); sys.path.insert(0, (PKG + r'/code/reference_ciphers/phase2_adaptive'))
            from phase2_adaptive.adaptive_encryptor_improved import ChannelAdaptiveEncryptorImprovedNoHash
            ct = ChannelAdaptiveEncryptorImprovedNoHash('nist-key').encrypt_image(img, nonce=nonce)
        else:
            a, s = source.split('-'); c = CL.ChaosFamily('nist-key', a, s)
            ct = c.encrypt(img, nonce, c.side_info(img, 'fundus'))
        out += ct.tobytes()
    if len(out) * 8 < NBITS:                       # pad with the next image if two are too short
        img, _ = data.load(its[(2 * k + 2) % len(its)], 'p256'); out += CL.Keyless().encrypt(img).tobytes() if source == 'KEYLESS' else img.tobytes()
    return out[:NBITS // 8]


def job(args):
    source, k = args
    its = images()
    bits = np.unpackbits(np.frombuffer(seq_bytes(source, k, its), dtype=np.uint8))
    rep = nist.nist_battery(bits)
    return source, k, {t: rep[t]['p_value'] for t in TESTS}


MIN_PASS = 96   # NIST STS: minimum pass count for 100 sequences (0.99 - 3*sqrt(0.0099/100) = 0.9602)


def summarise(df):
    summ = []
    for s, g in df.groupby('source'):
        for t in TESTS:
            p = g[t].to_numpy()
            assert len(p) == M, (s, t, len(p))
            npass = int((p >= 0.01).sum())
            cnt = np.histogram(p, bins=10, range=(0, 1))[0]
            pt = float(stats.chi2.sf(((cnt - M / 10) ** 2 / (M / 10)).sum(), 9))
            summ.append(dict(source=s, test=t, n_pass=npass, proportion=npass / M, prop_ok=npass >= MIN_PASS,
                             uniformity_p=pt, unif_ok=pt >= 1e-4))
    sm = pd.DataFrame(summ); sm.to_csv(OUT + 'exp5_nist_summary.csv', index=False)
    print(sm.groupby('source')[['prop_ok', 'unif_ok']].sum())
    return sm


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--summary-only':
        summarise(pd.read_csv(OUT + 'exp5_nist_pvalues.csv')); sys.exit()
    sources = sys.argv[1].split(',') if len(sys.argv) > 1 else \
        ['urandom', 'PLAINTEXT', 'KEYLESS', 'AES-CTR', 'A1-S2', 'A1-S3', 'A0-S3', 'ORIG-P2', 'logistic-int256', 'logistic-lowbits']
    rows = []
    with Pool(int(os.environ.get("NWORK", "7"))) as p:
        for s, k, ps in p.imap_unordered(job, [(s, k) for s in sources for k in range(M)]):
            rows.append(dict(source=s, seq=k, **ps))
            if len(rows) % 50 == 0:
                print(len(rows), flush=True)
    df = pd.DataFrame(rows)
    path = OUT + 'exp5_nist_pvalues.csv'
    if os.path.exists(path):
        old = pd.read_csv(path); df = pd.concat([old[~old.source.isin(sources)], df])
    df.to_csv(path, index=False)
    summarise(df)
