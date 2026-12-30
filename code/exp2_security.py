"""
exp2_security.py - matched factorial security evaluation (H2, H3).

Images : p256 protocol; 60 MESSIDOR, 60 HAM10000, 35 Cataract, 30 COVID-CT (greyscale control)
Keys   : five master keys, image j uses key j mod 5
Mode   : deterministic (fixed empty nonce), the regime in which differential tests are defined

Per image x cipher:
  ciphertext statistics  entropy, local Shannon entropy (30 blocks x 1936 bytes), chi-square p,
                         |adjacent correlation| H/V/D
  differential           NPCR/UACI for a flip of bit b (b = 0..7) of one random byte; the bit-0
                         case is the conventional protocol; per output bit-plane change rates
  key sensitivity        NPCR between ciphertexts under the key and under the key with one of its
                         512 bits flipped (4 random positions per image)
  key-independence       share of identical bytes in the bit-0 differential under two different keys
  cost / correctness     encryption and decryption time, exact recovery
"""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import hashlib, json, zlib, os, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy import stats
sys.path.insert(0, (PKG + r'/code'))
import data, cipherlab as CL

IMPL = (PKG + r'/code/reference_ciphers')
OUT = (PKG + r'/results/')
KEYS = [f'tcsst-master-key-{i}' for i in range(5)]
NONCE = b''
FAMILY = [f'{a}-{s}' for a in ('A0', 'A0H', 'A1', 'A2', 'A3') for s in ('S1', 'S2', 'S3')]
CONTROLS = ['KEYLESS', 'AES-CTR', 'ChaCha20', 'AES-CBC']
ORIGINAL = ['ORIG-P1', 'ORIG-P2']
ALL = FAMILY + CONTROLS + ORIGINAL
SAMPLE = {'MESSIDOR': 60, 'HAM10000': 60, 'Cataract': 35, 'COVID-CT': 30}


# --------------------------------------------------------------- uniform wrapper
class Wrap:
    """Uniform interface: enc(img) -> ciphertext array, dec(ct) -> plaintext, with_key(bytes64)."""

    def __init__(self, name, key, modality):
        self.name, self.modality = name, modality
        self.mk = hashlib.sha512(key.encode()).digest()
        self._build(self.mk)

    def _build(self, mk):
        n = self.name
        if n in FAMILY:
            a, s = n.split('-'); self.c = CL.ChaosFamily(mk, a, s)
        elif n == 'KEYLESS':
            self.c = CL.Keyless()
        elif n in ('AES-CTR', 'ChaCha20', 'AES-CBC'):
            self.c = CL.Standard('x', n); self.c.k = hashlib.sha256(mk).digest()
        else:
            if IMPL not in sys.path:
                sys.path.insert(0, IMPL); sys.path.insert(0, IMPL + '/phase2_adaptive')
            if n == 'ORIG-P1':
                from phase1_baseline.uniform_encryptor import UniformEncryptor
                self.c = UniformEncryptor('x'); self.c.master_key = mk; self.c._extract_parameters()
            else:
                from phase2_adaptive.adaptive_encryptor_improved import ChannelAdaptiveEncryptorImprovedNoHash
                self.c = ChannelAdaptiveEncryptorImprovedNoHash('x'); self.c.master_key = mk
                self.c._initialize_encryptors()

    def with_key(self, mk):
        w = Wrap.__new__(Wrap); w.name, w.modality, w.mk = self.name, self.modality, mk; w._build(mk); return w

    def enc(self, img):
        n = self.name
        if n in FAMILY or n == 'KEYLESS':
            side = self.c.side_info(img, self.modality); self._side = side
            return self.c.encrypt(img, NONCE, side)
        if n in ('AES-CTR', 'ChaCha20', 'AES-CBC'):
            ct, self._full = self.c.encrypt(img, NONCE); return ct
        return self.c.encrypt_image(img, nonce=b'\x00' * 16)

    def dec(self, ct, shape):
        n = self.name
        if n in FAMILY or n == 'KEYLESS':
            return self.c.decrypt(ct, NONCE, self._side)
        if n in ('AES-CTR', 'ChaCha20', 'AES-CBC'):
            return self.c.decrypt(self._full, NONCE, shape)
        return self.c.decrypt_image(ct, nonce=b'\x00' * 16)


# --------------------------------------------------------------- metrics
def entropy(b):
    h = np.bincount(b.ravel(), minlength=256).astype(float); h /= h.sum(); h = h[h > 0]
    return float(-(h * np.log2(h)).sum())


def local_entropy(b, rng, k=30, tb=1936):
    """Mean entropy of k non-overlapping runs of tb consecutive bytes (raster order, R,G,B interleaved)
    at randomly chosen run-aligned positions. For an ideal cipher the bytes are i.i.d., so the
    Monte-Carlo calibration of the k x tb statistic applies unchanged."""
    f = b.ravel()
    slots = f.size // tb
    if slots < k:
        return np.nan
    starts = rng.choice(slots, k, replace=False) * tb
    return float(np.mean([entropy(f[s:s + tb]) for s in starts]))


def chi2_p(b):
    obs = np.bincount(b.ravel(), minlength=256); e = b.size / 256
    return float(stats.chi2.sf(((obs - e) ** 2 / e).sum(), 255))


def corr(c):
    out = []
    for a, b in ((c[:, :-1], c[:, 1:]), (c[:-1], c[1:]), (c[:-1, :-1], c[1:, 1:])):
        a = a.astype(float).ravel(); b = b.astype(float).ravel()
        out.append(abs(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan)
    return out


def npcr_uaci(c1, c2):
    d = c1 != c2
    return 100 * d.mean(), 100 * np.abs(c1.astype(int) - c2.astype(int)).mean() / 255


def job(args):
    ds, i, item, modality = args
    img, _ = data.load(item, 'p256')
    rng = np.random.default_rng(1000 + 7 * i + zlib.crc32(str(ds).encode()) % 997)
    pos = (int(rng.integers(img.shape[0])), int(rng.integers(img.shape[1])), int(rng.integers(3)))
    key = KEYS[i % 5]; key2 = KEYS[(i + 1) % 5]
    keybits = rng.choice(512, 4, replace=False)
    rows = []
    for name in ALL:
        if name.startswith('ORIG') and i % 2 == 1 and ds != 'Cataract':
            continue                                   # originals are slow: every other image
        w = Wrap(name, key, modality)
        t = time.perf_counter(); c = w.enc(img); te = time.perf_counter() - t
        t = time.perf_counter(); rec = w.dec(c, img.shape); td = time.perf_counter() - t
        r = dict(dataset=ds, img=i, cipher=name, key=i % 5, H=img.shape[0], W=img.shape[1],
                 lossless=bool(np.array_equal(rec, img)), enc_ms=1e3 * te, dec_ms=1e3 * td,
                 entropy=entropy(c), local_entropy=local_entropy(c, rng), chi2_p=chi2_p(c))
        cc = np.array([corr(c[..., k]) for k in range(3)])
        cc = np.abs(cc)   # magnitude per channel, then averaged over channels
        r.update(corr_h=np.nanmean(cc[:, 0]), corr_v=np.nanmean(cc[:, 1]), corr_d=np.nanmean(cc[:, 2]))
        diffs = {}
        for b in range(8):
            m2 = img.copy(); m2[pos] ^= np.uint8(1 << b)
            c2 = w.enc(m2)
            r[f'npcr_b{b}'], r[f'uaci_b{b}'] = npcr_uaci(c, c2)
            x = c ^ c2
            for ob in range(8):
                r[f'dep_{b}_{ob}'] = float(((x >> ob) & 1).mean())
            if b == 0:
                diffs['k1'] = ((c2.astype(int) - c.astype(int)) % 256)
        ks = []
        for kb in keybits:
            mk = bytearray(w.mk); mk[kb // 8] ^= 1 << (kb % 8)
            ks.append(npcr_uaci(c, w.with_key(bytes(mk)).enc(img))[0])
        r['keysens_npcr_min'] = float(min(ks)); r['keysens_npcr_mean'] = float(np.mean(ks))
        w2 = w.with_key(hashlib.sha512(key2.encode()).digest())
        c_a = w2.enc(img); m2 = img.copy(); m2[pos] ^= 1; c_b = w2.enc(m2)
        d2 = (c_b.astype(int) - c_a.astype(int)) % 256
        r['diff_key_identical'] = float((d2 == diffs['k1']).mean())
        rows.append(r)
    return rows


def wu_critical(nbytes, alpha=0.05):
    """Wu, Noonan & Agaian (2011) NPCR lower critical value and UACI two-sided interval, F = 255."""
    F, N = 255.0, float(nbytes)
    z1 = stats.norm.ppf(1 - alpha); z2 = stats.norm.ppf(1 - alpha / 2)
    npcr_star = (F - z1 * np.sqrt(F / N)) / (F + 1)
    mu = (F + 2) / (3 * F + 3)
    sig = np.sqrt((F + 2) * (F ** 2 + 2 * F + 3) / (18 * (F + 1) ** 2 * N * F))
    return 100 * npcr_star, 100 * (mu - z2 * sig), 100 * (mu + z2 * sig)


if __name__ == '__main__':
    n, lo, hi = wu_critical(256 * 256)
    print('Wu check 256x256:', round(n, 4), round(lo, 4), round(hi, 4))   # published: 99.5693, 33.2824-33.6447
    man = data.manifest()
    tasks = []
    for ds, k in SAMPLE.items():
        for i, it in enumerate(man[ds]['items'][:k]):
            tasks.append((ds, i, it, man[ds]['modality']))
    rows = []
    t0 = time.time()
    with Pool(int(os.environ.get("NWORK", "7"))) as p:
        for j, r in enumerate(p.imap_unordered(job, tasks)):
            rows += r
            if j % 10 == 0:
                print(j, '/', len(tasks), round(time.time() - t0), 's', flush=True)
                pd.DataFrame(rows).to_csv(OUT + 'exp2_security_partial.csv', index=False)
    df = pd.DataFrame(rows)
    crit = df.apply(lambda r: wu_critical(r.H * r.W * 3), axis=1, result_type='expand')
    df['npcr_crit'], df['uaci_lo'], df['uaci_hi'] = crit[0], crit[1], crit[2]
    df.to_csv(OUT + 'exp2_security.csv', index=False)
    os.remove(OUT + 'exp2_security_partial.csv')
    print(df.groupby('cipher')[['npcr_b0', 'npcr_b7', 'keysens_npcr_min', 'diff_key_identical', 'entropy', 'lossless']].mean().round(4))
