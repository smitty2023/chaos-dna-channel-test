"""
exp14_framework_heldout.py - out-of-sample evaluation of the reproducibility framework and the
justification of its thresholds (revision: R1-15, R1-18).

1. Held-out ciphers. Seven cipher implementations that did not exist when the thresholds of
   frame.py were fixed: the DNA-layer ciphers of exp10 on structure S2 (five) and S3 (two).
2. New, previously unseen faults:
     F6  weak chaotic parameter  : the A0 logistic parameter falls in a periodic window (key 0 of
                                   this study, found during the revision; Section 4.2)
     F7  S-box not applied       : A1-S3 whose substitution step is an identity (coding slip)
     F8  forward-only diffusion  : A1-S3 whose bidirectional diffusion skips the backward pass
     F9  nonce ignored           : A1-S3 whose joint keystream does not use the nonce
     F10 one shared orbit        : A1-S2 in which the three channels share one chaotic orbit
3. Null calibration of C1 and C3: false-alarm rates of the fixed thresholds for an ideal cipher,
   by Monte Carlo from the exact binomial model of NPCR.
4. C4b keystream screen (added in the revision): for 400 random keys, the Lyapunov exponent of every
   chaotic parameter the key selects and the byte entropy of the bare keystream; flags a design if
   any sampled key gives a non-positive exponent.
Images: 40 random 192x192 crops of the fundus photograph bundled with scikit-image (retina) and
of its immunohistochemistry image (the manifest images are not needed for these checks).
"""
import os, sys, hashlib, json, zlib
import numpy as np
import pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cipherlab as CL
import frame
from exp10_dna_layer import DNAVariant

OUT = os.environ.get('OUT_DIR', os.path.join(CL.PKG, 'results'))
KEYS = [f'tcsst-master-key-{i}' for i in range(5)]


def surrogate_images(n=40, side=192):
    from skimage import data as skd
    from PIL import Image
    rng = np.random.default_rng(2026); srcs = [skd.retina(), skd.immunohistochemistry()]
    out = []
    for i in range(n):
        a = srcs[i % 2]; h, w = a.shape[:2]; s = int(rng.integers(side, min(h, w) + 1))
        y, x = int(rng.integers(0, h - s + 1)), int(rng.integers(0, w - s + 1))
        out.append(np.asarray(Image.fromarray(a[y:y + s, x:x + s, :3]).resize((side, side), Image.LANCZOS), np.uint8))
    return out


# ---------------------------------------------------------------- faulty variants
class Faulty(CL.ChaosFamily):
    def __init__(self, key, fault):
        super().__init__(key, 'A1', 'S2' if fault == 'F10' else 'S3'); self.fault = fault; self.name = f'A1-{self.S}+{fault}'

    def _channel_cfg(self, c, side):
        kind, par, seed = super()._channel_cfg(c, side)
        if self.fault == 'F10':
            return 'logistic', CL.param_for('logistic', CL.unit(CL.h64(self.key, 'p', 0))), (self.key, 'ch', 0)
        return kind, par, seed

    def _joint_ks(self, n, nonce, tag):
        return super()._joint_ks(n, b'' if self.fault == 'F9' else nonce, tag)

    def encrypt(self, img, nonce=b'', side=None):
        H, W, _ = img.shape; side = side or {}
        flat = np.stack([self._chaos_layer(img[..., c], c, side) for c in range(3)], axis=1).reshape(-1)
        diff = (lambda f, k: (np.cumsum(f.astype(np.int64) + k) & 0xFF).astype(np.uint8)) if self.fault == 'F8' else CL.bidiffuse
        flat = diff(flat, self._joint_ks(flat.size, nonce, 'bd0'))
        if self.S == 'S3':
            for r in (1, 2):
                sb = np.arange(256, dtype=np.uint8) if self.fault == 'F7' else CL.keyed_sbox(self.key, f'sbox{r}')
                flat = diff(sb[flat], self._joint_ks(flat.size, nonce, f'bd{r}'))
        return flat.reshape(H, W, 3)


def make(name, key):
    mk = hashlib.sha512(key.encode()).digest() if isinstance(key, str) else key
    if name.startswith('D'):
        v, s = name.split('-'); return DNAVariant(mk, v, s)
    if '+' in name:
        return Faulty(mk, name.split('+')[1])
    a, s = name.split('-'); return CL.ChaosFamily(mk, a, s)


def per_image(name, imgs, rng):
    rows = []
    for i, img in enumerate(imgs):
        c = make(name, KEYS[i % 5]); enc = lambda m: c.encrypt(m, b'n', c.side_info(m, 'fundus'))
        c0 = enc(img); pos = (int(rng.integers(img.shape[0])), int(rng.integers(img.shape[1])), int(rng.integers(3)))
        r = {}
        dep = np.zeros((8, 8))
        for b in range(8):
            m2 = img.copy(); m2[pos] ^= np.uint8(1 << b); d = enc(m2) ^ c0
            r[f'npcr_b{b}'] = 100 * float((d != 0).mean()); dep[b] = [((d >> o) & 1).mean() for o in range(8)]
        # nonce sensitivity, recorded for F9 (not one of the five checks)
        r['nonce_npcr'] = 100 * float((c.encrypt(img, b'other', c.side_info(img, 'fundus')) != c0).mean())
        r['dep'] = dep; r['pos'] = pos; rows.append(r)
    return rows


def run_checks(name, imgs, img32, img32b, rng):
    rows = per_image(name, imgs, rng)
    nb = imgs[0].size
    planes = np.array([[r[f'npcr_b{b}'] for b in range(8)] for r in rows])
    dep = np.mean([r['dep'] for r in rows], axis=0)
    out = []
    claims = np.mean(planes[:, 0] >= frame.wu_npcr_crit(nb)) >= 0.5
    if claims:
        out.append(frame.c1_dispersion(planes[:, 0], nb)); out.append(frame.c3_coverage(planes, dep, nb))
    else:
        out += [dict(check=k, flag=False, statistic=np.nan, threshold='n/a', detail='no differential claim') for k in ('C1', 'C3')]
    # C2: re-execute the first stored row from source with a newly built cipher object
    c = make(name, KEYS[0]); img = imgs[0]; pos = rows[0]['pos']
    m2 = img.copy(); m2[pos] ^= np.uint8(1)
    sd = lambda m: c.side_info(m, 'fundus')
    rerun = 100 * float((c.encrypt(img, b'n', sd(img)) != c.encrypt(m2, b'n', sd(m2))).mean())
    out.append(frame.c2_reexecution({'npcr_b0': rows[0]['npcr_b0']}, {'npcr_b0': rerun}))
    mk = lambda im: (lambda kb: make(name, hashlib.sha512(kb).digest()).encrypt(im, b'n', make(name, hashlib.sha512(kb).digest()).side_info(im, 'fundus')))
    out.append(frame.c4_keyspace(mk(img32), img32, key_bits=512, n_random=400, rng=np.random.default_rng(3), confirm=mk(img32b)))
    res = []
    for o in out:
        o = dict(o); o['pipeline'] = name; res.append(o)
    extra = dict(pipeline=name, npcr_b0=planes[:, 0].mean(), npcr_b7=planes[:, 7].mean(), npcr_min=planes.min(axis=1).mean(),
                 T=float(np.mean([dep[b, o] for b in range(8) for o in range(b)])),
                 nonce_npcr=float(np.mean([r['nonce_npcr'] for r in rows])))
    return res, extra


# ---------------------------------------------------------------- null calibration
def null_calibration(n_images=185, nbytes=192 * 192 * 3, reps=20000, seed=1):
    rng = np.random.default_rng(seed); p = 255 / 256
    crit = frame.wu_npcr_crit(nbytes); _, sd_th = frame.npcr_theory(nbytes)
    fa1 = fa3 = 0; ratios = []
    for _ in range(reps):
        v = 100 * rng.binomial(nbytes, p, size=(n_images, 8)) / nbytes
        ratio = v[:, 0].std(ddof=1) / sd_th; ratios.append(ratio)
        fa1 += (ratio < 0.2) or (ratio > 5)
        rates = (v >= crit).mean(axis=0); fa3 += (rates[0] - rates.min()) > 0.10
    # downward dependency of an ideal cipher: mean of 28 change rates, each over n_images*nbytes/3 bytes
    sd_T = 0.5 / np.sqrt(28 * n_images * nbytes)
    return dict(n_images=n_images, nbytes=nbytes, reps=reps, c1_false_alarm=fa1 / reps,
                c1_ratio_q001=float(np.quantile(ratios, 0.001)), c1_ratio_q999=float(np.quantile(ratios, 0.999)),
                c3_plane_false_alarm=fa3 / reps, c3_T_ideal_sd=float(sd_T), c3_T_margin_sd=float(0.1 / sd_T),
                c4_familywise=0.05)


# ---------------------------------------------------------------- C4b keystream screen
def lyap(kind, r, n=4000, x=0.3141592):
    s = 0.0
    for _ in range(1000):
        x = r * x * (1 - x) if kind == 'logistic' else (r * np.sin(np.pi * x) if kind == 'sine' else (x / r if x < r else (1 - x) / (1 - r)))
    for _ in range(n):
        if kind == 'logistic':
            d = abs(r * (1 - 2 * x)); x = r * x * (1 - x)
        elif kind == 'sine':
            d = abs(r * np.pi * np.cos(np.pi * x)); x = r * np.sin(np.pi * x)
        else:
            d = 1 / r if x < r else 1 / (1 - r); x = x / r if x < r else (1 - x) / (1 - r)
        x = min(max(x, 1e-12), 1 - 1e-12); s += np.log(d + 1e-300)
    return s / n


def c4b(adaptation, n_keys=400, seed=4):
    rng = np.random.default_rng(seed); weak = 0; worst = 9.0
    for _ in range(n_keys):
        c = CL.ChaosFamily(rng.bytes(64), adaptation, 'S2')
        lam = min(lyap(*c._channel_cfg(ch, {'modality': 'fundus'})[:2]) for ch in range(3))
        worst = min(worst, lam); weak += lam <= 0
    return dict(check='C4b', pipeline=f'{adaptation} chaotic layer', flag=bool(weak > 0), statistic=weak / n_keys,
                threshold='no sampled key with Lyapunov exponent <= 0',
                detail=f'{weak} of {n_keys} random keys select a periodic parameter (min exponent {worst:.3f})')


def main():
    imgs = surrogate_images(); img32 = imgs[0][80:112, 80:112].copy(); img32b = imgs[1][80:112, 80:112].copy()
    rng = np.random.default_rng(14)
    rows, extras = [], []
    groups = {'held-out cipher': ['Dst-S2', 'Ddyn-S2', 'Dmix-S2', 'Dadd-S2', 'Dchn-S2', 'Ddyn-S3', 'Dadd-S3'],
              'new fault': ['A1-S3+F7', 'A1-S3+F8', 'A1-S3+F9', 'A1-S2+F10'],
              'clean reference': ['A1-S3', 'A1-S2']}
    for g, names in groups.items():
        for n in names:
            res, ex = run_checks(n, imgs, img32, img32b, rng)
            for r in res:
                r['group'] = g
            ex['group'] = g; rows += res; extras.append(ex)
            print(n, [(r['check'], r['flag']) for r in res], {k: round(v, 3) for k, v in ex.items() if isinstance(v, float)}, flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, 'exp14_framework_heldout.csv'), index=False)
            pd.DataFrame(extras).to_csv(os.path.join(OUT, 'exp14_heldout_metrics.csv'), index=False)
    # F6: weak parameter, key 0 of the study (A0 layer); C4b screen over random keys for every adaptation level
    kb = hashlib.sha512(KEYS[0].encode()).digest()
    r0 = CL.param_for('logistic', CL.unit(CL.h64(kb, 'p', 'uniform')))
    f6 = dict(check='C4b', pipeline='A0-S1+F6 (key 0)', group='new fault', flag=bool(lyap('logistic', r0) <= 0),
              statistic=lyap('logistic', r0), threshold='Lyapunov exponent > 0', detail=f'logistic r = {r0:.6f}')
    rows.append(f6)
    for a in ('A0', 'A1', 'A3'):
        d = c4b(a); d['group'] = 'C4b screen'; rows.append(d); print(d, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'exp14_framework_heldout.csv'), index=False)
    cal = null_calibration(); print(cal)
    cal60 = null_calibration(n_images=60, nbytes=192 * 192 * 3)
    json.dump({'n185': cal, 'n60': cal60}, open(os.path.join(OUT, 'exp14_null_calibration.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
