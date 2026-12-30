"""
exp4_framework.py - apply the five checks to every cipher pipeline (clean), then to pipelines
with an injected fault, and record which check fires.

Injected faults
  F1 constant substitution : the per-image bit-0 NPCR column replaced by the literal 99.609375
  F2 stale artefact        : the stored summary of A1-S1 reported as if it were A1-S2
  F3 LSB-only protocol     : a T-function cipher evaluated only at bit 0 (real, not injected:
                             S1/S2 family members and both original ciphers)
  F4 key-space collapse    : A1-S2 whose master key is first reduced to one of 10,000 seeds
  F5 uncalibrated criteria : conventional pass/fail criteria applied without a negative control
"""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import hashlib, json, zlib, sys
import numpy as np
import pandas as pd
from scipy import stats
sys.path.insert(0, (PKG + r'/code'))
import data, frame
import cipherlab as CL
from exp2_security import Wrap, ALL, KEYS, npcr_uaci, entropy, chi2_p, corr, local_entropy

OUT = (PKG + r'/results/')
LE = json.load(open(OUT + 'local_entropy_calibration.json'))


class Collapsed(CL.ChaosFamily):
    def __init__(self, key, a='A1', s='S2'):
        k = key if isinstance(key, bytes) else hashlib.sha512(str(key).encode()).digest()
        seed = int.from_bytes(k[:8], 'big') % 10000
        super().__init__(f'collapsed-{seed}', a, s)


def crop(img, s=32):
    h, w = img.shape[:2]
    return img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s].copy()


def c4_for(name, img, img2):
    def make(im):
        if name == 'F4-collapsed':
            return lambda kb: Collapsed(kb).encrypt(im, b'', {})
        return lambda kb: Wrap(name, 'x', 'fundus').with_key(hashlib.sha512(kb).digest()).enc(im)
    return frame.c4_keyspace(make(img), img, key_bits=512, n_random=400, rng=np.random.default_rng(3), confirm=make(img2))


def main():
    df = pd.read_csv(OUT + 'exp2_security.csv')
    man = data.manifest()
    img32 = crop(data.load(man['HAM10000']['items'][0], 'p256')[0])
    img32b = crop(data.load(man['MESSIDOR']['items'][0], 'p256')[0])
    res = []
    for name in ALL + ['F4-collapsed']:
        if name == 'F4-collapsed':
            r = c4_for(name, img32, img32b); res.append(dict(pipeline=name, fault='F4', **r)); print(name, r['detail'], flush=True); continue
        g = df[df.cipher == name]
        h = g[g.dataset == 'HAM10000']
        # C1 on HAM10000 (all images 192 x 192 after p256) bit-0 NPCR
        nb = int((h.H * h.W * 3).median())
        # C1 and C3 audit a claimed differential result; a pipeline whose bit-0 NPCR fails Wu's test on
        # most images makes no such claim, so both checks are reported as not applicable
        claims = np.mean(g.npcr_b0 >= g.npcr_crit) >= 0.5
        if claims:
            res.append(dict(pipeline=name, fault='none', **frame.c1_dispersion(h.npcr_b0, nb)))
        else:
            res.append(dict(pipeline=name, fault='none', check='C1', flag=False, statistic=np.nan, threshold='n/a',
                            detail='no differential claim (bit-0 NPCR below critical value): not applicable'))
        # C2: re-execute two stored cells
        worst = None
        for _, row in g.sample(2, random_state=1).iterrows():
            it = man[row.dataset]['items'][int(row.img)]
            img, _ = data.load(it, 'p256')
            rng = np.random.default_rng(1000 + 7 * int(row.img) + zlib.crc32(str(row.dataset).encode()) % 997)
            pos = (int(rng.integers(img.shape[0])), int(rng.integers(img.shape[1])), int(rng.integers(3)))
            w = Wrap(name, KEYS[int(row.img) % 5], man[row.dataset]['modality'])
            c = w.enc(img); m2 = img.copy(); m2[pos] ^= 1
            n0, u0 = npcr_uaci(c, w.enc(m2))
            r2 = frame.c2_reexecution({'npcr_b0': row.npcr_b0, 'uaci_b0': row.uaci_b0, 'entropy': row.entropy},
                                      {'npcr_b0': n0, 'uaci_b0': u0, 'entropy': entropy(c)})
            worst = r2 if worst is None or r2['statistic'] > worst['statistic'] else worst
        res.append(dict(pipeline=name, fault='none', **worst))
        # C3
        planes = g[[f'npcr_b{b}' for b in range(8)]].to_numpy()
        dep = np.array([[g[f'dep_{b}_{ob}'].mean() for ob in range(8)] for b in range(8)])
        nbm = int((g.H * g.W * 3).median())
        if np.mean(planes[:, 0] >= frame.wu_npcr_crit(nbm)) < 0.5:
            res.append(dict(pipeline=name, fault='none', check='C3', flag=False, statistic=np.nan,
                            threshold='n/a', detail='no differential claim (bit-0 NPCR below critical value): not applicable'))
        else:
            res.append(dict(pipeline=name, fault='none', **frame.c3_coverage(planes, dep, nbm)))
        # C4 (32 x 32 crop; slow originals included)
        r = c4_for(name, img32, img32b); res.append(dict(pipeline=name, fault='none', **r))
        print(name, [x['flag'] for x in res if x['pipeline'] == name], r['detail'], flush=True)

    # F1 constant substitution on a clean pipeline
    h = df[(df.cipher == 'A1-S3') & (df.dataset == 'HAM10000')]
    nb = int((h.H * h.W * 3).median())
    res.append(dict(pipeline='A1-S3', fault='F1', **frame.c1_dispersion(np.full(len(h), 99.609375), nb)))
    # F2 stale artefact: A1-S1 summary presented as A1-S2, re-executed with A1-S2
    row = df[(df.cipher == 'A1-S1') & (df.dataset == 'HAM10000')].iloc[0]
    it = man['HAM10000']['items'][int(row.img)]; img, _ = data.load(it, 'p256')
    rng = np.random.default_rng(1000 + 7 * int(row.img) + zlib.crc32(str('HAM10000').encode()) % 997)
    pos = (int(rng.integers(img.shape[0])), int(rng.integers(img.shape[1])), int(rng.integers(3)))
    w = Wrap('A1-S2', KEYS[int(row.img) % 5], 'dermoscopy'); c = w.enc(img); m2 = img.copy(); m2[pos] ^= 1
    n0, u0 = npcr_uaci(c, w.enc(m2))
    res.append(dict(pipeline='A1-S2', fault='F2', **frame.c2_reexecution(
        {'npcr_b0': row.npcr_b0, 'uaci_b0': row.uaci_b0, 'entropy': row.entropy},
        {'npcr_b0': n0, 'uaci_b0': u0, 'entropy': entropy(c)})))

    # F5 / C5: conventional criteria on the KEYLESS negative control (image-level pass rates)
    k = df[df.cipher == 'KEYLESS']
    crit = {
        'NPCR (bit 0) >= Wu critical value': (k.npcr_b0 >= k.npcr_crit).mean(),
        'UACI (bit 0) inside Wu interval': ((k.uaci_b0 >= k.uaci_lo) & (k.uaci_b0 <= k.uaci_hi)).mean(),
        'global entropy > 7.99': (k.entropy > 7.99).mean(),
        'local entropy inside calibrated 95% interval': k.local_entropy.dropna().between(LE['lo_2_5'], LE['hi_97_5']).mean(),
        'chi-square p > 0.05': (k.chi2_p > 0.05).mean(),
        'max |adjacent correlation| < 0.01': (k[['corr_h', 'corr_v', 'corr_d']].abs().max(axis=1) < 0.01).mean(),
        'key sensitivity NPCR >= 99%': (k.keysens_npcr_min >= 99).mean(),
    }
    for nm, rate in crit.items():
        res.append(dict(pipeline='KEYLESS', fault='F5', **frame.c5_control(lambda v: v >= 0.5, float(rate), nm)))
    # C5 for the channel test: the pooled one-way design on a positive control (MESSIDOR + 80% CT)
    ex = json.load(open(OUT + 'exp1_extra_results.json'))
    d80 = [x for x in ex['dilution'] if x['grey_share'] == 0.8 and x['metric'] == 'entropy'][0]
    res.append(dict(pipeline='pooled one-way ANOVA', fault='F5', check='C5', flag=bool(d80['oneway_sig_rate'] < 0.8),
                    statistic=d80['oneway_sig_rate'], threshold='positive control must be detected (power >= 0.8)',
                    detail=f"detects the known MESSIDOR channel effect in {100*d80['oneway_sig_rate']:.1f}% of 80%-greyscale mixes "
                           f"(repeated-measures design: {100*d80['rm_sig_rate']:.1f}%)"))
    out = pd.DataFrame(res)
    out.to_csv(OUT + 'exp4_framework.csv', index=False)
    print(out[['pipeline', 'fault', 'check', 'flag', 'detail']].to_string())


if __name__ == '__main__':
    main()
