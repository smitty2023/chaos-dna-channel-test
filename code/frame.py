"""
frame.py - the five-check reproducibility framework, operationalised.

Each check takes explicit inputs, applies a fixed procedure and threshold, and returns
{'check', 'flag' (True = problem found), 'statistic', 'threshold', 'detail'}.

C1  degenerate-dispersion check     per-image metric values vs the dispersion implied by theory
C2  re-execution check              stored summary vs a fresh run of the same cell from source
C3  differential-coverage check     all 8 bit-planes x several positions, plus the bit-dependency
                                    (T-function) index
C4  key-space check                 single-bit key sensitivity over every key bit + a birthday
                                    collision search over random keys
C5  control-calibration check       every pass/fail criterion is also applied to a negative
                                    control; a criterion the control passes cannot support the claim
"""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import numpy as np
from scipy import stats


# ------------------------------------------------------------------ helpers
def npcr_theory(nbytes, F=255):
    p = F / (F + 1)
    return 100 * p, 100 * np.sqrt(p * (1 - p) / nbytes)


def wu_npcr_crit(nbytes, alpha=0.05, F=255.0):
    return 100 * (F - stats.norm.ppf(1 - alpha) * np.sqrt(F / nbytes)) / (F + 1)


# ------------------------------------------------------------------ C1
def c1_dispersion(values, nbytes, lo_ratio=0.2, hi_ratio=5.0):
    """values: per-image NPCR (%) from one condition. Flag if the observed SD is below lo_ratio
    or above hi_ratio times the SD expected for an ideal cipher at this image size
    (SD = 0 is the constant-substitution signature; a large SD means non-uniform diffusion)."""
    v = np.asarray(values, float)
    sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    _, sd_th = npcr_theory(nbytes)
    ratio = sd / sd_th
    return dict(check='C1', flag=bool(ratio < lo_ratio or ratio > hi_ratio), statistic=ratio,
                threshold=f'[{lo_ratio}, {hi_ratio}] x theoretical SD',
                detail=f'observed SD {sd:.4f} vs theoretical {sd_th:.4f} (n={len(v)})')


# ------------------------------------------------------------------ C2
def c2_reexecution(stored, rerun, rel_tol=0.01):
    """stored, rerun: dicts metric -> value for the same cell. Flag if any relative difference
    exceeds rel_tol."""
    worst, which = 0.0, None
    for k in stored:
        d = abs(stored[k] - rerun[k]) / max(abs(rerun[k]), 1e-9)
        if d > worst:
            worst, which = d, k
    return dict(check='C2', flag=bool(worst > rel_tol), statistic=worst, threshold=f'relative diff <= {rel_tol}',
                detail=f'largest drift in {which}')


# ------------------------------------------------------------------ C3
def c3_coverage(npcr_by_plane, dep_matrix, nbytes, alpha=0.05, drop=0.10):
    """npcr_by_plane: array (images, 8) of NPCR for a flip of bit b; dep_matrix: (8, 8) mean change
    rate of output bit ob after flipping input bit b. Each plane's pass rate (share of images at or
    above Wu's critical value) is compared with the bit-0 rate; the check flags if any plane falls
    more than `drop` below bit 0, or if the cipher is close to a T-function (mean change rate of
    output bits BELOW the flipped bit < 0.4; 0.5 for full mixing, 0 for a T-function).
    Planes are compared one at a time: the minimum over eight planes would fail an ideal cipher
    on about 1 - 0.95^8 = 34% of images."""
    crit = wu_npcr_crit(nbytes, alpha)
    A = np.asarray(npcr_by_plane, float)
    rates = (A >= crit).mean(axis=0)
    b0 = float(rates[0]); worst_plane = int(np.argmin(rates)); worst = float(rates[worst_plane])
    D = np.asarray(dep_matrix, float)
    lower = [D[b, ob] for b in range(8) for ob in range(b)]
    tindex = float(np.mean(lower))
    flag = bool((b0 - worst) > drop or tindex < 0.4)
    return dict(check='C3', flag=flag, statistic=tindex, threshold=f'every plane pass rate within {drop:.2f} of bit 0; '
                'downward bit dependency >= 0.4', detail=f'bit-0 pass {b0:.2f}, worst plane {worst_plane} pass {worst:.2f}, '
                f'downward dependency {tindex:.3f}')


# ------------------------------------------------------------------ C4
def c4_keyspace(encrypt_with_key, img, key_bits=512, n_random=400, rng=None, sens_floor=None, confirm=None):
    """encrypt_with_key(key_bytes) -> ciphertext. (a) flips every key bit once and records the
    NPCR between the two ciphertexts; (b) encrypts img under n_random random keys and counts
    identical ciphertexts. Flags any key bit whose NPCR falls below the exact binomial critical
    value at the Bonferroni level 0.05/key_bits (family-wise 5% over all flips) and fails again
    on a second image when `confirm` is given, or any collision."""
    rng = rng or np.random.default_rng(0)
    base = rng.bytes(key_bits // 8)
    c0 = encrypt_with_key(base)
    # exact threshold: for an ideal cipher the number of unchanged bytes is Binomial(n, 1/256);
    # Wu's normal approximation understates this skewed left tail on small images
    if sens_floor is None:
        k = stats.binom.isf(0.05 / key_bits, c0.size, 1 / 256)
        crit = 100 * (1 - (k + 1) / c0.size)
    else:
        crit = sens_floor
    weak = []
    for kb in range(key_bits):
        k = bytearray(base); k[kb // 8] ^= 1 << (kb % 8)
        n = 100 * float(np.mean(encrypt_with_key(bytes(k)) != c0))
        if n < crit:
            # confirmation stage: a flagged bit is re-tested on a second image (confirm(key) -> ciphertext)
            if confirm is not None:
                n2 = 100 * float(np.mean(confirm(bytes(k)) != confirm(base)))
                if n2 >= crit:
                    continue
            weak.append(kb)
    seen = {}
    coll = 0
    for _ in range(n_random):
        h = hash(encrypt_with_key(rng.bytes(key_bits // 8)).tobytes())
        coll += h in seen; seen[h] = 1
    # with n keys and c collisions, a uniform key space has about n^2 / (2c) elements
    est = (n_random ** 2 / (2 * coll)) if coll else None
    return dict(check='C4', flag=bool(weak or coll), statistic=len(weak) + coll,
                threshold='no insensitive key bit; no collision among random keys',
                detail=f'{len(weak)} insensitive key bits; {coll} collisions in {n_random} keys'
                       + (f' (effective key space ~2^{np.log2(est):.1f})' if est else ''))


# ------------------------------------------------------------------ C5
def c5_control(criterion, control_value, name):
    """criterion: callable value -> bool (True = 'passes'). Flags the criterion as
    non-discriminating when the negative control passes it."""
    passed = bool(criterion(control_value))
    return dict(check='C5', flag=passed, statistic=control_value, threshold='negative control must fail',
                detail=f'{name}: negative control {"PASSES" if passed else "fails"}')
