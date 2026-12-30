"""Corrected copy of implementation/phase3_validation/nist_sp800_22.py (FFT threshold typo fixed; no silent m override in Serial)."""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

"""
NIST SP 800-22 Statistical Test Suite (publishable subset)
==========================================================

Implements 8 of the 15 NIST SP 800-22 tests most cited in chaos-cipher
Scopus literature. A bitstream is "random" w.r.t. a given test if its
p-value > 0.01 (test-suite default significance level).

Tests implemented:
    1. Frequency (Monobit)        — Section 2.1
    2. Block Frequency             — Section 2.2 (block size M = 128 default)
    3. Runs                        — Section 2.3
    4. Longest Run of Ones         — Section 2.4 (M = 128 default)
    5. FFT (Spectral)              — Section 2.6
    6. Cumulative Sums (forward)   — Section 2.13
    7. Approximate Entropy         — Section 2.12 (m = 10 default)
    8. Serial                      — Section 2.11 (m = 16 default)

Reference: Rukhin et al., "A Statistical Test Suite for Random and
Pseudorandom Number Generators for Cryptographic Applications," NIST
SP 800-22 Rev 1a (2010).

The test outputs are p-values in [0, 1]. A p-value > 0.01 means the
null (sequence is random) is not rejected.

Usage
-----
    from phase3_validation.nist_sp800_22 import nist_battery
    bits = np.unpackbits(np.frombuffer(ciphertext_bytes, dtype=np.uint8))
    report = nist_battery(bits)
    print_report(report)
"""

import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.special import erfc, gammaincc


_SIGNIFICANCE_LEVEL = 0.01


# ----------------------------------------------------------------------
# 2.1 Frequency (Monobit) Test
# ----------------------------------------------------------------------
def frequency_test(bits: np.ndarray) -> float:
    """
    p-value > 0.01 ⇒ proportion of 0s and 1s is close to 50/50.
    """
    n = len(bits)
    s = np.sum(2 * bits.astype(np.int64) - 1)  # +1 for 1, -1 for 0
    s_obs = abs(s) / math.sqrt(n)
    p = erfc(s_obs / math.sqrt(2))
    return float(p)


# ----------------------------------------------------------------------
# 2.2 Block Frequency Test
# ----------------------------------------------------------------------
def block_frequency_test(bits: np.ndarray, M: int = 128) -> float:
    """
    Splits stream into N = n // M blocks of M bits; tests whether the
    proportion of 1s within each block is ≈ 0.5.
    """
    n = len(bits)
    N = n // M
    if N == 0:
        return 0.0
    blocks = bits[: N * M].reshape(N, M)
    pi = blocks.mean(axis=1)
    chi2 = 4.0 * M * np.sum((pi - 0.5) ** 2)
    p = float(gammaincc(N / 2.0, chi2 / 2.0))
    return p


# ----------------------------------------------------------------------
# 2.3 Runs Test
# ----------------------------------------------------------------------
def runs_test(bits: np.ndarray) -> float:
    """
    Tests total number of runs (uninterrupted maximal sequences of
    identical bits). Pre-condition: |π − 0.5| < τ = 2/√n; otherwise
    test does not apply and p = 0.
    """
    n = len(bits)
    pi = bits.mean()
    tau = 2.0 / math.sqrt(n)
    if abs(pi - 0.5) >= tau:
        return 0.0
    # V_n(obs) = 1 + Σ r(k) where r(k) = 0 if bits[k] == bits[k+1] else 1
    transitions = np.sum(bits[:-1] != bits[1:])
    V = transitions + 1
    numer = abs(V - 2.0 * n * pi * (1.0 - pi))
    denom = 2.0 * math.sqrt(2.0 * n) * pi * (1.0 - pi)
    p = erfc(numer / denom)
    return float(p)


# ----------------------------------------------------------------------
# 2.4 Longest Run of Ones in a Block
# ----------------------------------------------------------------------
def _longest_run_in_block(block: np.ndarray) -> int:
    """Length of the longest run of 1s in a single block."""
    longest = 0
    cur = 0
    for b in block:
        if b == 1:
            cur += 1
            if cur > longest:
                longest = cur
        else:
            cur = 0
    return longest


def longest_run_test(bits: np.ndarray) -> float:
    """
    NIST table-driven selection of M and K based on n.
    For 750 <= n < 6272:    M=8,   K=3
    For 6272 <= n < 750000: M=128, K=5
    For n >= 750000:        M=10000, K=6
    """
    n = len(bits)
    if n < 128:
        return 0.0

    if n < 6272:
        M = 8
        K = 3
        V_intervals = [1, 2, 3, 4]               # ≤1, 2, 3, ≥4
        pi = [0.21484375, 0.3671875, 0.23046875, 0.1875]
    elif n < 750_000:
        M = 128
        K = 5
        V_intervals = [4, 5, 6, 7, 8, 9]         # ≤4, 5, 6, 7, 8, ≥9
        pi = [0.1174035788, 0.242955959, 0.249363483,
              0.17517706, 0.102701071, 0.112398847]
    else:
        M = 10_000
        K = 6
        V_intervals = [10, 11, 12, 13, 14, 15, 16]
        pi = [0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727]

    N = n // M
    if N == 0:
        return 0.0

    blocks = bits[: N * M].reshape(N, M)
    nu = np.zeros(K + 1, dtype=np.int64)

    for blk in blocks:
        L = _longest_run_in_block(blk)
        # Bucket L into V_intervals
        if L <= V_intervals[0]:
            nu[0] += 1
        elif L >= V_intervals[-1]:
            nu[-1] += 1
        else:
            for i in range(1, K):
                if L == V_intervals[i]:
                    nu[i] += 1
                    break

    chi2 = 0.0
    for i in range(K + 1):
        expected = N * pi[i]
        chi2 += (nu[i] - expected) ** 2 / expected

    p = float(gammaincc(K / 2.0, chi2 / 2.0))
    return p


# ----------------------------------------------------------------------
# 2.6 FFT (Spectral) Test
# ----------------------------------------------------------------------
def fft_test(bits: np.ndarray) -> float:
    """
    Detects periodic features (non-randomness) in the bit stream by
    examining the magnitude of the DFT.
    """
    n = len(bits)
    X = 2 * bits.astype(np.float64) - 1
    S = np.fft.fft(X)
    modulus = np.abs(S[: n // 2])
    T = math.sqrt(math.log(1 / 0.05) * n)  # SP 800-22 Rev1a 2.6.4(3); original copy had 2.996732
    N0 = 0.95 * n / 2.0
    N1 = np.sum(modulus < T)
    d = (N1 - N0) / math.sqrt(n * 0.95 * 0.05 / 4.0)
    p = erfc(abs(d) / math.sqrt(2))
    return float(p)


# ----------------------------------------------------------------------
# 2.13 Cumulative Sums Test (forward direction)
# ----------------------------------------------------------------------
def cumulative_sums_test(bits: np.ndarray, mode: str = "forward") -> float:
    """
    Tests whether the maximum absolute value of the partial sums
    (random walk) deviates from expectation.
    """
    n = len(bits)
    X = 2 * bits.astype(np.int64) - 1
    if mode == "backward":
        X = X[::-1]
    S = np.cumsum(X)
    z = int(np.max(np.abs(S)))

    def _term(k):
        a = (4 * k + 1) * z / math.sqrt(n)
        b = (4 * k - 1) * z / math.sqrt(n)
        c = (4 * k + 3) * z / math.sqrt(n)
        from scipy.stats import norm
        return norm.cdf(a) - norm.cdf(b) - (norm.cdf(c) - norm.cdf(a))

    k_lo = int((-n / z + 1) // 4) if z > 0 else 0
    k_hi = int((n / z - 1) // 4) + 1 if z > 0 else 0
    k_lo2 = int((-n / z - 3) // 4) if z > 0 else 0

    sum1 = 0.0
    for k in range(k_lo, k_hi + 1):
        from scipy.stats import norm
        a = (4 * k + 1) * z / math.sqrt(n)
        b = (4 * k - 1) * z / math.sqrt(n)
        sum1 += norm.cdf(a) - norm.cdf(b)
    sum2 = 0.0
    for k in range(k_lo2, k_hi + 1):
        from scipy.stats import norm
        c = (4 * k + 3) * z / math.sqrt(n)
        a = (4 * k + 1) * z / math.sqrt(n)
        sum2 += norm.cdf(c) - norm.cdf(a)
    p = 1.0 - sum1 + sum2
    return float(max(0.0, min(1.0, p)))


# ----------------------------------------------------------------------
# 2.12 Approximate Entropy Test
# ----------------------------------------------------------------------
def approximate_entropy_test(bits: np.ndarray, m: int = 10) -> float:
    """
    Compares frequency of overlapping m-bit blocks vs (m+1)-bit blocks.
    """
    n = len(bits)
    # (original copy silently lowered m for short inputs; removed)

    def _phi(block_size: int) -> float:
        # Augment with wrap-around (NIST spec)
        aug = np.concatenate([bits, bits[: block_size - 1]])
        # Convert blocks to integers
        powers = 1 << np.arange(block_size - 1, -1, -1)
        ints = np.zeros(n, dtype=np.int64)
        for i in range(block_size):
            ints += aug[i : i + n].astype(np.int64) * int(powers[i])
        counts = np.bincount(ints, minlength=1 << block_size)
        Ci = counts / n
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(Ci > 0, Ci * np.log(Ci), 0.0)
        return float(terms.sum())

    phi_m = _phi(m)
    phi_m1 = _phi(m + 1)
    ap_en = phi_m - phi_m1
    chi2 = 2.0 * n * (math.log(2.0) - ap_en)
    p = float(gammaincc(2 ** (m - 1), chi2 / 2.0))
    return p


# ----------------------------------------------------------------------
# 2.11 Serial Test
# ----------------------------------------------------------------------
def serial_test(bits: np.ndarray, m: int = 16) -> Tuple[float, float]:
    """
    Tests uniformity of all m-bit overlapping patterns.
    Returns (p_value_1, p_value_2) — both must exceed 0.01 to pass.
    """
    n = len(bits)
    # (original copy silently lowered m for short inputs; removed so the requested m is always used)

    def _psi_sq(block_size: int) -> float:
        if block_size <= 0:
            return 0.0
        aug = np.concatenate([bits, bits[: block_size - 1]])
        powers = 1 << np.arange(block_size - 1, -1, -1)
        ints = np.zeros(n, dtype=np.int64)
        for i in range(block_size):
            ints += aug[i : i + n].astype(np.int64) * int(powers[i])
        counts = np.bincount(ints, minlength=1 << block_size)
        return float((1 << block_size) / n * np.sum(counts ** 2) - n)

    psi_m = _psi_sq(m)
    psi_m1 = _psi_sq(m - 1)
    psi_m2 = _psi_sq(m - 2)

    delta1 = psi_m - psi_m1
    delta2 = psi_m - 2.0 * psi_m1 + psi_m2

    p1 = float(gammaincc(2 ** (m - 2), delta1 / 2.0))
    p2 = float(gammaincc(2 ** (m - 3), delta2 / 2.0))
    return p1, p2


# ----------------------------------------------------------------------
# Battery driver
# ----------------------------------------------------------------------
def nist_battery(bits: np.ndarray, *, M_blockfreq: int = 128,
                 m_apen: int = 10, m_serial: int = 16) -> Dict[str, Dict[str, float]]:
    """
    Run the full NIST SP 800-22 publishable subset on `bits`.

    Args:
        bits: 1-D numpy array of {0, 1} values (uint8/int)
        M_blockfreq: block size for block-frequency test
        m_apen: pattern length for approximate-entropy test
        m_serial: pattern length for serial test

    Returns:
        dict[test_name] = {"p_value": float, "passed": bool} ; for the
        serial test, two p-values are reported.
    """
    bits = np.asarray(bits, dtype=np.uint8).flatten()
    assert set(np.unique(bits)).issubset({0, 1}), "Input must be a bit array"

    report: Dict[str, Dict[str, float]] = {}

    p = frequency_test(bits)
    report["Frequency (Monobit)"] = {"p_value": p, "passed": p > _SIGNIFICANCE_LEVEL}

    p = block_frequency_test(bits, M=M_blockfreq)
    report["Block Frequency"] = {"p_value": p, "passed": p > _SIGNIFICANCE_LEVEL}

    p = runs_test(bits)
    report["Runs"] = {"p_value": p, "passed": p > _SIGNIFICANCE_LEVEL}

    p = longest_run_test(bits)
    report["Longest Run of Ones"] = {"p_value": p, "passed": p > _SIGNIFICANCE_LEVEL}

    p = fft_test(bits)
    report["FFT (Spectral)"] = {"p_value": p, "passed": p > _SIGNIFICANCE_LEVEL}

    p = cumulative_sums_test(bits, mode="forward")
    report["Cumulative Sums (Forward)"] = {"p_value": p, "passed": p > _SIGNIFICANCE_LEVEL}

    p = cumulative_sums_test(bits, mode="backward")
    report["Cumulative Sums (Backward)"] = {"p_value": p, "passed": p > _SIGNIFICANCE_LEVEL}

    p = approximate_entropy_test(bits, m=m_apen)
    report["Approximate Entropy"] = {"p_value": p, "passed": p > _SIGNIFICANCE_LEVEL}

    p1, p2 = serial_test(bits, m=m_serial)
    report["Serial (1)"] = {"p_value": p1, "passed": p1 > _SIGNIFICANCE_LEVEL}
    report["Serial (2)"] = {"p_value": p2, "passed": p2 > _SIGNIFICANCE_LEVEL}

    return report


def print_report(report: Dict[str, Dict[str, float]]) -> None:
    """Pretty-print the test battery report."""
    print("=" * 64)
    print(f"{'Test':<32}{'p-value':>16}{'Verdict':>14}")
    print("-" * 64)
    n_pass = 0
    for name, res in report.items():
        verdict = "PASS" if res["passed"] else "FAIL"
        print(f"{name:<32}{res['p_value']:>16.6f}{verdict:>14}")
        if res["passed"]:
            n_pass += 1
    print("-" * 64)
    print(f"{'OVERALL':<32}{'':>16}{f'{n_pass}/{len(report)} PASS':>14}")
    print("=" * 64)


def ciphertext_to_bits(ciphertext_bytes: bytes) -> np.ndarray:
    """Helper: bytes -> uint8 bit array, MSB first."""
    arr = np.frombuffer(ciphertext_bytes, dtype=np.uint8)
    return np.unpackbits(arr)


# ----------------------------------------------------------------------
# Self-test
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # Verify against a CSPRNG: all tests should pass
    print("Self-test on 1 MiB of os.urandom() ...")
    import os
    bits = ciphertext_to_bits(os.urandom(1 << 20))
    report = nist_battery(bits)
    print_report(report)

    # Verify against a biased stream: frequency should fail
    print("\nSanity check on a 60/40-biased stream (should FAIL frequency)...")
    biased = np.random.rand(1 << 18) < 0.6
    report = nist_battery(biased.astype(np.uint8))
    print_report(report)
