"""
Security Metrics for Image Encryption Evaluation
==================================================

Implements comprehensive security metrics:
- Entropy analysis
- Correlation analysis (H/V/D)
- NPCR and UACI (differential attack resistance)
- Chi-square test
- MSE and PSNR
- Key sensitivity analysis
"""

import numpy as np
from scipy import stats
from typing import Dict, Tuple, List, Optional
import warnings


class SecurityMetrics:
    """
    Comprehensive security metrics calculator for encrypted images.
    """

    @staticmethod
    def entropy(image: np.ndarray) -> float:
        """
        Calculate Shannon entropy of image.

        H(X) = -Σ p(x_i) * log₂(p(x_i))

        Ideal value for 8-bit image: 8.0 bits/pixel

        Args:
            image: 2D array (single channel) or 3D array (RGB)

        Returns:
            Entropy value in bits/pixel
        """
        if len(image.shape) == 3:
            # Calculate average entropy across channels
            entropies = [SecurityMetrics.entropy(image[:, :, i]) for i in range(3)]
            return np.mean(entropies)

        # Flatten and compute histogram
        flat = image.flatten().astype(np.uint8)
        histogram, _ = np.histogram(flat, bins=256, range=(0, 256))

        # Normalize to probability distribution
        prob = histogram / histogram.sum()

        # Remove zeros to avoid log(0)
        prob = prob[prob > 0]

        # Shannon entropy
        entropy = -np.sum(prob * np.log2(prob))

        return entropy

    @staticmethod
    def entropy_per_channel(image: np.ndarray) -> Dict[str, float]:
        """
        Calculate entropy for each RGB channel.

        Args:
            image: RGB image (H, W, 3)

        Returns:
            Dictionary with R, G, B, and average entropy
        """
        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError("Expected RGB image (H, W, 3)")

        entropy_r = SecurityMetrics.entropy(image[:, :, 0])
        entropy_g = SecurityMetrics.entropy(image[:, :, 1])
        entropy_b = SecurityMetrics.entropy(image[:, :, 2])

        return {
            'R': entropy_r,
            'G': entropy_g,
            'B': entropy_b,
            'average': (entropy_r + entropy_g + entropy_b) / 3
        }

    @staticmethod
    def correlation_coefficient(image: np.ndarray, direction: str = 'horizontal',
                                 num_samples: int = 10000) -> float:
        """
        Calculate correlation coefficient between adjacent pixels.

        Args:
            image: 2D array (single channel)
            direction: 'horizontal', 'vertical', or 'diagonal'
            num_samples: Number of random pixel pairs to sample

        Returns:
            Correlation coefficient [-1, 1]
        """
        if len(image.shape) == 3:
            # Average across channels
            corrs = [SecurityMetrics.correlation_coefficient(image[:, :, i], direction, num_samples)
                     for i in range(3)]
            return np.mean(corrs)

        M, N = image.shape
        flat = image.flatten().astype(np.float64)

        # Generate random indices
        if direction == 'horizontal':
            max_idx = M * N - 1
            idx1 = np.random.randint(0, max_idx, num_samples)
            # Ensure we don't cross row boundaries
            valid = (idx1 % N) < (N - 1)
            idx1 = idx1[valid]
            idx2 = idx1 + 1
        elif direction == 'vertical':
            max_idx = M * N - N
            idx1 = np.random.randint(0, max_idx, num_samples)
            idx2 = idx1 + N
        elif direction == 'diagonal':
            max_idx = M * N - N - 1
            idx1 = np.random.randint(0, max_idx, num_samples)
            # Ensure we don't cross row boundaries
            valid = (idx1 % N) < (N - 1)
            idx1 = idx1[valid]
            idx2 = idx1 + N + 1
        else:
            raise ValueError(f"Unknown direction: {direction}")

        # Extract pixel pairs
        x = flat[idx1]
        y = flat[idx2]

        # Calculate correlation coefficient
        if len(x) == 0:
            return 0.0

        # Pearson correlation
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            corr = np.corrcoef(x, y)[0, 1]

        if np.isnan(corr):
            return 0.0

        return corr

    @staticmethod
    def correlation_all_directions(image: np.ndarray, num_samples: int = 10000) -> Dict[str, float]:
        """
        Calculate correlation in all three directions.

        Args:
            image: 2D or 3D array
            num_samples: Number of samples per direction

        Returns:
            Dictionary with H, V, D correlations
        """
        return {
            'horizontal': SecurityMetrics.correlation_coefficient(image, 'horizontal', num_samples),
            'vertical': SecurityMetrics.correlation_coefficient(image, 'vertical', num_samples),
            'diagonal': SecurityMetrics.correlation_coefficient(image, 'diagonal', num_samples)
        }

    @staticmethod
    def correlation_per_channel(image: np.ndarray, num_samples: int = 10000) -> Dict[str, Dict[str, float]]:
        """
        Calculate correlation for each channel in all directions.

        Args:
            image: RGB image (H, W, 3)
            num_samples: Number of samples

        Returns:
            Nested dictionary with channel and direction correlations
        """
        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError("Expected RGB image (H, W, 3)")

        results = {}
        for i, channel in enumerate(['R', 'G', 'B']):
            results[channel] = SecurityMetrics.correlation_all_directions(
                image[:, :, i], num_samples
            )

        return results

    @staticmethod
    def npcr(original: np.ndarray, encrypted1: np.ndarray, encrypted2: np.ndarray) -> float:
        """
        Calculate Number of Pixels Change Rate (NPCR).

        NPCR = (Σ D(i,j)) / (M×N) × 100%
        where D(i,j) = 1 if C1(i,j) ≠ C2(i,j), else 0

        Ideal: NPCR > 99.6094%

        Args:
            original: Original image (not used in calculation but for reference)
            encrypted1: First encrypted image
            encrypted2: Second encrypted image (from 1-bit changed original)

        Returns:
            NPCR percentage
        """
        if encrypted1.shape != encrypted2.shape:
            raise ValueError("Encrypted images must have same shape")

        diff = (encrypted1 != encrypted2).astype(np.float64)
        npcr_value = (np.sum(diff) / diff.size) * 100

        return npcr_value

    @staticmethod
    def uaci(encrypted1: np.ndarray, encrypted2: np.ndarray) -> float:
        """
        Calculate Unified Average Changing Intensity (UACI).

        UACI = (1/(M×N)) × Σ |C1(i,j) - C2(i,j)| / 255 × 100%

        Ideal: UACI ≈ 33.4635%

        Args:
            encrypted1: First encrypted image
            encrypted2: Second encrypted image

        Returns:
            UACI percentage
        """
        if encrypted1.shape != encrypted2.shape:
            raise ValueError("Encrypted images must have same shape")

        diff = np.abs(encrypted1.astype(np.float64) - encrypted2.astype(np.float64))
        uaci_value = (np.sum(diff) / (diff.size * 255)) * 100

        return uaci_value

    # Fixed nonce used by the measurement-only paths below. Real-deployment
    # encryption MUST use a fresh per-image nonce; we only fix it here so
    # that NPCR/UACI/key-sensitivity measure their intended quantities
    # (plaintext or key sensitivity) and are not dominated by nonce-induced
    # ciphertext difference. Patched 2026-05-12 to handle nonce-aware ciphers.
    _MEASUREMENT_NONCE = b'\x00' * 16

    @staticmethod
    def _supports_nonce(encryptor) -> bool:
        """Return True if encryptor.encrypt_image accepts a `nonce` kwarg."""
        import inspect
        try:
            return 'nonce' in inspect.signature(encryptor.encrypt_image).parameters
        except (TypeError, ValueError):
            return False

    @staticmethod
    def differential_attack_test(encryptor, image: np.ndarray) -> Dict[str, float]:
        """
        Perform differential attack test (NPCR and UACI).

        Changes 1 bit in original image and compares encrypted results.
        For nonce-aware ciphers, both encryptions use a FIXED nonce so the
        measurement isolates plaintext sensitivity (not nonce sensitivity,
        which would trivially give NPCR ≈ 99.6%).

        Args:
            encryptor: Encryption object with encrypt_image method
            image: Original image

        Returns:
            Dictionary with NPCR and UACI values
        """
        nonce_kwarg = ({'nonce': SecurityMetrics._MEASUREMENT_NONCE}
                       if SecurityMetrics._supports_nonce(encryptor) else {})

        # Encrypt original
        encrypted1 = encryptor.encrypt_image(image, **nonce_kwarg)

        # Create 1-bit modified image
        modified = image.copy()
        # Flip the LSB of one random pixel. XOR is safe under NumPy 2.0 uint8
        # strictness, and a single-bit flip is the canonical differential
        # input for NPCR/UACI measurement.
        i = np.random.randint(0, image.shape[0])
        j = np.random.randint(0, image.shape[1])
        c = np.random.randint(0, 3)
        modified[i, j, c] = modified[i, j, c] ^ np.uint8(1)

        # Encrypt modified
        encrypted2 = encryptor.encrypt_image(modified, **nonce_kwarg)

        return {
            'NPCR': SecurityMetrics.npcr(image, encrypted1, encrypted2),
            'UACI': SecurityMetrics.uaci(encrypted1, encrypted2)
        }

    @staticmethod
    def chi_square_test(image: np.ndarray) -> float:
        """
        Perform chi-square test for histogram uniformity.

        Lower values indicate more uniform distribution.
        Critical value at α=0.05, df=255: 293.25

        Args:
            image: 2D array (single channel)

        Returns:
            Chi-square statistic
        """
        if len(image.shape) == 3:
            # Average across channels
            chi_values = [SecurityMetrics.chi_square_test(image[:, :, i]) for i in range(3)]
            return np.mean(chi_values)

        # Compute histogram
        flat = image.flatten().astype(np.uint8)
        histogram, _ = np.histogram(flat, bins=256, range=(0, 256))

        # Expected frequency (uniform distribution)
        expected = flat.size / 256

        # Chi-square statistic
        chi_square = np.sum((histogram - expected) ** 2 / expected)

        return chi_square

    @staticmethod
    def chi_square_per_channel(image: np.ndarray) -> Dict[str, float]:
        """
        Calculate chi-square for each RGB channel.

        Args:
            image: RGB image (H, W, 3)

        Returns:
            Dictionary with R, G, B chi-square values
        """
        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError("Expected RGB image (H, W, 3)")

        return {
            'R': SecurityMetrics.chi_square_test(image[:, :, 0]),
            'G': SecurityMetrics.chi_square_test(image[:, :, 1]),
            'B': SecurityMetrics.chi_square_test(image[:, :, 2])
        }

    @staticmethod
    def mse(original: np.ndarray, encrypted: np.ndarray) -> float:
        """
        Calculate Mean Squared Error.

        Higher MSE indicates better encryption (more different from original).

        Args:
            original: Original image
            encrypted: Encrypted image

        Returns:
            MSE value
        """
        if original.shape != encrypted.shape:
            raise ValueError("Images must have same shape")

        mse_value = np.mean((original.astype(np.float64) - encrypted.astype(np.float64)) ** 2)
        return mse_value

    @staticmethod
    def psnr(original: np.ndarray, encrypted: np.ndarray) -> float:
        """
        Calculate Peak Signal-to-Noise Ratio.

        Lower PSNR indicates better encryption.

        Args:
            original: Original image
            encrypted: Encrypted image

        Returns:
            PSNR value in dB
        """
        mse_value = SecurityMetrics.mse(original, encrypted)

        if mse_value == 0:
            return float('inf')

        max_pixel = 255.0
        psnr_value = 10 * np.log10((max_pixel ** 2) / mse_value)

        return psnr_value

    @staticmethod
    def key_sensitivity_test(encryptor_class, passphrase: str, image: np.ndarray,
                             delta: float = 1e-14) -> Dict[str, float]:
        """
        Test key sensitivity by making tiny change to key.

        Args:
            encryptor_class: Encryptor class to instantiate
            passphrase: Original passphrase
            image: Test image
            delta: Change to make in passphrase

        Returns:
            Dictionary with pixel difference ratio
        """
        # Encrypt with original key
        enc1 = encryptor_class(passphrase)
        nonce_kwarg = ({'nonce': SecurityMetrics._MEASUREMENT_NONCE}
                       if SecurityMetrics._supports_nonce(enc1) else {})
        encrypted1 = enc1.encrypt_image(image, **nonce_kwarg)

        # Encrypt with slightly different key
        # Change last character
        modified_passphrase = passphrase[:-1] + chr(ord(passphrase[-1]) + 1)
        enc2 = encryptor_class(modified_passphrase)
        encrypted2 = enc2.encrypt_image(image, **nonce_kwarg)

        # Calculate difference
        diff_ratio = np.sum(encrypted1 != encrypted2) / encrypted1.size

        return {
            'pixel_difference_ratio': diff_ratio,
            'percentage': diff_ratio * 100
        }

    @staticmethod
    def comprehensive_analysis(original: np.ndarray, encrypted: np.ndarray,
                               encryptor=None) -> Dict:
        """
        Perform comprehensive security analysis.

        Args:
            original: Original image
            encrypted: Encrypted image
            encryptor: Optional encryptor for differential test

        Returns:
            Dictionary with all security metrics
        """
        results = {
            'entropy': {
                'original': SecurityMetrics.entropy_per_channel(original),
                'encrypted': SecurityMetrics.entropy_per_channel(encrypted)
            },
            'correlation': {
                'original': SecurityMetrics.correlation_per_channel(original),
                'encrypted': SecurityMetrics.correlation_per_channel(encrypted)
            },
            'chi_square': {
                'original': SecurityMetrics.chi_square_per_channel(original),
                'encrypted': SecurityMetrics.chi_square_per_channel(encrypted)
            },
            'mse': SecurityMetrics.mse(original, encrypted),
            'psnr': SecurityMetrics.psnr(original, encrypted)
        }

        # Add differential attack test if encryptor provided
        if encryptor is not None:
            results['differential'] = SecurityMetrics.differential_attack_test(encryptor, original)

        return results

    @staticmethod
    def print_analysis(results: Dict):
        """Print formatted analysis results."""
        print("\n" + "=" * 60)
        print("SECURITY ANALYSIS RESULTS")
        print("=" * 60)

        # Entropy
        print("\n--- ENTROPY ANALYSIS ---")
        print("Channel | Original | Encrypted | Ideal: 8.0")
        print("-" * 45)
        for channel in ['R', 'G', 'B']:
            orig = results['entropy']['original'][channel]
            enc = results['entropy']['encrypted'][channel]
            print(f"   {channel}    |  {orig:.4f}  |  {enc:.4f}")
        print(f"  Avg   |  {results['entropy']['original']['average']:.4f}  |  {results['entropy']['encrypted']['average']:.4f}")

        # Correlation
        print("\n--- CORRELATION ANALYSIS ---")
        print("Direction  | Original | Encrypted | Ideal: 0.0")
        print("-" * 50)
        for direction in ['horizontal', 'vertical', 'diagonal']:
            # Average across channels
            orig_vals = [results['correlation']['original'][ch][direction] for ch in ['R', 'G', 'B']]
            enc_vals = [results['correlation']['encrypted'][ch][direction] for ch in ['R', 'G', 'B']]
            print(f"{direction:10} |  {np.mean(orig_vals):.4f}  |  {np.mean(enc_vals):.4f}")

        # Chi-square
        print("\n--- CHI-SQUARE TEST ---")
        print("Channel | Original   | Encrypted  | Critical: 293.25")
        print("-" * 55)
        for channel in ['R', 'G', 'B']:
            orig = results['chi_square']['original'][channel]
            enc = results['chi_square']['encrypted'][channel]
            status = "PASS" if enc < 293.25 else "FAIL"
            print(f"   {channel}    | {orig:10.2f} | {enc:10.2f} | {status}")

        # MSE and PSNR
        print("\n--- ERROR METRICS ---")
        print(f"MSE:  {results['mse']:.2f}")
        print(f"PSNR: {results['psnr']:.2f} dB")

        # Differential attack
        if 'differential' in results:
            print("\n--- DIFFERENTIAL ATTACK TEST ---")
            print(f"NPCR: {results['differential']['NPCR']:.4f}% (Ideal: >99.6094%)")
            print(f"UACI: {results['differential']['UACI']:.4f}% (Ideal: ~33.4635%)")

        print("\n" + "=" * 60)


def test_security_metrics():
    """Test security metrics implementation."""
    print("Testing Security Metrics...")

    # Create test images
    original = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    # Simulate encrypted (random)
    encrypted = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)

    # Test entropy
    print("\nEntropy:")
    entropy_orig = SecurityMetrics.entropy_per_channel(original)
    entropy_enc = SecurityMetrics.entropy_per_channel(encrypted)
    print(f"  Original: {entropy_orig['average']:.4f}")
    print(f"  Encrypted: {entropy_enc['average']:.4f}")

    # Test correlation
    print("\nCorrelation (horizontal):")
    corr_orig = SecurityMetrics.correlation_coefficient(original, 'horizontal')
    corr_enc = SecurityMetrics.correlation_coefficient(encrypted, 'horizontal')
    print(f"  Original: {corr_orig:.4f}")
    print(f"  Encrypted: {corr_enc:.4f}")

    # Test chi-square
    print("\nChi-square:")
    chi_enc = SecurityMetrics.chi_square_test(encrypted)
    print(f"  Encrypted: {chi_enc:.2f} (Critical: 293.25)")

    # Test MSE/PSNR
    print("\nError metrics:")
    mse_val = SecurityMetrics.mse(original, encrypted)
    psnr_val = SecurityMetrics.psnr(original, encrypted)
    print(f"  MSE: {mse_val:.2f}")
    print(f"  PSNR: {psnr_val:.2f} dB")

    print("\nSecurity metrics tests completed!")


if __name__ == "__main__":
    test_security_metrics()
