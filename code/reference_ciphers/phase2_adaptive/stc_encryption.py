"""
STC (Sine-Tent-Cosine) Encryption for Green Channel
=====================================================

Hybrid chaotic map combining:
- Sine map for oscillatory behavior
- Tent map for linear complexity
- Cosine map for nonlinear compression

Best suited for Green channel due to high luminance
sensitivity and intensity-dominant data in medical images.
"""

import numpy as np
from typing import Tuple


class STCEncryption:
    """
    Sine-Tent-Cosine hybrid map encryption for Green channel.

    Cascades three chaotic maps to produce highly random sequences
    with both linear and nonlinear characteristics.
    """

    def __init__(self, s0: float = 0.1, r1: float = 0.99,
                 r2: float = 0.99, mu: float = 0.5):
        """
        Initialize STC encryption.

        Args:
            s0: Initial seed value (0 < s0 < 1)
            r1: Sine map parameter (0 < r1 <= 1)
            r2: Cosine map parameter (0 < r2 <= 1)
            mu: Tent map threshold (0 < mu < 1)
        """
        if not (0 < s0 < 1):
            s0 = 0.1
        if not (0 < r1 <= 1):
            r1 = 0.99
        if not (0 < r2 <= 1):
            r2 = 0.99
        if not (0 < mu < 1):
            mu = 0.5

        self.s0 = s0
        self.r1 = r1
        self.r2 = r2
        self.mu = mu

    def _sine_map(self, x: float) -> float:
        """
        Sine map: x1 = r1 * sin(pi * x)

        Introduces oscillatory behavior.
        """
        return self.r1 * np.sin(np.pi * x)

    def _tent_map(self, x: float) -> float:
        """
        Tent map:
        x2 = x1/mu        if x1 < mu
        x2 = (1-x1)/(1-mu) if x1 >= mu

        Ensures better distribution and linear complexity.
        """
        if x < self.mu:
            return x / self.mu
        else:
            return (1 - x) / (1 - self.mu)

    def _cosine_map(self, x: float) -> float:
        """
        Cosine map: x3 = r2 * cos(pi * x2)

        Introduces nonlinear compression and final randomness.
        """
        result = self.r2 * np.cos(np.pi * x)
        # Normalize to [0, 1]
        return (result + self.r2) / (2 * self.r2)

    def _stc_iteration(self, x: float) -> float:
        """
        Complete STC iteration: Sine -> Tent -> Cosine

        Args:
            x: Input value (0 < x < 1)

        Returns:
            Output value after STC transformation
        """
        # Sine map: produces values in [0, r1]
        x1 = self.r1 * np.sin(np.pi * x)
        x1 = np.clip(x1, 1e-10, 1 - 1e-10)

        # Tent map: maps [0, 1] to [0, 1]
        if x1 < self.mu:
            x2 = x1 / self.mu
        else:
            x2 = (1 - x1) / (1 - self.mu)
        x2 = np.clip(x2, 1e-10, 1 - 1e-10)

        # Improved cosine-based chaotic map
        # Use sine-cosine combination for better chaos
        x3 = self.r2 * np.abs(np.sin(np.pi * x2) * np.cos(np.pi * x1))

        # Add nonlinear mixing to prevent convergence
        x3 = x3 + (1 - self.r2) * (4 * x2 * (1 - x2))
        x3 = np.clip(x3, 1e-10, 1 - 1e-10)

        return x3

    def generate_chaotic_sequence(self, length: int, skip: int = 100) -> np.ndarray:
        """
        Generate chaotic sequence using STC map.

        Args:
            length: Desired sequence length
            skip: Transient iterations to skip

        Returns:
            Chaotic sequence
        """
        sequence = np.zeros(length + skip)
        x = self.s0

        for i in range(length + skip):
            x = self._stc_iteration(x)
            sequence[i] = x

        return sequence[skip:]

    def encrypt_channel(self, channel: np.ndarray) -> np.ndarray:
        """
        Encrypt Green channel using STC-based permutation and diffusion.

        Args:
            channel: 2D array (Green channel)

        Returns:
            Encrypted channel
        """
        M, N = channel.shape
        total_pixels = M * N

        # Generate chaotic sequence
        chaotic_seq = self.generate_chaotic_sequence(total_pixels)

        # Step 1: Permutation based on sorted chaotic indices
        perm_indices = np.argsort(chaotic_seq)
        flat_channel = channel.flatten()
        permuted = flat_channel[perm_indices]

        # Step 2: Diffusion
        # Convert chaotic values to key bytes
        key_seq = (chaotic_seq * 256).astype(np.uint8)

        # XOR diffusion with feedback
        diffused = np.zeros(total_pixels, dtype=np.uint8)
        diffused[0] = permuted[0] ^ key_seq[0]

        for i in range(1, total_pixels):
            # Double diffusion: XOR with key and previous ciphertext
            diffused[i] = permuted[i] ^ key_seq[i] ^ diffused[i - 1]

        # Step 3: Additional nonlinear transformation
        # Second round of STC-based value modification
        chaotic_seq2 = self.generate_chaotic_sequence(total_pixels, skip=200)
        key_seq2 = (chaotic_seq2 * 256).astype(np.uint8)

        final = diffused ^ key_seq2

        return final.reshape(M, N)

    def decrypt_channel(self, encrypted: np.ndarray) -> np.ndarray:
        """
        Decrypt Green channel.

        Args:
            encrypted: Encrypted 2D array

        Returns:
            Decrypted channel
        """
        M, N = encrypted.shape
        total_pixels = M * N

        # Generate same chaotic sequences
        chaotic_seq = self.generate_chaotic_sequence(total_pixels)
        chaotic_seq2 = self.generate_chaotic_sequence(total_pixels, skip=200)

        key_seq = (chaotic_seq * 256).astype(np.uint8)
        key_seq2 = (chaotic_seq2 * 256).astype(np.uint8)

        # Step 1: Reverse second XOR
        flat_encrypted = encrypted.flatten()
        after_second = flat_encrypted ^ key_seq2

        # Step 2: Reverse diffusion
        undiffused = np.zeros(total_pixels, dtype=np.uint8)

        for i in range(total_pixels - 1, 0, -1):
            undiffused[i] = after_second[i] ^ key_seq[i] ^ after_second[i - 1]
        undiffused[0] = after_second[0] ^ key_seq[0]

        # Step 3: Reverse permutation
        perm_indices = np.argsort(chaotic_seq)
        inv_perm = np.zeros(total_pixels, dtype=np.int64)
        inv_perm[perm_indices] = np.arange(total_pixels)

        decrypted = undiffused[inv_perm]

        return decrypted.reshape(M, N)


def test_stc_encryption():
    """Test STC encryption implementation."""
    print("Testing STC Encryption (Green Channel)...")
    print("=" * 50)

    # Create encryptor
    stc = STCEncryption(s0=0.1, r1=0.99, r2=0.99, mu=0.5)

    # Test chaotic sequence
    seq = stc.generate_chaotic_sequence(100)
    print(f"\nChaotic sequence stats:")
    print(f"  Range: [{seq.min():.4f}, {seq.max():.4f}]")
    print(f"  Mean: {seq.mean():.4f}")
    print(f"  Std: {seq.std():.4f}")

    # Test encryption/decryption
    test_channel = np.random.randint(0, 256, (64, 64), dtype=np.uint8)

    encrypted = stc.encrypt_channel(test_channel)
    decrypted = stc.decrypt_channel(encrypted)

    # Verify lossless
    lossless = np.array_equal(test_channel, decrypted)
    print(f"\nEncryption/Decryption:")
    print(f"  Lossless: {'PASS' if lossless else 'FAIL'}")

    # Check pixel change
    pixel_change = np.sum(test_channel != encrypted) / test_channel.size * 100
    print(f"  Pixel change: {pixel_change:.2f}%")

    # Check histogram change
    orig_hist = np.histogram(test_channel, bins=256, range=(0, 256))[0]
    enc_hist = np.histogram(encrypted, bins=256, range=(0, 256))[0]
    hist_corr = np.corrcoef(orig_hist, enc_hist)[0, 1]
    print(f"  Histogram correlation: {hist_corr:.4f} (lower is better)")

    print("\nSTC encryption test completed!")


if __name__ == "__main__":
    test_stc_encryption()
