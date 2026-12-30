"""
CML (Coupled Map Lattice) Encryption for Red Channel
======================================================

Spatiotemporal chaos-based permutation using:
- Logistic map for initial chaotic sequence
- 1D Coupled Map Lattice for spatiotemporal chaos
- Permutation based on chaotic sequence sorting

Best suited for Red channel due to high edge density
in medical images (vascular structures).
"""

import numpy as np
from typing import Tuple


class CMLEncryption:
    """
    Coupled Map Lattice encryption for Red channel.

    Combines logistic map with CML to generate highly chaotic
    permutation sequences with both local and global interactions.
    """

    def __init__(self, x0: float = 0.1, mu: float = 3.99,
                 epsilon: float = 0.3, lattice_size: int = 100,
                 iterations: int = 50):
        """
        Initialize CML encryption.

        Args:
            x0: Initial condition for logistic map
            mu: Bifurcation parameter for logistic map (3.57 < mu <= 4)
            epsilon: Coupling strength for CML (0 < epsilon < 1)
            lattice_size: Size of CML lattice
            iterations: Number of CML iterations
        """
        if not (0 < x0 < 1):
            x0 = 0.1
        if not (3.57 < mu <= 4):
            mu = 3.99
        if not (0 < epsilon < 1):
            epsilon = 0.3

        self.x0 = x0
        self.mu = mu
        self.epsilon = epsilon
        self.lattice_size = lattice_size
        self.iterations = iterations

    def _logistic_map(self, x: float) -> float:
        """Single logistic map iteration."""
        return self.mu * x * (1 - x)

    def _generate_initial_lattice(self, size: int) -> np.ndarray:
        """
        Generate initial lattice using logistic map.

        Args:
            size: Lattice size

        Returns:
            Initial lattice values
        """
        lattice = np.zeros(size)
        x = self.x0

        # Skip transient
        for _ in range(100):
            x = self._logistic_map(x)

        # Fill lattice
        for i in range(size):
            x = self._logistic_map(x)
            lattice[i] = x

        return lattice

    def _cml_iteration(self, lattice: np.ndarray) -> np.ndarray:
        """
        Perform one CML iteration.

        x_i^{t+1} = (1-epsilon) * f(x_i^t) + (epsilon/2) * [f(x_{i-1}^t) + f(x_{i+1}^t)]

        Args:
            lattice: Current lattice state

        Returns:
            Next lattice state
        """
        n = len(lattice)
        new_lattice = np.zeros(n)

        for i in range(n):
            # Apply logistic map
            f_xi = self._logistic_map(lattice[i])
            f_left = self._logistic_map(lattice[(i - 1) % n])
            f_right = self._logistic_map(lattice[(i + 1) % n])

            # CML coupling
            new_lattice[i] = (1 - self.epsilon) * f_xi + \
                             (self.epsilon / 2) * (f_left + f_right)

            # Keep in valid range
            new_lattice[i] = np.clip(new_lattice[i], 1e-10, 1 - 1e-10)

        return new_lattice

    def generate_chaotic_sequence(self, length: int) -> np.ndarray:
        """
        Generate chaotic sequence using CML.

        Args:
            length: Desired sequence length

        Returns:
            Chaotic sequence
        """
        # Adjust lattice size based on needed length
        lattice_size = min(self.lattice_size, length)

        # Initialize lattice
        lattice = self._generate_initial_lattice(lattice_size)

        # Collect sequence from CML iterations
        sequence = []
        iterations_needed = (length // lattice_size) + self.iterations

        for _ in range(iterations_needed):
            lattice = self._cml_iteration(lattice)
            sequence.extend(lattice.tolist())

            if len(sequence) >= length:
                break

        return np.array(sequence[:length])

    def encrypt_channel(self, channel: np.ndarray) -> np.ndarray:
        """
        Encrypt Red channel using CML-based permutation and diffusion.

        Args:
            channel: 2D array (Red channel)

        Returns:
            Encrypted channel
        """
        M, N = channel.shape
        total_pixels = M * N

        # Generate chaotic sequence
        chaotic_seq = self.generate_chaotic_sequence(total_pixels)

        # Step 1: Permutation
        # Sort indices based on chaotic sequence
        perm_indices = np.argsort(chaotic_seq)

        # Flatten and permute
        flat_channel = channel.flatten()
        permuted = flat_channel[perm_indices]

        # Step 2: Diffusion using chaotic sequence
        # Convert chaotic values to integers [0, 255]
        key_seq = (chaotic_seq * 256).astype(np.uint8)

        # XOR diffusion with feedback
        diffused = np.zeros(total_pixels, dtype=np.uint8)
        diffused[0] = permuted[0] ^ key_seq[0]

        for i in range(1, total_pixels):
            diffused[i] = permuted[i] ^ key_seq[i] ^ diffused[i - 1]

        return diffused.reshape(M, N)

    def decrypt_channel(self, encrypted: np.ndarray) -> np.ndarray:
        """
        Decrypt Red channel.

        Args:
            encrypted: Encrypted 2D array

        Returns:
            Decrypted channel
        """
        M, N = encrypted.shape
        total_pixels = M * N

        # Generate same chaotic sequence
        chaotic_seq = self.generate_chaotic_sequence(total_pixels)
        key_seq = (chaotic_seq * 256).astype(np.uint8)

        # Step 1: Reverse diffusion
        flat_encrypted = encrypted.flatten()
        undiffused = np.zeros(total_pixels, dtype=np.uint8)

        # Reverse XOR with feedback
        for i in range(total_pixels - 1, 0, -1):
            undiffused[i] = flat_encrypted[i] ^ key_seq[i] ^ flat_encrypted[i - 1]
        undiffused[0] = flat_encrypted[0] ^ key_seq[0]

        # Step 2: Reverse permutation
        perm_indices = np.argsort(chaotic_seq)
        inv_perm = np.zeros(total_pixels, dtype=np.int64)
        inv_perm[perm_indices] = np.arange(total_pixels)

        decrypted = undiffused[inv_perm]

        return decrypted.reshape(M, N)


def test_cml_encryption():
    """Test CML encryption implementation."""
    print("Testing CML Encryption (Red Channel)...")
    print("=" * 50)

    # Create encryptor
    cml = CMLEncryption(x0=0.1, mu=3.99, epsilon=0.3)

    # Test chaotic sequence
    seq = cml.generate_chaotic_sequence(100)
    print(f"\nChaotic sequence stats:")
    print(f"  Range: [{seq.min():.4f}, {seq.max():.4f}]")
    print(f"  Mean: {seq.mean():.4f}")
    print(f"  Std: {seq.std():.4f}")

    # Test encryption/decryption
    test_channel = np.random.randint(0, 256, (64, 64), dtype=np.uint8)

    encrypted = cml.encrypt_channel(test_channel)
    decrypted = cml.decrypt_channel(encrypted)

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

    print("\nCML encryption test completed!")


if __name__ == "__main__":
    test_cml_encryption()
