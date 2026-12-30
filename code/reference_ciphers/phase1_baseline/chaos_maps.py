"""
Chaotic Maps for Baseline Encryption
=====================================

Implements standard chaotic maps used in the baseline uniform encryption:
- Logistic Map: For generating chaotic sequences
- Arnold Cat Map: For image permutation
"""

import numpy as np
from typing import Tuple


class LogisticMap:
    """
    Logistic Map: x_{n+1} = μ * x_n * (1 - x_n)

    Used for generating pseudo-random chaotic sequences.
    Chaotic behavior occurs when μ ∈ (3.57, 4]
    """

    def __init__(self, mu: float = 3.99, x0: float = 0.1):
        """
        Initialize Logistic Map.

        Args:
            mu: Bifurcation parameter (3.57 < μ ≤ 4 for chaos)
            x0: Initial condition (0 < x0 < 1)
        """
        if not (3.57 < mu <= 4):
            raise ValueError(f"mu must be in (3.57, 4], got {mu}")
        if not (0 < x0 < 1):
            raise ValueError(f"x0 must be in (0, 1), got {x0}")

        self.mu = mu
        self.x0 = x0

    def generate_sequence(self, length: int, skip: int = 100) -> np.ndarray:
        """
        Generate chaotic sequence of specified length.

        Args:
            length: Number of values to generate
            skip: Number of initial iterations to skip (transient removal)

        Returns:
            Chaotic sequence array of shape (length,)
        """
        # Total iterations needed
        total = length + skip
        sequence = np.zeros(total)
        sequence[0] = self.x0

        # Iterate logistic map
        for i in range(1, total):
            sequence[i] = self.mu * sequence[i-1] * (1 - sequence[i-1])

        # Skip transient and return
        return sequence[skip:]

    def generate_key_sequence(self, length: int, skip: int = 100) -> np.ndarray:
        """
        Generate integer key sequence in range [0, 255].

        Args:
            length: Number of values to generate
            skip: Number of initial iterations to skip

        Returns:
            Integer array of shape (length,) with values in [0, 255]
        """
        chaotic_seq = self.generate_sequence(length, skip)
        return (chaotic_seq * 256).astype(np.uint8)


class ArnoldCatMap:
    """
    Arnold Cat Map for 2D image scrambling.

    Transformation:
    [x']   [1  1] [x]
    [y'] = [1  2] [y]  (mod N)

    Used for pixel position permutation.
    """

    def __init__(self, a: int = 1, b: int = 1):
        """
        Initialize Arnold Cat Map.

        Args:
            a: Parameter a (default 1)
            b: Parameter b (default 1)
        """
        self.a = a
        self.b = b

    def transform(self, image: np.ndarray, iterations: int = 1) -> np.ndarray:
        """
        Apply Arnold Cat Map transformation to image.

        Args:
            image: 2D array (grayscale channel)
            iterations: Number of transformation iterations

        Returns:
            Scrambled image
        """
        if len(image.shape) != 2:
            raise ValueError("Image must be 2D (single channel)")

        N = image.shape[0]
        if image.shape[1] != N:
            # Resize to square if needed
            N = min(image.shape)
            image = image[:N, :N]

        result = image.copy()

        for _ in range(iterations):
            temp = np.zeros_like(result)
            for x in range(N):
                for y in range(N):
                    # Arnold transformation
                    new_x = (x + self.a * y) % N
                    new_y = (self.b * x + (self.a * self.b + 1) * y) % N
                    temp[new_x, new_y] = result[x, y]
            result = temp

        return result

    def inverse_transform(self, image: np.ndarray, iterations: int = 1) -> np.ndarray:
        """
        Apply inverse Arnold Cat Map transformation.

        Args:
            image: 2D scrambled array
            iterations: Number of inverse iterations

        Returns:
            Unscrambled image
        """
        if len(image.shape) != 2:
            raise ValueError("Image must be 2D (single channel)")

        N = image.shape[0]
        result = image.copy()

        for _ in range(iterations):
            temp = np.zeros_like(result)
            for x in range(N):
                for y in range(N):
                    # Inverse Arnold transformation
                    new_x = ((self.a * self.b + 1) * x - self.a * y) % N
                    new_y = (-self.b * x + y) % N
                    temp[new_x, new_y] = result[x, y]
            result = temp

        return result

    def transform_fast(self, image: np.ndarray, iterations: int = 1) -> np.ndarray:
        """
        Fast vectorized Arnold Cat Map transformation.

        Args:
            image: 2D array (grayscale channel)
            iterations: Number of transformation iterations

        Returns:
            Scrambled image
        """
        if len(image.shape) != 2:
            raise ValueError("Image must be 2D (single channel)")

        M, N = image.shape
        result = image.copy()

        # Create coordinate grids
        x_coords, y_coords = np.meshgrid(np.arange(M), np.arange(N), indexing='ij')

        for _ in range(iterations):
            # Arnold transformation (vectorized)
            new_x = (x_coords + self.a * y_coords) % M
            new_y = (self.b * x_coords + (self.a * self.b + 1) * y_coords) % N

            # Create output array
            temp = np.zeros_like(result)
            temp[new_x, new_y] = result[x_coords, y_coords]
            result = temp

        return result

    def inverse_transform_fast(self, image: np.ndarray, iterations: int = 1) -> np.ndarray:
        """
        Fast vectorized inverse Arnold Cat Map transformation.

        Args:
            image: 2D scrambled array
            iterations: Number of inverse iterations

        Returns:
            Unscrambled image
        """
        if len(image.shape) != 2:
            raise ValueError("Image must be 2D (single channel)")

        M, N = image.shape
        result = image.copy()

        # Create coordinate grids
        x_coords, y_coords = np.meshgrid(np.arange(M), np.arange(N), indexing='ij')

        for _ in range(iterations):
            # Inverse Arnold transformation (vectorized)
            new_x = ((self.a * self.b + 1) * x_coords - self.a * y_coords) % M
            new_y = (-self.b * x_coords + y_coords) % N

            # Create output array
            temp = np.zeros_like(result)
            temp[new_x, new_y] = result[x_coords, y_coords]
            result = temp

        return result


def test_chaos_maps():
    """Test chaotic maps implementation."""
    print("Testing Logistic Map...")
    lm = LogisticMap(mu=3.99, x0=0.1)
    seq = lm.generate_sequence(100)
    key_seq = lm.generate_key_sequence(100)
    print(f"  Sequence range: [{seq.min():.4f}, {seq.max():.4f}]")
    print(f"  Key sequence range: [{key_seq.min()}, {key_seq.max()}]")

    print("\nTesting Arnold Cat Map...")
    acm = ArnoldCatMap()
    test_img = np.random.randint(0, 256, (64, 64), dtype=np.uint8)

    # Test forward and inverse
    scrambled = acm.transform_fast(test_img, iterations=5)
    recovered = acm.inverse_transform_fast(scrambled, iterations=5)

    if np.array_equal(test_img, recovered):
        print("  Forward/Inverse test: PASSED")
    else:
        print("  Forward/Inverse test: FAILED")

    print("\nAll tests completed!")


if __name__ == "__main__":
    test_chaos_maps()
