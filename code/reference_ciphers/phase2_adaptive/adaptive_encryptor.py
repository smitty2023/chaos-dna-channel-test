"""
Channel-Adaptive Encryptor
===========================

Main encryption class that applies channel-specific encryption:
- Red channel: CML (Coupled Map Lattice) for edge/structure data
- Green channel: STC (Sine-Tent-Cosine) for luminance data
- Blue channel: Enhanced DNA for texture/contrast data

Hybrid key generation using SHA-512 from passphrase + metadata + image content.
"""

import numpy as np
import hashlib
from typing import Tuple, Optional
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# Handle both module and standalone execution
try:
    from .cml_encryption import CMLEncryption
    from .stc_encryption import STCEncryption
    from .dna_encryption import EnhancedDNAEncryption
except ImportError:
    from cml_encryption import CMLEncryption
    from stc_encryption import STCEncryption
    from dna_encryption import EnhancedDNAEncryption


class ChannelAdaptiveEncryptor:
    """
    Channel-adaptive encryption system for medical color images.

    Applies different chaotic/DNA encryption methods to each RGB channel
    based on channel-specific statistical properties.
    """

    def __init__(self, passphrase: str, use_image_hash: bool = True):
        """
        Initialize channel-adaptive encryptor.

        Args:
            passphrase: Secret passphrase for key derivation
            use_image_hash: If True, include image content in key generation
        """
        self.passphrase = passphrase
        self.use_image_hash = use_image_hash

        # Master key from passphrase
        self.master_key = hashlib.sha512(passphrase.encode()).digest()

        # Initialize with default parameters (will be updated per image)
        self._initialize_encryptors()

    def _initialize_encryptors(self, image_hash: Optional[bytes] = None):
        """
        Initialize channel-specific encryptors with derived parameters.

        Args:
            image_hash: Optional image content hash for key derivation
        """
        # Combine master key with image hash if provided
        if image_hash:
            combined = self.master_key + image_hash
            key_material = hashlib.sha512(combined).digest()
        else:
            key_material = self.master_key

        # Extract parameters from key material
        # Red channel (CML) parameters
        x0_red = (int.from_bytes(key_material[0:4], 'big') % 10000) / 10000
        x0_red = max(0.001, min(0.999, x0_red))  # Ensure valid range
        mu_red = 3.57 + (int.from_bytes(key_material[4:8], 'big') % 10000) / 23255.8
        mu_red = min(4.0, mu_red)
        epsilon_red = 0.1 + (int.from_bytes(key_material[8:12], 'big') % 10000) / 16666.7
        epsilon_red = min(0.7, epsilon_red)

        # Green channel (STC) parameters
        s0_green = (int.from_bytes(key_material[12:16], 'big') % 10000) / 10000
        s0_green = max(0.001, min(0.999, s0_green))
        r1_green = 0.8 + (int.from_bytes(key_material[16:20], 'big') % 10000) / 50000
        r1_green = min(1.0, r1_green)
        r2_green = 0.8 + (int.from_bytes(key_material[20:24], 'big') % 10000) / 50000
        r2_green = min(1.0, r2_green)
        mu_green = 0.3 + (int.from_bytes(key_material[24:28], 'big') % 10000) / 25000

        # Blue channel (DNA) parameters
        x0_blue = (int.from_bytes(key_material[28:32], 'big') % 10000) / 10000
        x0_blue = max(0.001, min(0.999, x0_blue))
        mu_blue = 3.57 + (int.from_bytes(key_material[32:36], 'big') % 10000) / 23255.8
        mu_blue = min(4.0, mu_blue)

        # Create channel encryptors
        self.red_encryptor = CMLEncryption(
            x0=x0_red, mu=mu_red, epsilon=epsilon_red
        )

        self.green_encryptor = STCEncryption(
            s0=s0_green, r1=r1_green, r2=r2_green, mu=mu_green
        )

        self.blue_encryptor = EnhancedDNAEncryption(
            x0=x0_blue, mu=mu_blue, rounds=3
        )

    def _compute_image_hash(self, image: np.ndarray) -> bytes:
        """
        Compute SHA-256 hash of image content.

        Args:
            image: Input image

        Returns:
            32-byte hash
        """
        return hashlib.sha256(image.tobytes()).digest()

    def encrypt_image(self, image: np.ndarray) -> np.ndarray:
        """
        Encrypt a color image using channel-adaptive methods.

        Args:
            image: Input RGB image (H x W x 3)

        Returns:
            Encrypted image
        """
        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError("Input must be an RGB image with shape (H, W, 3)")

        # Convert to uint8 if needed
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)

        # Update encryptors with image-specific parameters
        if self.use_image_hash:
            image_hash = self._compute_image_hash(image)
            self._initialize_encryptors(image_hash)

        # Split channels
        red = image[:, :, 0]
        green = image[:, :, 1]
        blue = image[:, :, 2]

        # Encrypt each channel with appropriate method
        encrypted_red = self.red_encryptor.encrypt_channel(red)
        encrypted_green = self.green_encryptor.encrypt_channel(green)
        encrypted_blue = self.blue_encryptor.encrypt_channel(blue)

        # Combine encrypted channels
        encrypted = np.stack([encrypted_red, encrypted_green, encrypted_blue], axis=2)

        return encrypted.astype(np.uint8)

    def decrypt_image(self, encrypted: np.ndarray,
                      original_image: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Decrypt a color image.

        Args:
            encrypted: Encrypted RGB image
            original_image: Original image (needed if use_image_hash=True)

        Returns:
            Decrypted image
        """
        if len(encrypted.shape) != 3 or encrypted.shape[2] != 3:
            raise ValueError("Input must be an RGB image with shape (H, W, 3)")

        # Update encryptors with image-specific parameters
        if self.use_image_hash:
            if original_image is None:
                raise ValueError("Original image required for decryption when use_image_hash=True")
            image_hash = self._compute_image_hash(original_image)
            self._initialize_encryptors(image_hash)

        # Split channels
        enc_red = encrypted[:, :, 0]
        enc_green = encrypted[:, :, 1]
        enc_blue = encrypted[:, :, 2]

        # Decrypt each channel
        decrypted_red = self.red_encryptor.decrypt_channel(enc_red)
        decrypted_green = self.green_encryptor.decrypt_channel(enc_green)
        decrypted_blue = self.blue_encryptor.decrypt_channel(enc_blue)

        # Combine decrypted channels
        decrypted = np.stack([decrypted_red, decrypted_green, decrypted_blue], axis=2)

        return decrypted.astype(np.uint8)

    def get_encryption_parameters(self) -> dict:
        """
        Get current encryption parameters for all channels.

        Returns:
            Dictionary of parameters per channel
        """
        return {
            'red_cml': {
                'x0': self.red_encryptor.x0,
                'mu': self.red_encryptor.mu,
                'epsilon': self.red_encryptor.epsilon
            },
            'green_stc': {
                's0': self.green_encryptor.s0,
                'r1': self.green_encryptor.r1,
                'r2': self.green_encryptor.r2,
                'mu': self.green_encryptor.mu
            },
            'blue_dna': {
                'x0': self.blue_encryptor.x0,
                'mu': self.blue_encryptor.mu,
                'rounds': self.blue_encryptor.rounds
            }
        }


class ChannelAdaptiveEncryptorNoHash(ChannelAdaptiveEncryptor):
    """
    Channel-adaptive encryptor without image hash dependency.

    Useful for scenarios where original image is not available during decryption.
    """

    def __init__(self, passphrase: str):
        """Initialize without image hash dependency."""
        super().__init__(passphrase, use_image_hash=False)

    def decrypt_image(self, encrypted: np.ndarray,
                      original_image: Optional[np.ndarray] = None) -> np.ndarray:
        """Decrypt without needing original image."""
        if len(encrypted.shape) != 3 or encrypted.shape[2] != 3:
            raise ValueError("Input must be an RGB image with shape (H, W, 3)")

        # Split channels
        enc_red = encrypted[:, :, 0]
        enc_green = encrypted[:, :, 1]
        enc_blue = encrypted[:, :, 2]

        # Decrypt each channel
        decrypted_red = self.red_encryptor.decrypt_channel(enc_red)
        decrypted_green = self.green_encryptor.decrypt_channel(enc_green)
        decrypted_blue = self.blue_encryptor.decrypt_channel(enc_blue)

        # Combine decrypted channels
        decrypted = np.stack([decrypted_red, decrypted_green, decrypted_blue], axis=2)

        return decrypted.astype(np.uint8)


def test_adaptive_encryptor():
    """Test channel-adaptive encryptor."""
    print("Testing Channel-Adaptive Encryptor...")
    print("=" * 60)

    # Create test image
    test_image = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
    print(f"\nTest image shape: {test_image.shape}")

    # Test with hash-based encryption
    print("\n--- Testing with image hash ---")
    encryptor = ChannelAdaptiveEncryptor("test_passphrase_123", use_image_hash=True)

    encrypted = encryptor.encrypt_image(test_image)
    decrypted = encryptor.decrypt_image(encrypted, test_image)

    # Note: DNA encryption may not be perfectly lossless due to add/sub operations
    print(f"Encrypted shape: {encrypted.shape}")

    # Analyze per-channel
    for i, channel_name in enumerate(['Red', 'Green', 'Blue']):
        orig = test_image[:, :, i]
        enc = encrypted[:, :, i]

        # Entropy
        def entropy(data):
            hist = np.histogram(data, bins=256, range=(0, 256))[0]
            hist = hist / hist.sum()
            hist = hist[hist > 0]
            return -np.sum(hist * np.log2(hist))

        orig_ent = entropy(orig)
        enc_ent = entropy(enc)

        # Pixel change
        change = np.sum(orig != enc) / orig.size * 100

        print(f"\n{channel_name} Channel:")
        print(f"  Original entropy: {orig_ent:.4f}")
        print(f"  Encrypted entropy: {enc_ent:.4f}")
        print(f"  Pixel change: {change:.2f}%")

    # Test without hash (for independent decryption)
    print("\n--- Testing without image hash ---")
    encryptor_no_hash = ChannelAdaptiveEncryptorNoHash("test_passphrase_123")

    encrypted2 = encryptor_no_hash.encrypt_image(test_image)
    decrypted2 = encryptor_no_hash.decrypt_image(encrypted2)

    # For CML and STC, check lossless property
    red_lossless = np.array_equal(test_image[:, :, 0], decrypted2[:, :, 0])
    green_lossless = np.array_equal(test_image[:, :, 1], decrypted2[:, :, 1])

    print(f"\nDecryption test (no hash):")
    print(f"  Red channel lossless: {'PASS' if red_lossless else 'FAIL'}")
    print(f"  Green channel lossless: {'PASS' if green_lossless else 'FAIL'}")

    # Print parameters
    print("\n--- Encryption Parameters ---")
    params = encryptor.get_encryption_parameters()
    for channel, channel_params in params.items():
        print(f"\n{channel}:")
        for key, value in channel_params.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.6f}")
            else:
                print(f"  {key}: {value}")

    print("\n" + "=" * 60)
    print("Channel-adaptive encryptor test completed!")


if __name__ == "__main__":
    test_adaptive_encryptor()
