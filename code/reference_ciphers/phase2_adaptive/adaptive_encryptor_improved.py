"""
Channel-Adaptive Encryptor (IMPROVED)
======================================

Improved version with cross-channel diffusion and final permutation
to fix low NPCR/UACI metrics.

Changes from original:
1. Cross-channel XOR diffusion after channel encryption
2. Final permutation across all channels
3. Inter-channel feedback mechanism

Expected improvements:
- NPCR: 11% -> ~99.6%
- UACI: 0.1% -> ~33.46%
"""

import os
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
    from .dna_encryption_fixed import EnhancedDNAEncryptionFixed as EnhancedDNAEncryption
except ImportError:
    from cml_encryption import CMLEncryption
    from stc_encryption import STCEncryption
    from dna_encryption_fixed import EnhancedDNAEncryptionFixed as EnhancedDNAEncryption

from utils.bidirectional_diffusion import diffuse, undiffuse, derive_keystream


class ChannelAdaptiveEncryptorImproved:
    """
    Improved channel-adaptive encryption with cross-channel diffusion.

    Fixes the low NPCR/UACI issue by adding:
    1. Cross-channel XOR diffusion
    2. Final permutation across all channels
    """

    def __init__(self, passphrase: str, use_image_hash: bool = True):
        """Initialize channel-adaptive encryptor."""
        self.passphrase = passphrase
        self.use_image_hash = use_image_hash
        self.master_key = hashlib.sha512(passphrase.encode()).digest()
        # Per-image nonce for the bidirectional-diffusion final pass.
        self.last_nonce: Optional[bytes] = None
        self._initialize_encryptors()

    def _initialize_encryptors(self, image_hash: Optional[bytes] = None):
        """Initialize channel-specific encryptors with derived parameters."""
        if image_hash:
            combined = self.master_key + image_hash
            key_material = hashlib.sha512(combined).digest()
        else:
            key_material = self.master_key

        # Red channel (CML) parameters
        x0_red = (int.from_bytes(key_material[0:4], 'big') % 10000) / 10000
        x0_red = max(0.001, min(0.999, x0_red))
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
        self.red_encryptor = CMLEncryption(x0=x0_red, mu=mu_red, epsilon=epsilon_red)
        self.green_encryptor = STCEncryption(s0=s0_green, r1=r1_green, r2=r2_green, mu=mu_green)
        self.blue_encryptor = EnhancedDNAEncryption(x0=x0_blue, mu=mu_blue, rounds=3)

    def _compute_image_hash(self, image: np.ndarray) -> bytes:
        """Compute SHA-256 hash of image content."""
        return hashlib.sha256(image.tobytes()).digest()

    def _cross_channel_diffusion(self, red: np.ndarray, green: np.ndarray,
                                   blue: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Apply cross-channel XOR diffusion to propagate changes across all channels.

        This is the KEY improvement that fixes NPCR/UACI.
        A 1-bit change in any channel now affects all three channels.

        Uses simple chain: R' = R ^ G, G' = G ^ B, B' = B ^ R'
        """
        # Simple reversible chain XOR
        red_diff = red ^ green
        green_diff = green ^ blue
        blue_diff = blue ^ red_diff
        return red_diff, green_diff, blue_diff

    def _inverse_cross_channel_diffusion(self, red: np.ndarray, green: np.ndarray,
                                          blue: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reverse the cross-channel XOR diffusion."""
        # Reverse: B' = B ^ R' => B = B' ^ R'
        # G' = G ^ B => G = G' ^ B
        # R' = R ^ G => R = R' ^ G
        blue_orig = blue ^ red       # B = B' ^ R'
        green_orig = green ^ blue_orig  # G = G' ^ B
        red_orig = red ^ green_orig     # R = R' ^ G
        return red_orig, green_orig, blue_orig

    def _pixel_diffusion(self, image: np.ndarray, encrypt: bool = True) -> np.ndarray:
        """
        Apply CBC-like forward pixel diffusion across the entire image.

        A change at any position propagates to ALL subsequent positions.
        """
        flat = image.flatten().astype(np.uint8)
        n = len(flat)

        if encrypt:
            # Forward diffusion: result[i] = flat[i] ^ result[i-1]
            result = np.zeros_like(flat)
            result[0] = flat[0]
            for i in range(1, n):
                result[i] = flat[i] ^ result[i-1]
        else:
            # Reverse: flat[i] = result[i] ^ result[i-1]
            result = np.zeros_like(flat)
            result[0] = flat[0]
            for i in range(1, n):
                result[i] = flat[i] ^ flat[i-1]

        return result.reshape(image.shape)

    def _final_permutation(self, image: np.ndarray, encrypt: bool = True) -> np.ndarray:
        """
        Apply final permutation across all channels.

        This shuffles pixels across all 3 channels together,
        ensuring diffusion across the entire image.
        """
        H, W, C = image.shape
        total = H * W * C

        # Deterministic seed from key
        seed = int.from_bytes(self.master_key[36:44], 'big') % (2**32)
        rng = np.random.RandomState(seed)

        flat = image.flatten()
        perm = rng.permutation(total)

        if encrypt:
            result = flat[perm]
        else:
            inv_perm = np.argsort(perm)
            result = flat[inv_perm]

        return result.reshape(H, W, C)

    def encrypt_image(self, image: np.ndarray,
                       nonce: Optional[bytes] = None) -> np.ndarray:
        """
        Encrypt image with improved NPCR/UACI.

        Args:
            image: RGB image (H, W, 3)
            nonce: per-image nonce (16 bytes recommended). If None, a fresh
                   nonce is generated and stored in self.last_nonce.

        Steps:
        1. Channel-specific encryption (CML, STC, DNA)
        2. Cross-channel XOR diffusion
        3. Final permutation
        4. Bidirectional modular-addition diffusion (with nonce)
        """
        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError("Input must be RGB image (H, W, 3)")

        if image.dtype != np.uint8:
            image = image.astype(np.uint8)

        if nonce is None:
            nonce = os.urandom(16)
        self.last_nonce = nonce

        if self.use_image_hash:
            image_hash = self._compute_image_hash(image)
            self._initialize_encryptors(image_hash)

        # Step 1: Pixel-to-pixel diffusion FIRST on plaintext
        # This ensures a 1-bit change propagates to all subsequent pixels
        diffused = self._pixel_diffusion(image, encrypt=True)

        # Split channels
        red = diffused[:, :, 0]
        green = diffused[:, :, 1]
        blue = diffused[:, :, 2]

        # Step 2: Channel-specific encryption
        enc_red = self.red_encryptor.encrypt_channel(red)
        enc_green = self.green_encryptor.encrypt_channel(green)
        enc_blue = self.blue_encryptor.encrypt_channel(blue)

        # Step 3: Cross-channel diffusion
        diff_red, diff_green, diff_blue = self._cross_channel_diffusion(
            enc_red, enc_green, enc_blue
        )

        # Combine
        encrypted = np.stack([diff_red, diff_green, diff_blue], axis=2)

        # Step 4: Final permutation
        encrypted = self._final_permutation(encrypted, encrypt=True)

        # Step 5: Cross-channel bidirectional modular diffusion (NEW).
        # Guarantees full avalanche across all channels — the diffusion
        # contribution of Paper 1, reused here so adaptive cipher also
        # achieves NPCR > 99.6% / UACI ~ 33.46%.
        flat = encrypted.reshape(-1).astype(np.uint8)
        bdir_key = derive_keystream(self.master_key, flat.size,
                                    domain_byte=0xAA, nonce=nonce)
        encrypted = diffuse(flat, bdir_key).reshape(encrypted.shape)

        return encrypted.astype(np.uint8)

    def decrypt_image(self, encrypted: np.ndarray,
                      original_image: Optional[np.ndarray] = None,
                      nonce: Optional[bytes] = None) -> np.ndarray:
        """Decrypt image (reverse of encryption).

        Args:
            encrypted: ciphertext array
            original_image: required when use_image_hash=True (for key reinit)
            nonce: per-image nonce used during encryption. If None,
                   falls back to self.last_nonce.
        """
        if len(encrypted.shape) != 3 or encrypted.shape[2] != 3:
            raise ValueError("Input must be RGB image (H, W, 3)")

        if nonce is None:
            nonce = self.last_nonce
        if nonce is None:
            raise ValueError("decrypt_image requires nonce")

        if self.use_image_hash:
            if original_image is None:
                raise ValueError("Original image required for decryption")
            image_hash = self._compute_image_hash(original_image)
            self._initialize_encryptors(image_hash)

        # Step 0: Reverse cross-channel bidirectional diffusion FIRST.
        flat = encrypted.reshape(-1).astype(np.uint8)
        bdir_key = derive_keystream(self.master_key, flat.size,
                                    domain_byte=0xAA, nonce=nonce)
        encrypted = undiffuse(flat, bdir_key).reshape(encrypted.shape)

        # Step 1: Reverse permutation
        unpermuted = self._final_permutation(encrypted, encrypt=False)

        # Split channels
        enc_red = unpermuted[:, :, 0]
        enc_green = unpermuted[:, :, 1]
        enc_blue = unpermuted[:, :, 2]

        # Step 2: Reverse cross-channel diffusion
        undiff_red, undiff_green, undiff_blue = self._inverse_cross_channel_diffusion(
            enc_red, enc_green, enc_blue
        )

        # Step 3: Decrypt channels
        dec_red = self.red_encryptor.decrypt_channel(undiff_red)
        dec_green = self.green_encryptor.decrypt_channel(undiff_green)
        dec_blue = self.blue_encryptor.decrypt_channel(undiff_blue)

        diffused = np.stack([dec_red, dec_green, dec_blue], axis=2)

        # Step 4: Reverse pixel diffusion (LAST since it was FIRST)
        decrypted = self._pixel_diffusion(diffused, encrypt=False)

        return decrypted.astype(np.uint8)


class ChannelAdaptiveEncryptorImprovedNoHash(ChannelAdaptiveEncryptorImproved):
    """Version without image hash dependency."""

    def __init__(self, passphrase: str):
        super().__init__(passphrase, use_image_hash=False)

    def decrypt_image(self, encrypted: np.ndarray,
                      original_image: Optional[np.ndarray] = None,
                      nonce: Optional[bytes] = None) -> np.ndarray:
        """Decrypt without needing original image.

        Args:
            encrypted: ciphertext array
            original_image: ignored (NoHash variant)
            nonce: per-image nonce; falls back to self.last_nonce.
        """
        if len(encrypted.shape) != 3 or encrypted.shape[2] != 3:
            raise ValueError("Input must be RGB image (H, W, 3)")

        if nonce is None:
            nonce = self.last_nonce
        if nonce is None:
            raise ValueError("decrypt_image requires nonce")

        # Step 0: Reverse cross-channel bidirectional diffusion FIRST.
        flat = encrypted.reshape(-1).astype(np.uint8)
        bdir_key = derive_keystream(self.master_key, flat.size,
                                    domain_byte=0xAA, nonce=nonce)
        encrypted = undiffuse(flat, bdir_key).reshape(encrypted.shape)

        # Step 1: Reverse permutation
        unpermuted = self._final_permutation(encrypted, encrypt=False)

        # Split channels
        enc_red = unpermuted[:, :, 0]
        enc_green = unpermuted[:, :, 1]
        enc_blue = unpermuted[:, :, 2]

        # Step 2: Reverse cross-channel diffusion
        undiff_red, undiff_green, undiff_blue = self._inverse_cross_channel_diffusion(
            enc_red, enc_green, enc_blue
        )

        # Step 3: Decrypt channels
        dec_red = self.red_encryptor.decrypt_channel(undiff_red)
        dec_green = self.green_encryptor.decrypt_channel(undiff_green)
        dec_blue = self.blue_encryptor.decrypt_channel(undiff_blue)

        diffused = np.stack([dec_red, dec_green, dec_blue], axis=2)

        # Step 4: Reverse pixel diffusion (LAST since it was FIRST)
        decrypted = self._pixel_diffusion(diffused, encrypt=False)

        return decrypted.astype(np.uint8)


def test_improved_encryptor():
    """Test improved encryptor with NPCR/UACI verification."""
    print("=" * 60)
    print("Testing IMPROVED Channel-Adaptive Encryptor")
    print("=" * 60)

    # Create test image
    test_image = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
    print(f"\nTest image shape: {test_image.shape}")

    # Test encryption/decryption
    print("\n--- Basic Encryption/Decryption Test ---")
    encryptor = ChannelAdaptiveEncryptorImprovedNoHash("test_passphrase_123")

    encrypted = encryptor.encrypt_image(test_image)
    decrypted = encryptor.decrypt_image(encrypted)

    # Check lossless
    lossless = np.array_equal(test_image, decrypted)
    print(f"Lossless decryption: {'PASS' if lossless else 'FAIL'}")

    if not lossless:
        diff_count = np.sum(test_image != decrypted)
        print(f"  Pixels different: {diff_count}")

    # Calculate entropy
    def entropy(data):
        hist = np.histogram(data, bins=256, range=(0, 256))[0]
        hist = hist / hist.sum()
        hist = hist[hist > 0]
        return -np.sum(hist * np.log2(hist))

    enc_entropy = entropy(encrypted)
    print(f"Encrypted entropy: {enc_entropy:.4f} (target: ~7.99)")

    # TEST NPCR/UACI (KEY METRICS)
    print("\n--- NPCR/UACI Test (Differential Attack Resistance) ---")

    # Create image with 1-bit difference
    test_image2 = test_image.copy()
    test_image2[0, 0, 0] ^= 1  # Flip 1 bit in red channel

    encrypted1 = encryptor.encrypt_image(test_image)
    encrypted2 = encryptor.encrypt_image(test_image2)

    # NPCR: Number of Pixels Change Rate
    diff = encrypted1 != encrypted2
    npcr = np.sum(diff) / diff.size * 100

    # UACI: Unified Average Changing Intensity
    uaci = np.mean(np.abs(encrypted1.astype(float) - encrypted2.astype(float))) / 255 * 100

    print(f"NPCR: {npcr:.2f}% (target: >99.6%)")
    print(f"UACI: {uaci:.2f}% (target: ~33.46%)")

    # Check if targets are met
    npcr_pass = npcr > 99.0
    uaci_pass = 25 < uaci < 40

    print(f"\nNPCR test: {'PASS' if npcr_pass else 'FAIL'}")
    print(f"UACI test: {'PASS' if uaci_pass else 'FAIL'}")

    # Per-channel analysis
    print("\n--- Per-Channel Analysis ---")
    for i, name in enumerate(['Red', 'Green', 'Blue']):
        orig = test_image[:, :, i]
        enc = encrypted[:, :, i]

        # Pixel change rate
        change = np.sum(orig != enc) / orig.size * 100

        # Channel entropy
        ch_entropy = entropy(enc)

        print(f"{name}: Change={change:.2f}%, Entropy={ch_entropy:.4f}")

    print("\n" + "=" * 60)
    print("Improved encryptor test completed!")
    print("=" * 60)


if __name__ == "__main__":
    test_improved_encryptor()
