"""
DNA Encoding and Operations for Baseline Encryption
=====================================================

Implements DNA-based cryptographic operations:
- DNA Encoding/Decoding (8 valid rules)
- DNA XOR operation
- DNA Complement operation
"""

import numpy as np
from typing import Tuple


class DNAEncoder:
    """
    DNA Encoder for cryptographic operations.

    Implements Watson-Crick complementary pairing rules:
    A ↔ T, C ↔ G

    8 valid encoding rules that satisfy complementarity.
    """

    # 8 valid DNA encoding rules (binary to DNA)
    # Each rule maps: 00, 01, 10, 11 → A, C, G, T
    ENCODING_RULES = {
        1: {'00': 'A', '01': 'C', '10': 'G', '11': 'T'},
        2: {'00': 'A', '01': 'G', '10': 'C', '11': 'T'},
        3: {'00': 'C', '01': 'A', '10': 'T', '11': 'G'},
        4: {'00': 'C', '01': 'T', '10': 'A', '11': 'G'},
        5: {'00': 'G', '01': 'A', '10': 'T', '11': 'C'},
        6: {'00': 'G', '01': 'T', '10': 'A', '11': 'C'},
        7: {'00': 'T', '01': 'C', '10': 'G', '11': 'A'},
        8: {'00': 'T', '01': 'G', '10': 'C', '11': 'A'},
    }

    # DNA complement mapping
    COMPLEMENT = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}

    # DNA to numeric for XOR operations
    DNA_TO_NUM = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    NUM_TO_DNA = {0: 'A', 1: 'C', 2: 'G', 3: 'T'}

    def __init__(self, rule: int = 1):
        """
        Initialize DNA Encoder with specified rule.

        Args:
            rule: Encoding rule number (1-8)
        """
        if rule not in range(1, 9):
            raise ValueError(f"Rule must be 1-8, got {rule}")

        self.rule = rule
        self.encoding = self.ENCODING_RULES[rule]
        # Create decoding dictionary (reverse of encoding)
        self.decoding = {v: k for k, v in self.encoding.items()}

    def pixel_to_dna(self, pixel: int) -> str:
        """
        Convert 8-bit pixel value to DNA sequence (4 nucleotides).

        Args:
            pixel: Integer value in [0, 255]

        Returns:
            DNA string of length 4
        """
        # Convert to 8-bit binary string
        binary = format(pixel, '08b')

        # Split into 4 pairs and encode
        dna = ''
        for i in range(0, 8, 2):
            pair = binary[i:i+2]
            dna += self.encoding[pair]

        return dna

    def dna_to_pixel(self, dna: str) -> int:
        """
        Convert DNA sequence back to pixel value.

        Args:
            dna: DNA string of length 4

        Returns:
            Integer value in [0, 255]
        """
        if len(dna) != 4:
            raise ValueError(f"DNA sequence must be length 4, got {len(dna)}")

        # Decode each nucleotide to binary pair
        binary = ''
        for nucleotide in dna:
            binary += self.decoding[nucleotide]

        return int(binary, 2)

    def dna_xor(self, dna1: str, dna2: str) -> str:
        """
        Perform DNA XOR operation.

        XOR table (based on numeric: A=0, C=1, G=2, T=3):
        Result = (num1 XOR num2)

        Args:
            dna1: First DNA sequence
            dna2: Second DNA sequence (key)

        Returns:
            XOR result DNA sequence
        """
        if len(dna1) != len(dna2):
            raise ValueError("DNA sequences must have same length")

        result = ''
        for n1, n2 in zip(dna1, dna2):
            num1 = self.DNA_TO_NUM[n1]
            num2 = self.DNA_TO_NUM[n2]
            xor_result = num1 ^ num2
            result += self.NUM_TO_DNA[xor_result]

        return result

    def dna_complement(self, dna: str) -> str:
        """
        Get DNA complement sequence.

        Args:
            dna: DNA sequence

        Returns:
            Complement sequence
        """
        return ''.join(self.COMPLEMENT[n] for n in dna)

    def dna_addition(self, dna1: str, dna2: str) -> str:
        """
        Perform DNA addition operation.

        Addition = (num1 + num2) mod 4

        Args:
            dna1: First DNA sequence
            dna2: Second DNA sequence

        Returns:
            Addition result DNA sequence
        """
        if len(dna1) != len(dna2):
            raise ValueError("DNA sequences must have same length")

        result = ''
        for n1, n2 in zip(dna1, dna2):
            num1 = self.DNA_TO_NUM[n1]
            num2 = self.DNA_TO_NUM[n2]
            add_result = (num1 + num2) % 4
            result += self.NUM_TO_DNA[add_result]

        return result

    def encrypt_pixel(self, pixel: int, key_pixel: int) -> int:
        """
        Encrypt a single pixel using DNA XOR.

        Args:
            pixel: Pixel value to encrypt [0, 255]
            key_pixel: Key pixel value [0, 255]

        Returns:
            Encrypted pixel value [0, 255]
        """
        pixel_dna = self.pixel_to_dna(pixel)
        key_dna = self.pixel_to_dna(key_pixel)
        encrypted_dna = self.dna_xor(pixel_dna, key_dna)
        return self.dna_to_pixel(encrypted_dna)

    def decrypt_pixel(self, encrypted_pixel: int, key_pixel: int) -> int:
        """
        Decrypt a single pixel using DNA XOR (XOR is self-inverse).

        Args:
            encrypted_pixel: Encrypted pixel value [0, 255]
            key_pixel: Key pixel value [0, 255]

        Returns:
            Decrypted pixel value [0, 255]
        """
        # XOR is self-inverse, so decryption is same as encryption
        return self.encrypt_pixel(encrypted_pixel, key_pixel)

    def encrypt_channel(self, channel: np.ndarray, key_sequence: np.ndarray) -> np.ndarray:
        """
        Encrypt entire channel using DNA XOR.

        Args:
            channel: 2D array of pixel values
            key_sequence: 1D array of key values (same size as flattened channel)

        Returns:
            Encrypted channel
        """
        flat_channel = channel.flatten()
        encrypted = np.zeros_like(flat_channel)

        for i in range(len(flat_channel)):
            encrypted[i] = self.encrypt_pixel(flat_channel[i], key_sequence[i])

        return encrypted.reshape(channel.shape)

    def decrypt_channel(self, encrypted_channel: np.ndarray, key_sequence: np.ndarray) -> np.ndarray:
        """
        Decrypt entire channel using DNA XOR.

        Args:
            encrypted_channel: 2D encrypted array
            key_sequence: 1D array of key values

        Returns:
            Decrypted channel
        """
        # XOR is self-inverse
        return self.encrypt_channel(encrypted_channel, key_sequence)


def test_dna_operations():
    """Test DNA encoding/decoding and operations."""
    print("Testing DNA Encoder...")

    encoder = DNAEncoder(rule=1)

    # Test pixel encoding/decoding
    test_pixel = 170  # Binary: 10101010
    dna = encoder.pixel_to_dna(test_pixel)
    recovered = encoder.dna_to_pixel(dna)
    print(f"  Pixel {test_pixel} → DNA '{dna}' → Pixel {recovered}")
    assert test_pixel == recovered, "Encoding/Decoding failed!"

    # Test XOR
    pixel1, pixel2 = 100, 200
    dna1 = encoder.pixel_to_dna(pixel1)
    dna2 = encoder.pixel_to_dna(pixel2)
    xor_result = encoder.dna_xor(dna1, dna2)
    print(f"  DNA XOR: '{dna1}' XOR '{dna2}' = '{xor_result}'")

    # Test encryption/decryption
    encrypted = encoder.encrypt_pixel(pixel1, pixel2)
    decrypted = encoder.decrypt_pixel(encrypted, pixel2)
    print(f"  Encrypt: {pixel1} → {encrypted}, Decrypt: {decrypted}")
    assert pixel1 == decrypted, "Encryption/Decryption failed!"

    # Test channel encryption
    test_channel = np.random.randint(0, 256, (4, 4), dtype=np.uint8)
    key_seq = np.random.randint(0, 256, 16, dtype=np.uint8)

    encrypted_channel = encoder.encrypt_channel(test_channel, key_seq)
    decrypted_channel = encoder.decrypt_channel(encrypted_channel, key_seq)

    if np.array_equal(test_channel, decrypted_channel):
        print("  Channel encryption/decryption: PASSED")
    else:
        print("  Channel encryption/decryption: FAILED")

    print("\nAll DNA tests completed!")


if __name__ == "__main__":
    test_dna_operations()
