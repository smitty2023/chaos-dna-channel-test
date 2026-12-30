"""
Enhanced DNA Encryption for Blue Channel (FIXED - LOSSLESS)
============================================================

Fixed version that uses only self-inverse operations for lossless encryption.

Changes from original:
- Replaced add/sub operations with XOR operations
- Use same encode/decode rules for consistency
- All operations are now self-inverse (XOR, complement)
"""

import numpy as np
from typing import Tuple


class EnhancedDNAEncryptionFixed:
    """
    Fixed DNA encryption that is guaranteed lossless.

    Uses only self-inverse operations:
    - XOR (self-inverse)
    - Complement (self-inverse)
    """

    # 8 valid DNA encoding rules
    DNA_RULES = {
        1: {'00': 'A', '01': 'C', '10': 'G', '11': 'T'},
        2: {'00': 'A', '01': 'G', '10': 'C', '11': 'T'},
        3: {'00': 'C', '01': 'A', '10': 'T', '11': 'G'},
        4: {'00': 'C', '01': 'T', '10': 'A', '11': 'G'},
        5: {'00': 'G', '01': 'A', '10': 'T', '11': 'C'},
        6: {'00': 'G', '01': 'T', '10': 'A', '11': 'C'},
        7: {'00': 'T', '01': 'C', '10': 'G', '11': 'A'},
        8: {'00': 'T', '01': 'G', '10': 'C', '11': 'A'}
    }

    # DNA XOR operation table (self-inverse)
    DNA_XOR = {
        ('A', 'A'): 'A', ('A', 'C'): 'C', ('A', 'G'): 'G', ('A', 'T'): 'T',
        ('C', 'A'): 'C', ('C', 'C'): 'A', ('C', 'G'): 'T', ('C', 'T'): 'G',
        ('G', 'A'): 'G', ('G', 'C'): 'T', ('G', 'G'): 'A', ('G', 'T'): 'C',
        ('T', 'A'): 'T', ('T', 'C'): 'G', ('T', 'G'): 'C', ('T', 'T'): 'A'
    }

    # DNA complement (self-inverse)
    DNA_COMPLEMENT = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}

    def __init__(self, x0: float = 0.1, mu: float = 3.99, rounds: int = 3):
        """Initialize enhanced DNA encryption."""
        if not (0 < x0 < 1):
            x0 = 0.1
        if not (3.57 < mu <= 4):
            mu = 3.99

        self.x0 = x0
        self.mu = mu
        self.rounds = rounds
        self._build_reverse_rules()

    def _build_reverse_rules(self):
        """Build reverse DNA encoding rules."""
        self.DNA_DECODE = {}
        for rule_num, rule in self.DNA_RULES.items():
            self.DNA_DECODE[rule_num] = {v: k for k, v in rule.items()}

    def _logistic_map(self, x: float) -> float:
        """Single logistic map iteration."""
        return self.mu * x * (1 - x)

    def generate_chaotic_sequence(self, length: int, skip: int = 100) -> np.ndarray:
        """Generate chaotic sequence using logistic map."""
        sequence = np.zeros(length)
        x = self.x0

        for _ in range(skip):
            x = self._logistic_map(x)

        for i in range(length):
            x = self._logistic_map(x)
            sequence[i] = x

        return sequence

    def _encode_to_dna(self, pixel_value: int, rule: int) -> str:
        """Encode a pixel value to DNA string."""
        binary = format(pixel_value, '08b')
        encoding = self.DNA_RULES[rule]

        dna = ''
        for i in range(0, 8, 2):
            dna += encoding[binary[i:i+2]]

        return dna

    def _decode_from_dna(self, dna: str, rule: int) -> int:
        """Decode DNA string to pixel value."""
        decoding = self.DNA_DECODE[rule]

        binary = ''
        for base in dna:
            binary += decoding[base]

        return int(binary, 2)

    def _dna_xor(self, dna1: str, dna2: str) -> str:
        """Apply DNA XOR operation."""
        result = ''
        for a, b in zip(dna1, dna2):
            result += self.DNA_XOR[(a, b)]
        return result

    def _dna_complement(self, dna: str) -> str:
        """Apply DNA complement operation."""
        return ''.join(self.DNA_COMPLEMENT[base] for base in dna)

    def _select_operation(self, chaotic_value: float) -> int:
        """Select DNA operation (all self-inverse)."""
        return int(chaotic_value * 4) % 4

    def _select_rule(self, chaotic_value: float) -> int:
        """Select DNA encoding rule (1-8)."""
        return int(chaotic_value * 8) % 8 + 1

    def encrypt_channel(self, channel: np.ndarray) -> np.ndarray:
        """Encrypt Blue channel using lossless DNA operations."""
        M, N = channel.shape
        total_pixels = M * N

        # Generate chaotic sequences
        seq_encode = self.generate_chaotic_sequence(total_pixels, skip=100)
        seq_key = self.generate_chaotic_sequence(total_pixels, skip=200)
        seq_ops = self.generate_chaotic_sequence(total_pixels * self.rounds, skip=300)

        flat = channel.flatten()

        # Step 1: Encode to DNA
        dna_encoded = []
        encode_rules = []

        for i in range(total_pixels):
            rule = self._select_rule(seq_encode[i])
            encode_rules.append(rule)
            dna_encoded.append(self._encode_to_dna(flat[i], rule))

        # Generate key DNA
        key_values = (seq_key * 256).astype(np.uint8)
        key_dna = []
        for i in range(total_pixels):
            rule = self._select_rule(seq_encode[(i + total_pixels // 2) % total_pixels])
            key_dna.append(self._encode_to_dna(key_values[i], rule))

        # Step 2: Multi-round DNA operations (ALL SELF-INVERSE)
        current_dna = dna_encoded.copy()

        for r in range(self.rounds):
            new_dna = []

            for i in range(total_pixels):
                op_idx = r * total_pixels + i
                op = self._select_operation(seq_ops[op_idx])

                # All operations are self-inverse for lossless encryption
                if op == 0:  # XOR with key
                    result = self._dna_xor(current_dna[i], key_dna[i])
                elif op == 1:  # Complement
                    result = self._dna_complement(current_dna[i])
                elif op == 2:  # XOR with shifted key
                    shifted_idx = (i + total_pixels // 3) % total_pixels
                    result = self._dna_xor(current_dna[i], key_dna[shifted_idx])
                else:  # XOR with double-shifted key
                    shifted_idx = (i + 2 * total_pixels // 3) % total_pixels
                    result = self._dna_xor(current_dna[i], key_dna[shifted_idx])

                new_dna.append(result)

            current_dna = new_dna

        # Step 3: Decode using SAME rules as encoding
        encrypted = np.zeros(total_pixels, dtype=np.uint8)
        for i in range(total_pixels):
            encrypted[i] = self._decode_from_dna(current_dna[i], encode_rules[i])

        return encrypted.reshape(M, N)

    def decrypt_channel(self, encrypted: np.ndarray) -> np.ndarray:
        """Decrypt Blue channel (exact reverse of encryption)."""
        M, N = encrypted.shape
        total_pixels = M * N

        # Generate same chaotic sequences
        seq_encode = self.generate_chaotic_sequence(total_pixels, skip=100)
        seq_key = self.generate_chaotic_sequence(total_pixels, skip=200)
        seq_ops = self.generate_chaotic_sequence(total_pixels * self.rounds, skip=300)

        flat = encrypted.flatten()

        # Step 1: Encode to DNA using same rules
        current_dna = []
        encode_rules = []
        for i in range(total_pixels):
            rule = self._select_rule(seq_encode[i])
            encode_rules.append(rule)
            current_dna.append(self._encode_to_dna(flat[i], rule))

        # Generate key DNA
        key_values = (seq_key * 256).astype(np.uint8)
        key_dna = []
        for i in range(total_pixels):
            rule = self._select_rule(seq_encode[(i + total_pixels // 2) % total_pixels])
            key_dna.append(self._encode_to_dna(key_values[i], rule))

        # Step 2: Reverse multi-round operations (same operations since all are self-inverse)
        for r in range(self.rounds - 1, -1, -1):
            new_dna = []

            for i in range(total_pixels):
                op_idx = r * total_pixels + i
                op = self._select_operation(seq_ops[op_idx])

                # All operations are self-inverse
                if op == 0:  # XOR with key
                    result = self._dna_xor(current_dna[i], key_dna[i])
                elif op == 1:  # Complement
                    result = self._dna_complement(current_dna[i])
                elif op == 2:  # XOR with shifted key
                    shifted_idx = (i + total_pixels // 3) % total_pixels
                    result = self._dna_xor(current_dna[i], key_dna[shifted_idx])
                else:  # XOR with double-shifted key
                    shifted_idx = (i + 2 * total_pixels // 3) % total_pixels
                    result = self._dna_xor(current_dna[i], key_dna[shifted_idx])

                new_dna.append(result)

            current_dna = new_dna

        # Step 3: Decode using same rules
        decrypted = np.zeros(total_pixels, dtype=np.uint8)
        for i in range(total_pixels):
            decrypted[i] = self._decode_from_dna(current_dna[i], encode_rules[i])

        return decrypted.reshape(M, N)


def test_dna_encryption_fixed():
    """Test fixed DNA encryption."""
    print("Testing FIXED DNA Encryption (Lossless)...")
    print("=" * 50)

    dna = EnhancedDNAEncryptionFixed(x0=0.1, mu=3.99, rounds=3)

    # Test lossless property
    test_channel = np.random.randint(0, 256, (64, 64), dtype=np.uint8)

    encrypted = dna.encrypt_channel(test_channel)
    decrypted = dna.decrypt_channel(encrypted)

    lossless = np.array_equal(test_channel, decrypted)
    diff_count = np.sum(test_channel != decrypted)

    print(f"\nLossless test:")
    print(f"  Match: {'PASS' if lossless else 'FAIL'}")
    print(f"  Pixels different: {diff_count}")

    # Check encryption quality
    pixel_change = np.sum(test_channel != encrypted) / test_channel.size * 100
    print(f"\nEncryption quality:")
    print(f"  Pixel change: {pixel_change:.2f}%")

    # Entropy
    def entropy(data):
        hist = np.histogram(data, bins=256, range=(0, 256))[0]
        hist = hist / hist.sum()
        hist = hist[hist > 0]
        return -np.sum(hist * np.log2(hist))

    print(f"  Original entropy: {entropy(test_channel):.4f}")
    print(f"  Encrypted entropy: {entropy(encrypted):.4f}")

    print("\n" + "=" * 50)
    print("Fixed DNA encryption test completed!")


if __name__ == "__main__":
    test_dna_encryption_fixed()
