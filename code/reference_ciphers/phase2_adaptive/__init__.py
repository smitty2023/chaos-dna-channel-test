"""
Phase 2: Channel-Adaptive Encryption
======================================

Implements channel-specific encryption:
- Red channel: Spatiotemporal CML (Coupled Map Lattice)
- Green channel: STC (Sine-Tent-Cosine) hybrid map
- Blue channel: Enhanced DNA encoding and operations
"""

from .adaptive_encryptor import ChannelAdaptiveEncryptor, ChannelAdaptiveEncryptorNoHash
from .adaptive_encryptor_improved import (
    ChannelAdaptiveEncryptorImproved,
    ChannelAdaptiveEncryptorImprovedNoHash,
)
from .cml_encryption import CMLEncryption
from .stc_encryption import STCEncryption
from .dna_encryption import EnhancedDNAEncryption
from .dna_encryption_fixed import EnhancedDNAEncryptionFixed
from .comparison_framework import BaselineAdaptiveComparison

__all__ = [
    'ChannelAdaptiveEncryptor',
    'ChannelAdaptiveEncryptorNoHash',
    'ChannelAdaptiveEncryptorImproved',
    'ChannelAdaptiveEncryptorImprovedNoHash',
    'CMLEncryption',
    'STCEncryption',
    'EnhancedDNAEncryption',
    'EnhancedDNAEncryptionFixed',
    'BaselineAdaptiveComparison'
]
