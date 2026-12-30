"""
cipherlab.py - matched family of chaos-based colour-image ciphers.

Two design factors are varied independently, everything else is shared:

  adaptation  A0 uniform     : one chaotic map, one parameter set, applied to R, G and B
              A1 key-adaptive: a different chaotic map per channel (logistic / sine / tent),
                               parameters from the key (Phase-2 style)
              A2 stat-adaptive: per-channel parameters derived from the plaintext channel's
                               mean, std and entropy, mixed with the key (premise taken literally);
                               the statistics travel as side information
              A3 modality-adaptive: parameter set selected by the modality label

  structure   S1 per-channel permutation + forward XOR-CBC   (pre-fix construction)
              S2 S1 + joint bidirectional modular-addition diffusion (the Phase-2 "fix")
              S3 S2 + two rounds of keyed S-box substitution + bidirectional diffusion

Controls:  KEYLESS  - bidirectional diffusion with an all-zero keystream (no secret at all)
           AES-CTR, ChaCha20, AES-CBC  - standard ciphers from the `cryptography` package

Every cipher exposes encrypt(img, nonce) and decrypt(ct, nonce, side) and is checked for
exact recovery in selftest().
"""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import hashlib
import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

MAPS = ('logistic', 'sine', 'tent')
LANES = 512
BURN = 64


# ---------------------------------------------------------------- key material
def h64(*parts) -> np.ndarray:
    """SHA-256 of the concatenated parts -> one 64-bit unsigned integer."""
    m = hashlib.sha256()
    for p in parts:
        m.update(p if isinstance(p, bytes) else str(p).encode())
    return int.from_bytes(m.digest()[:8], 'big')


def unit(x: int) -> float:
    return (x + 1) / (2 ** 64 + 2)


# ---------------------------------------------------------------- chaotic streams
def chaotic_stream(kind: str, param: float, seed_parts, n: int) -> np.ndarray:
    """Lane-parallel chaotic sequence in (0,1): LANES independent orbits seeded by SHA-256,
    iterated together and interleaved. Returns float64 array of length n."""
    steps = -(-n // LANES) + BURN
    x = np.array([unit(h64(*seed_parts, 'lane', i)) for i in range(LANES)])
    out = np.empty((steps, LANES))
    for t in range(steps):
        if kind == 'logistic':          # x <- r x (1-x),   r in [3.9, 4)
            x = param * x * (1.0 - x)
        elif kind == 'sine':            # x <- r sin(pi x) / 4 * 4 ,  r in [0.97, 1]
            x = param * np.sin(np.pi * x)
        elif kind == 'tent':            # skew tent with breakpoint p in (0.3, 0.7)
            x = np.where(x < param, x / param, (1.0 - x) / (1.0 - param))
        else:
            raise ValueError(kind)
        x = np.clip(x, 1e-12, 1 - 1e-12)
        out[t] = x
    return out[BURN:].reshape(-1)[:n]


def to_bytes(seq: np.ndarray) -> np.ndarray:
    """Map (0,1) floats to bytes using low-order mantissa bits (avoids the arcsine bias of int(256x))."""
    return (np.floor(seq * 2 ** 40).astype(np.int64) & 0xFF).astype(np.uint8)


def param_for(kind: str, u: float) -> float:
    if kind == 'logistic':
        return 3.9 + 0.0999 * u
    if kind == 'sine':
        return 0.97 + 0.0299 * u
    return 0.3 + 0.4 * u


# ---------------------------------------------------------------- primitives
def xor_cbc(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    return np.bitwise_xor.accumulate(x ^ k)


def xor_cbc_inv(y: np.ndarray, k: np.ndarray) -> np.ndarray:
    prev = np.concatenate(([0], y[:-1])).astype(np.uint8)
    return y ^ prev ^ k


def bidiffuse(flat: np.ndarray, k: np.ndarray) -> np.ndarray:
    s1 = flat.astype(np.int64) + k
    t = np.cumsum(s1) & 0xFF
    s2 = t + k
    return (np.cumsum(s2[::-1])[::-1] & 0xFF).astype(np.uint8)


def bidiffuse_inv(d: np.ndarray, k: np.ndarray) -> np.ndarray:
    d = d.astype(np.int64); k = k.astype(np.int64)
    t = np.empty_like(d)
    t[:-1] = (d[:-1] - k[:-1] - d[1:]) & 0xFF
    t[-1] = (d[-1] - k[-1]) & 0xFF
    f = np.empty_like(d)
    f[0] = (t[0] - k[0]) & 0xFF
    f[1:] = (t[1:] - k[1:] - t[:-1]) & 0xFF
    return f.astype(np.uint8)


def keyed_sbox(key: bytes, tag: str) -> np.ndarray:
    """Key-dependent byte bijection (Fisher-Yates driven by SHA-256 counter mode)."""
    rnd = []
    ctr = 0
    while len(rnd) < 255:
        rnd += list(hashlib.sha256(key + tag.encode() + ctr.to_bytes(4, 'big')).digest())
        ctr += 1
    s = np.arange(256, dtype=np.uint8)
    for i in range(255, 0, -1):
        j = rnd[255 - i] % (i + 1)
        s[i], s[j] = s[j], s[i]
    return s


# ---------------------------------------------------------------- channel statistics (A2)
def channel_stats(ch: np.ndarray):
    h = np.bincount(ch.ravel(), minlength=256) / ch.size
    nz = h[h > 0]
    return (round(float(ch.mean()), 2), round(float(ch.std()), 2), round(float(-(nz * np.log2(nz)).sum()), 3))


# ---------------------------------------------------------------- the family
class ChaosFamily:
    def __init__(self, key, adaptation: str = 'A0', structure: str = 'S2'):
        assert adaptation in ('A0', 'A0H', 'A1', 'A2', 'A3') and structure in ('S1', 'S2', 'S3')
        # a 64-byte bytes object is used as the master key directly (key-sensitivity tests)
        self.key = key if isinstance(key, bytes) and len(key) == 64 else hashlib.sha512(str(key).encode()).digest()
        self.A, self.S = adaptation, structure
        self.name = f'{adaptation}-{structure}'

    # per-channel map choice and parameter
    def _channel_cfg(self, c: int, side):
        if self.A == 'A0':
            # one map and one parameter for all channels; each channel has its own orbit (seed includes c),
            # as in every other level, so A0 differs from A1 only in map choice and parameter
            kind = 'logistic'; u = unit(h64(self.key, 'p', 'uniform'))
            seed = (self.key, 'ch-uniform', c)
        elif self.A == 'A0H':   # uniform, but keyed on a digest of the whole plaintext (control for A2)
            kind = 'logistic'; u = unit(h64(self.key, 'p', 'uniform', side['digest']))
            seed = (self.key, 'ch-uniform', c, side['digest'])
        elif self.A == 'A1':
            kind = MAPS[c]; u = unit(h64(self.key, 'p', c))
            seed = (self.key, 'ch', c)
        elif self.A == 'A2':
            kind = MAPS[c]; st = side['stats'][c]
            u = unit(h64(self.key, 'p', c, st))
            seed = (self.key, 'ch', c, st)
        else:  # A3
            kind = MAPS[c]; mod = side['modality']
            u = unit(h64(self.key, 'p', c, 'mod', mod))
            seed = (self.key, 'ch', c, 'mod', mod)
        return kind, param_for(kind, u), seed

    def _chaos_layer(self, ch: np.ndarray, c: int, side, inverse=False):
        n = ch.size
        kind, par, seed = self._channel_cfg(c, side)
        seq = chaotic_stream(kind, par, seed, 2 * n)
        perm = np.argsort(seq[:n], kind='stable')
        ks = to_bytes(seq[n:])
        if not inverse:
            return xor_cbc(ch.ravel()[perm], ks)
        x = xor_cbc_inv(ch.ravel(), ks)
        out = np.empty(n, dtype=np.uint8); out[perm] = x
        return out

    def _joint_ks(self, n, nonce, tag):
        return to_bytes(chaotic_stream('logistic', 3.99987, (self.key, tag, nonce), n)).astype(np.int64)

    def side_info(self, img, modality=None):
        if self.A == 'A2':
            return {'stats': [channel_stats(img[..., c]) for c in range(3)]}
        if self.A == 'A3':
            return {'modality': modality}
        if self.A == 'A0H':
            return {'digest': hashlib.sha256(img.tobytes()).hexdigest()[:32]}
        return {}

    def encrypt(self, img: np.ndarray, nonce: bytes = b'', side=None) -> np.ndarray:
        H, W, _ = img.shape
        side = side if side is not None else self.side_info(img)
        chans = [self._chaos_layer(img[..., c], c, side) for c in range(3)]
        flat = np.stack(chans, axis=1).reshape(-1)          # pixel-interleaved
        if self.S in ('S2', 'S3'):
            flat = bidiffuse(flat, self._joint_ks(flat.size, nonce, 'bd0'))
        if self.S == 'S3':
            for r in (1, 2):
                sb = keyed_sbox(self.key, f'sbox{r}')
                flat = bidiffuse(sb[flat], self._joint_ks(flat.size, nonce, f'bd{r}'))
        return flat.reshape(H, W, 3)

    def decrypt(self, ct: np.ndarray, nonce: bytes = b'', side=None) -> np.ndarray:
        H, W, _ = ct.shape
        flat = ct.reshape(-1).copy()
        if self.S == 'S3':
            for r in (2, 1):
                sb = keyed_sbox(self.key, f'sbox{r}'); inv = np.argsort(sb).astype(np.uint8)
                flat = inv[bidiffuse_inv(flat, self._joint_ks(flat.size, nonce, f'bd{r}'))]
        if self.S in ('S2', 'S3'):
            flat = bidiffuse_inv(flat, self._joint_ks(flat.size, nonce, 'bd0'))
        chans = flat.reshape(-1, 3)
        out = np.stack([self._chaos_layer(chans[:, c].copy(), c, side, inverse=True).reshape(H, W)
                        for c in range(3)], axis=2)
        return out


class Keyless:
    """Control: bidirectional diffusion with a zero keystream. Public, no secret."""
    name = 'KEYLESS'

    def __init__(self, key: str = ''):
        pass

    def side_info(self, img, modality=None):
        return {}

    def encrypt(self, img, nonce=b'', side=None):
        f = img.reshape(-1)
        return bidiffuse(f, np.zeros(f.size, np.int64)).reshape(img.shape)

    def decrypt(self, ct, nonce=b'', side=None):
        f = ct.reshape(-1)
        return bidiffuse_inv(f, np.zeros(f.size, np.int64)).reshape(ct.shape)


class Standard:
    """AES-256-CTR, ChaCha20 or AES-256-CBC (PKCS-free: image byte length padded with zeros)."""

    def __init__(self, key: str, mode: str):
        self.k = hashlib.sha256(key.encode()).digest()
        self.mode = mode
        self.name = mode

    def side_info(self, img, modality=None):
        return {}

    def _cipher(self, nonce):
        iv = hashlib.sha256(b'iv' + nonce).digest()[:16]
        if self.mode == 'AES-CTR':
            return Cipher(algorithms.AES(self.k), modes.CTR(iv))
        if self.mode == 'ChaCha20':
            return Cipher(algorithms.ChaCha20(self.k, iv), mode=None)
        return Cipher(algorithms.AES(self.k), modes.CBC(iv))

    def encrypt(self, img, nonce=b'', side=None):
        b = img.tobytes()
        pad = (-len(b)) % 16 if self.mode == 'AES-CBC' else 0
        e = self._cipher(nonce).encryptor()
        ct = e.update(b + b'\x00' * pad) + e.finalize()
        self._last_pad = pad
        return np.frombuffer(ct[:len(b)], dtype=np.uint8).reshape(img.shape).copy(), ct

    def decrypt(self, ct_full, nonce, shape):
        d = self._cipher(nonce).decryptor()
        pt = d.update(ct_full) + d.finalize()
        return np.frombuffer(pt[:int(np.prod(shape))], dtype=np.uint8).reshape(shape)


def family(key: str):
    """All twelve factorial variants for one key."""
    return {f'{a}-{s}': ChaosFamily(key, a, s) for a in ('A0', 'A0H', 'A1', 'A2', 'A3') for s in ('S1', 'S2', 'S3')}


def selftest():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (40, 56, 3), dtype=np.uint8)
    ok = True
    for name, c in family('selftest-key').items():
        side = c.side_info(img, modality='fundus')
        ct = c.encrypt(img, b'n1', side)
        good = np.array_equal(c.decrypt(ct, b'n1', side), img)
        ok &= good
        print(f'{name:7s} lossless={good}')
    k = Keyless(); print('KEYLESS lossless=', np.array_equal(k.decrypt(k.encrypt(img)), img))
    for m in ('AES-CTR', 'ChaCha20', 'AES-CBC'):
        s = Standard('selftest-key', m); ct, full = s.encrypt(img, b'n1')
        print(f'{m:8s} lossless=', np.array_equal(s.decrypt(full, b'n1', img.shape), img))
    return ok


if __name__ == '__main__':
    import time
    selftest()
    big = np.random.default_rng(1).integers(0, 256, (170, 170, 3), dtype=np.uint8)
    for n in ('A0-S1', 'A1-S2', 'A2-S3'):
        a, s = n.split('-'); c = ChaosFamily('t', a, s); sd = c.side_info(big, 'fundus')
        t = time.time(); c.encrypt(big, b'', sd); print(n, '170x170 enc s', round(time.time() - t, 3))
