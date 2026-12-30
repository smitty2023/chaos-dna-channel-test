"""
exp10_dna_layer.py - does DNA coding change the T-function argument?  (Revision, R2-1 and R2-4)

The matched family (cipherlab.py) has no DNA layer. This script adds one, in five forms that cover
the DNA constructions of the chaos-DNA literature, inserts it after the per-channel permutation of
A1-S1 and A1-S2, and measures for each cipher
  * bit-level downward dependency T (0 = bit-level T-function, Section 3.2 of the manuscript),
  * pair-level downward dependency T2 (0 = T-function over 2-bit DNA digits),
  * mean NPCR for a bit-0 and a bit-7 flip,
  * exact recovery by the bit-plane attack (Section 3.5) and by the pair-plane attack
    (the same attack run on 2-bit planes: 2N+1 chosen plaintexts per plane, GF(2) elimination),
    and, for S2, by the pair-plane attack after the public linear part of the modular-addition
    diffusion has been removed (exp12_attack_scale.strip_bidiffuse; leaves x + e, e constant).

DNA layer variants (rule = one of the 8 complementary encoding rules, A=0 C=1 G=2 T=3 numerically):
  Dst   one key-derived rule for every pixel; DNA XOR with a chaotic key byte
  Ddyn  per-pixel rule from the chaotic sequence; per pixel one of {XOR key, complement,
        XOR shifted key}, three rounds; decode with the encode rule (as in ORIG-P2)
  Dmix  per-pixel encode rule and an independent per-pixel decode rule; DNA XOR with key
  Dadd  per-pixel rule; DNA addition mod 4 of a chaotic key byte; decode with the encode rule
  Dchn  as Dadd, but the second operand is the previous output pixel (DNA-level chaining)
All rule, operation and key choices depend only on the key, as in the literature.

Plaintexts are uniform random (dependency, NPCR) and random 8x8x3 images (attack): the properties
measured are algebraic and do not depend on image content.
"""
import os, sys, time, json
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cipherlab as CL
from exp3_attack import gf2_solve
from exp12_attack_scale import strip_bidiffuse

OUT = os.environ.get('OUT_DIR', os.path.join(CL.PKG, 'results'))

RULES = [{'00': 'A', '01': 'C', '10': 'G', '11': 'T'}, {'00': 'A', '01': 'G', '10': 'C', '11': 'T'},
         {'00': 'C', '01': 'A', '10': 'T', '11': 'G'}, {'00': 'C', '01': 'T', '10': 'A', '11': 'G'},
         {'00': 'G', '01': 'A', '10': 'T', '11': 'C'}, {'00': 'G', '01': 'T', '10': 'A', '11': 'C'},
         {'00': 'T', '01': 'C', '10': 'G', '11': 'A'}, {'00': 'T', '01': 'G', '10': 'C', '11': 'A'}]
NUM = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
# sigma_r : 2-bit value -> numeric base value; extended to bytes pair by pair
SIG = np.array([[NUM[r[format(v, '02b')]] for v in range(4)] for r in RULES])
SIGI = np.argsort(SIG, axis=1)


def byte_lut(t):
    """Apply a 4-entry table t to each of the four 2-bit digits of every byte."""
    x = np.arange(256)
    return sum(t[(x >> (2 * k)) & 3] << (2 * k) for k in range(4)).astype(np.uint8)


ENC = np.stack([byte_lut(SIG[r]) for r in range(8)])          # encode under rule r
DEC = np.stack([byte_lut(SIGI[r]) for r in range(8)])         # decode under rule r
_x = np.arange(256)
ADD4 = np.zeros((256, 256), np.uint8)                          # digit-wise addition mod 4
SUB4 = np.zeros((256, 256), np.uint8)
for k in range(4):
    a = (_x[:, None] >> (2 * k)) & 3; b = (_x[None, :] >> (2 * k)) & 3
    ADD4 |= (((a + b) & 3) << (2 * k)).astype(np.uint8)
    SUB4 |= (((a - b) & 3) << (2 * k)).astype(np.uint8)
COMP = 0xFF                                                    # complement A<->T, C<->G is XOR 11 per digit


def check_rules():
    """All 8 rules are affine over GF(2)^2 with linear part identity or bit swap (proof in Supplement S2)."""
    out = []
    for r in range(8):
        s = SIG[r]; c = s[0]
        lin = [s[v] ^ c for v in range(4)]
        affine = all(lin[a ^ b] == lin[a] ^ lin[b] for a in range(4) for b in range(4))
        out.append(dict(rule=r + 1, table=list(map(int, s)), affine=affine,
                        linear_part='identity' if lin[1] == 1 and lin[2] == 2 else ('swap' if lin[1] == 2 else 'other'),
                        complement_preserving=all(s[v ^ 3] == s[v] ^ 3 for v in range(4))))
    return out


class DNAVariant(CL.ChaosFamily):
    def __init__(self, key, dna='Ddyn', structure='S2'):
        super().__init__(key, 'A1', structure)
        self.dna = dna; self.name = f'{dna}-{structure}'

    def _dna_streams(self, c, n):
        kind, par, seed = self._channel_cfg(c, {})
        s = CL.chaotic_stream(kind, par, seed + ('dna',), 6 * n)
        rule_e = (np.floor(s[:n] * 8).astype(int)) % 8
        rule_d = (np.floor(s[n:2 * n] * 8).astype(int)) % 8
        key = CL.to_bytes(s[2 * n:3 * n])
        ops = (np.floor(s[3 * n:6 * n] * 3).astype(int) % 3).reshape(3, n)
        if self.dna == 'Dst':
            rule_e = np.full(n, CL.h64(self.key, 'dna-rule', c) % 8); rule_d = rule_e
        elif self.dna != 'Dmix':
            rule_d = rule_e
        key_rule = np.roll(rule_e, n // 2)
        return rule_e, rule_d, key, key_rule, ops

    def _dna(self, x, c, inverse=False):
        n = x.size
        re, rd, key, kr, ops = self._dna_streams(c, n)
        kd = ENC[kr, key]                                     # key byte in the DNA (numeric) domain
        if not inverse:
            d = ENC[re, x]
            if self.dna in ('Dst', 'Dmix'):
                d = d ^ kd
            elif self.dna == 'Ddyn':
                for r in range(3):
                    sh = np.where(ops[r] == 0, kd, np.where(ops[r] == 1, COMP, np.roll(kd, -(n // 3))))
                    d = d ^ sh
            elif self.dna == 'Dadd':
                d = ADD4[d, kd]
            elif self.dna == 'Dchn':
                out = np.empty(n, np.uint8); prev = 0
                for i in range(n):
                    prev = ADD4[ADD4[d[i], kd[i]], prev]; out[i] = prev
                d = out
            return DEC[rd, d]
        d = ENC[rd, x]
        if self.dna in ('Dst', 'Dmix'):
            d = d ^ kd
        elif self.dna == 'Ddyn':
            for r in (2, 1, 0):
                sh = np.where(ops[r] == 0, kd, np.where(ops[r] == 1, COMP, np.roll(kd, -(n // 3))))
                d = d ^ sh
        elif self.dna == 'Dadd':
            d = SUB4[d, kd]
        elif self.dna == 'Dchn':
            prev = np.concatenate(([0], d[:-1])).astype(np.uint8)
            d = SUB4[SUB4[d, prev], kd]
        return DEC[re, d]

    def _chaos_layer(self, ch, c, side, inverse=False):
        n = ch.size
        kind, par, seed = self._channel_cfg(c, side)
        seq = CL.chaotic_stream(kind, par, seed, 2 * n)
        perm = np.argsort(seq[:n], kind='stable'); ks = CL.to_bytes(seq[n:])
        if not inverse:
            return CL.xor_cbc(self._dna(ch.ravel()[perm], c), ks)
        x = self._dna(CL.xor_cbc_inv(ch.ravel(), ks), c, inverse=True)
        out = np.empty(n, np.uint8); out[perm] = x
        return out


def dependency(enc, shape, rng, trials=60):
    """D[b,o]: share of output bytes whose bit o changes when bit b of one input byte flips."""
    D = np.zeros((8, 8)); npcr = np.zeros(8)
    for _ in range(trials):
        m = rng.integers(0, 256, shape, dtype=np.uint8); c0 = enc(m)
        pos = tuple(int(rng.integers(s)) for s in shape)
        for b in range(8):
            m2 = m.copy(); m2[pos] ^= np.uint8(1 << b); d = enc(m2) ^ c0
            D[b] += [((d >> o) & 1).mean() for o in range(8)]; npcr[b] += 100 * (d != 0).mean()
    D /= trials; npcr /= trials
    T = np.mean([D[b, o] for b in range(8) for o in range(b)])
    # pair level: flip a bit of digit k, look at output digits below k
    T2 = np.mean([D[b, o] for b in range(8) for o in range(8) if o // 2 < b // 2])
    return D, T, T2, npcr


def plane_attack(enc, target_ct, shape, width):
    """Recover planes of `width` bits (1 = bit-plane attack, 2 = pair-plane attack)."""
    N = int(np.prod(shape)); known = np.zeros(N, np.uint8); q = 0
    for j in range(0, 8, width):
        bits = list(range(j, j + width))
        def planes(a): return np.concatenate([((a.reshape(-1) >> b) & 1) for b in bits]).astype(np.uint8)
        v0 = planes(enc(known.reshape(shape))); q += 1
        A = np.empty((width * N, width * N), np.uint8); col = 0
        for b in bits:
            for i in range(N):
                x = known.copy(); x[i] |= np.uint8(1 << b)
                A[:, col] = planes(enc(x.reshape(shape))) ^ v0; col += 1; q += 1
        u, _ = gf2_solve(A, planes(target_ct) ^ v0)
        for t, b in enumerate(bits):
            known |= (u[t * N:(t + 1) * N] << b).astype(np.uint8)
    return known.reshape(shape), q


def main():
    rng = np.random.default_rng(2026)
    rules = check_rules()
    json.dump(rules, open(os.path.join(OUT, 'exp10_dna_rules.json'), 'w'), indent=1)
    print(pd.DataFrame(rules).to_string())
    rows = []
    for s in ('S1', 'S2'):
        for v in ('Dst', 'Ddyn', 'Dmix', 'Dadd', 'Dchn'):
            ciph = DNAVariant('dna-revision-key', v, s)
            enc = lambda m: ciph.encrypt(m, b'', {})
            m = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
            lossless = bool(np.array_equal(ciph.decrypt(enc(m), b'', {}), m))
            D, T, T2, npcr = dependency(enc, (32, 32, 3), rng)
            res = dict(cipher=ciph.name, lossless=lossless, T_bit=T, T_pair=T2, npcr_b0=npcr[0], npcr_b7=npcr[7],
                       npcr_min=npcr.min())
            for k in range(3):                      # attack three random 8x8 crops
                tgt = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8); ct = enc(tgt)
                attacks = [(1, 'bitplane', enc, ct), (2, 'pairplane', enc, ct)]
                if s == 'S2':
                    st = lambda m: strip_bidiffuse(enc(m)).reshape(m.shape)
                    attacks.append((2, 'strippair', st, strip_bidiffuse(ct).reshape(ct.shape)))
                for width, lab, e_, ct_ in attacks:
                    t0 = time.time(); rec, q = plane_attack(e_, ct_, tgt.shape, width)
                    res[f'{lab}_exact_{k}'] = bool(np.array_equal(rec, tgt))
                    res[f'{lab}_bits_{k}'] = float(np.mean(np.unpackbits(rec) == np.unpackbits(tgt)))
                    res[f'{lab}_queries'] = q; res[f'{lab}_s_{k}'] = time.time() - t0
            res['dep_matrix'] = json.dumps(np.round(D, 4).tolist())
            rows.append(res)
            print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in res.items() if k != 'dep_matrix'}, flush=True)
    df = pd.DataFrame(rows)
    for lab in ('bitplane', 'pairplane', 'strippair'):
        if f'{lab}_exact_0' not in df:
            continue
        ok = df[f'{lab}_exact_0'].notna()
        df[f'{lab}_exact'] = np.where(ok, df[[f'{lab}_exact_{k}' for k in range(3)]].fillna(False).sum(axis=1).astype(int).astype(str) + '/3', 'n/a')
        df[f'{lab}_bits'] = df[[f'{lab}_bits_{k}' for k in range(3)]].mean(axis=1)
    df.to_csv(os.path.join(OUT, 'exp10_dna_layer.csv'), index=False)
    print(df[['cipher', 'lossless', 'T_bit', 'T_pair', 'npcr_b0', 'npcr_b7', 'bitplane_exact', 'bitplane_bits',
              'pairplane_exact', 'pairplane_bits', 'strippair_exact', 'strippair_bits']].round(4).to_string())


if __name__ == '__main__':
    main()
