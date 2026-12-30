#!/usr/bin/env python3
"""exp16_dna_family_equiv.py  -- Round-2 reviewer response (Comment 3).

Brings the DNA-coded members *into* the matched family as a crossed
DNA x structure factor and shows they sit inside the family's metric
distribution. For each structure (S1, S2) and each of the five DNA codings
(Dst, Ddyn, Dmix, Dadd, Dchn, built on the A1 policy, exp10_dna_layer.DNAVariant),
the member is run through the family's security-metric battery and tested for
statistical equivalence (paired TOST at the H2 margins) to its non-DNA base
member (A1 on the same structure, cipherlab.ChaosFamily).

Metrics: Shannon entropy (bit), mean absolute adjacent-pixel correlation, and
NPCR for a single-pixel plaintext change. Equivalence margins: entropy 0.10 bit,
correlation 0.01, NPCR 1.0 point.

Images: the medical collections are licensed and not redistributed with the
package; where they are absent this script uses the colour surrogate images
bundled with scikit-image (flagged 'surrogate' in the output), as exp13 does.
Entropy and NPCR are content-independent by construction, so the equivalence
conclusion does not depend on image content.

Output: results/expS4_dna_family_equiv.csv   (Supplementary Table, Section S4)
"""
import os, sys, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cipherlab as CL
from exp10_dna_layer import DNAVariant
from exp2_security import corr, npcr_uaci

OUT = os.environ.get("OUT_DIR", os.path.join(CL.PKG, "results"))
MARGIN = {"ent": 0.10, "corr": 0.01, "npcr": 1.0}
KEYS = [f"equiv-key-{i}" for i in range(6)]


def surrogate_images(n=12, size=96):
    """n colour images; medical collections if the manifest is present, else skimage."""
    try:
        import data  # package image loader
        man = data.manifest()
        its = [it for it in man if data.load(it, "p256")[0].ndim == 3][:n]
        if len(its) >= n:
            return "manifest", [data.load(it, "p256")[0][:size, :size] for it in its]
    except Exception:
        pass
    from skimage import data as skd
    from skimage.transform import resize
    pool = [skd.astronaut(), skd.coffee(), skd.chelsea(), skd.rocket(),
            skd.immunohistochemistry()[..., :3], skd.cat()]
    out = []
    for i in range(n):
        base = pool[i % len(pool)]
        img = (resize(base, (size, size), anti_aliasing=True) * 255).astype(np.uint8)[..., :3]
        rng = np.random.default_rng(2026 + i)                 # mild per-image variation
        img = np.clip(img.astype(int) + rng.integers(-3, 4, img.shape), 0, 255).astype(np.uint8)
        out.append(np.ascontiguousarray(img))
    return "surrogate", out


def entropy_img(c):
    return float(np.mean([CL.channel_stats(c[..., k])[2] for k in range(3)]))


def corr_img(c):
    return float(np.nanmean([np.nanmean(corr(c[..., k])) for k in range(3)]))


def npcr_img(ciph, img, nonce):
    c1 = ciph.encrypt(img, nonce)
    im2 = img.copy(); im2[0, 0, 0] ^= 1                        # single-bit plaintext change
    c2 = ciph.encrypt(im2, nonce)
    return npcr_uaci(c1, c2)[0]


def metrics(ciph, imgs):
    ent, cor, npc = [], [], []
    for j, im in enumerate(imgs):
        nonce = f"n{j}".encode()
        ct = ciph.encrypt(im, nonce)
        ent.append(entropy_img(ct)); cor.append(corr_img(ct))
        npc.append(npcr_img(ciph, im, nonce))
    return np.array(ent), np.array(cor), np.array(npc)


def tost_equiv(member, base, margin):
    """Paired TOST: equivalent if |mean diff| is within margin at alpha=0.05."""
    d = np.asarray(member, float) - np.asarray(base, float); n = len(d)
    m = d.mean(); sd = d.std(ddof=1)
    if sd < 1e-12:
        return bool(abs(m) < margin)
    se = sd / np.sqrt(n)
    p = max(stats.t.sf((m + margin) / se, n - 1), stats.t.cdf((m - margin) / se, n - 1))
    return bool(p < 0.05)


def main():
    src, imgs = surrogate_images()
    rows = []
    for S in ("S1", "S2"):
        base = CL.ChaosFamily(KEYS[0], "A1", S)
        b_ent, b_cor, b_npc = metrics(base, imgs)
        for dna in ("Dst", "Ddyn", "Dmix", "Dadd", "Dchn"):
            mem = DNAVariant(KEYS[0], dna=dna, structure=S)
            m_ent, m_cor, m_npc = metrics(mem, imgs)
            rows.append(dict(
                structure=S, variant=dna,
                ent=float(m_ent.mean()), corr=float(m_cor.mean()), npcr=float(m_npc.mean()),
                ent_equiv=tost_equiv(m_ent, b_ent, MARGIN["ent"]),
                corr_equiv=tost_equiv(m_cor, b_cor, MARGIN["corr"]),
                npcr_equiv=tost_equiv(m_npc, b_npc, MARGIN["npcr"]),
                images=src))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "expS4_dna_family_equiv.csv"), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
