"""Figure 4: NPCR by flipped bit-plane; Figure 5: bit-dependency matrices; Figure 6: attack example."""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import glob, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = (PKG + r'/results/')
F = (PKG + r'/figures/')
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 8})
df = pd.read_csv(R + 'exp2_security.csv')
crit = df.npcr_crit.median()

# ---------------- Figure 4
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.5), sharey=True)
styles = {'A0': ('k', 'o'), 'A0H': ('#7f7f7f', 'v'), 'A1': ('#c0392b', 's'), 'A2': ('#27ae60', '^'), 'A3': ('#2c5aa0', 'D')}
for ax, s in zip(axes[:3], ('S1', 'S2', 'S3')):
    for a, (col, mk) in styles.items():
        g = df[df.cipher == f'{a}-{s}']
        ax.plot(range(8), [g[f'npcr_b{b}'].mean() for b in range(8)], color=col, marker=mk, ms=3, lw=0.9, label=a)
    ax.axhline(crit, color='grey', ls=':', lw=0.7)
    ax.set_title({'S1': 'S1: permutation + XOR-CBC', 'S2': 'S2: + bidirectional diffusion', 'S3': 'S3: + keyed S-box rounds'}[s], fontsize=7.5)
    ax.set_xlabel('Flipped plaintext bit'); ax.set_xticks(range(8))
for c, (col, mk) in {'ORIG-P1': ('#8e44ad', 'o'), 'ORIG-P2': ('#d35400', 's'), 'KEYLESS': ('k', 'x'),
                     'AES-CTR': ('#2c5aa0', '^'), 'AES-CBC': ('#27ae60', 'v')}.items():
    g = df[df.cipher == c]
    axes[3].plot(range(8), [g[f'npcr_b{b}'].mean() for b in range(8)], color=col, marker=mk, ms=3, lw=0.9, label=c)
axes[3].axhline(crit, color='grey', ls=':', lw=0.7); axes[3].set_title('Original ciphers and controls', fontsize=7.5)
axes[3].set_xlabel('Flipped plaintext bit'); axes[3].set_xticks(range(8))
axes[0].set_ylabel('Mean NPCR (%)')
axes[0].legend(fontsize=6, frameon=False, loc='center left', bbox_to_anchor=(0.02, 0.58)); axes[3].legend(fontsize=5.8, frameon=False, loc='lower left', bbox_to_anchor=(0.0, 0.53))
fig.tight_layout()
fig.savefig(F + 'fig4_bitplanes.pdf', bbox_inches='tight'); fig.savefig(F + 'fig4_bitplanes.png', dpi=300, bbox_inches='tight')

# ---------------- Figure 5
show = ['ORIG-P2', 'A1-S2', 'A1-S3', 'AES-CTR']
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.1))
for ax, c in zip(axes, show):
    g = df[df.cipher == c]
    D = np.array([[g[f'dep_{b}_{o}'].mean() for o in range(8)] for b in range(8)])
    im = ax.imshow(D, vmin=0, vmax=0.5, cmap='Greys', origin='upper')
    ax.set_title(c, fontsize=8); ax.set_xticks(range(8)); ax.set_yticks(range(8)); ax.tick_params(labelsize=6)
    ax.set_xlabel('ciphertext bit', fontsize=7)
axes[0].set_ylabel('flipped plaintext bit', fontsize=7)
cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.02); cb.set_label('share of bytes changed', fontsize=7); cb.ax.tick_params(labelsize=6)
fig.savefig(F + 'fig5_dependency.pdf', bbox_inches='tight'); fig.savefig(F + 'fig5_dependency.png', dpi=300, bbox_inches='tight')

# ---------------- Figure 6
ex = [('ORIG-P2', 32), ('A1-S2', 32), ('A1-S3', 16)]
fig, axes = plt.subplots(3, 3, figsize=(4.6, 4.8))
for r, (c, side) in enumerate(ex):
    f = sorted(glob.glob(R + f'exp3_example_{c}_MESSIDOR_0_{side}.npz'))
    if not f:
        continue
    z = np.load(f[0])
    for k, (key, lab) in enumerate([('target', 'unknown plain image'), ('ct', 'ciphertext'), ('rec', 'attack output')]):
        axes[r, k].imshow(z[key], interpolation='nearest'); axes[r, k].set_xticks([]); axes[r, k].set_yticks([])
        if r == 0:
            axes[r, k].set_title(lab, fontsize=9.5)
    exact = np.array_equal(z['rec'], z['target'])
    acc = np.mean(np.unpackbits(z['rec']) == np.unpackbits(z['target']))
    axes[r, 0].set_ylabel(f'{c}\n{side}x{side}', fontsize=9.5)
    axes[r, 2].set_xlabel('exact recovery' if exact else f'bit accuracy {100*acc:.1f}%', fontsize=9)
fig.tight_layout()
fig.savefig(F + 'fig6_attack.pdf', bbox_inches='tight'); fig.savefig(F + 'fig6_attack.png', dpi=300, bbox_inches='tight')
print('ok')
