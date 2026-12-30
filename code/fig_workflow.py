"""Figure 1: study workflow - premise decomposition (H1-H3), experiments, and the five checks."""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 8.5})
fig, ax = plt.subplots(figsize=(7.2, 4.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 64); ax.axis('off')


def box(x, y, w, h, txt, fc='white', lw=0.9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=0.8', fc=fc, ec='black', lw=lw))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=8.3, weight='bold' if bold else 'normal', wrap=True)


def arrow(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', lw=0.8, color='black'))


box(30, 56, 40, 6.5, 'Channel-statistical premise\n"channel statistics should drive cipher design"', fc='#e8e8e8', bold=True)
cols = [(2, 'H1  Statistical heterogeneity\nR, G and B differ in\nsecurity-relevant statistics'),
        (35, 'H2  Security consequence\nadapting parameters per channel\n(or modality) improves security'),
        (68, 'H3  Evidential adequacy\nthe usual metric suite can\ndetect such an improvement')]
import pandas as pd
_d = pd.read_csv((PKG + r'/results/exp1_channel_metrics.csv'))
NIMG = _d.groupby('dataset').img.nunique().sum(); NDS = _d.dataset.nunique()
exps = [f'{NIMG:,} images, {NDS} datasets\nnative and 256-px protocols\nrepeated-measures tests,\nwithin-image permutation, TOST,\ngreyscale negative controls',
        '15 matched ciphers:\nadaptation (5) x structure (3);\n185 images; all 8 bit-planes;\nkey sensitivity; bit-dependency;\nchosen-plaintext attack',
        'keyless transform, AES-CTR\nand ChaCha20 as controls;\nconventional criteria applied\nto each; NIST SP 800-22\nmulti-sequence (100 x 1 Mbit)']
for (x, t), e in zip(cols, exps):
    box(x, 41, 30, 9.5, t)
    box(x, 22, 30, 15, e, fc='#f6f6f6')
    arrow(50, 56, x + 15, 50.6)
    arrow(x + 15, 41, x + 15, 37.1)
box(2, 3, 96, 14, '', fc='white', lw=1.1)
ax.text(50, 14.6, 'Reproducibility framework: checks applied to every pipeline (Table 3)', ha='center', fontsize=8.6, weight='bold')
checks = ['C1 degenerate\ndispersion', 'C2 re-execution\nfrom source', 'C3 differential\ncoverage', 'C4 key-space\naudit', 'C5 control\ncalibration']
for i, c in enumerate(checks):
    box(4.5 + i * 18.8, 4.5, 16.5, 7.2, c, fc='#e8e8e8')
for x in (17, 50, 83):
    arrow(x, 22, x, 17.2)
fig.savefig((PKG + r'/figures/fig1_workflow.pdf'), bbox_inches='tight')
fig.savefig((PKG + r'/figures/fig1_workflow.png'), dpi=300, bbox_inches='tight')
print('ok')
