"""
data.py - fixed, hashed sample manifest and image loaders.

Colour medical : MESSIDOR fundus, HAM10000 dermoscopy, Cataract fundus (35 images of the pooled
                 test set, stored pre-processed in test_images.pkl)
Colour natural : PlantVillage leaf photographs (non-medical reference)
Greyscale      : SARS-CoV-2 CT, CBIS-DDSM mammography, MIAS mammography, chest X-ray (30,
                 Kermany collection, pre-processed in test_images.pkl) - negative controls

Two preprocessing protocols:
  native : the file as stored (greyscale replicated to three channels, alpha dropped)
  p256   : longer side reduced to <= 256 px (Lanczos), then centre-cropped to a square
"""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import hashlib, json, os, pickle, random
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path((PKG + r''))
DS = Path(_os.environ.get('DATA_ROOT', str(ROOT / 'datasets')))   # one sub-folder per collection, see README
PKL = DS / 'test_images.pkl'

SOURCES = {
    'MESSIDOR':  {'kind': 'colour-medical', 'modality': 'fundus',
                  'glob': (DS / 'MESSIDOR', '*.png')},
    'HAM10000':  {'kind': 'colour-medical', 'modality': 'dermoscopy',
                  'glob': (DS / 'HAM10000', '*.jpg')},
    'Cataract':  {'kind': 'colour-medical', 'modality': 'fundus', 'pkl': 'retinal_backup'},
    'PlantVillage': {'kind': 'colour-natural', 'modality': 'leaf',
                  'glob': (DS / 'PlantVillage', '*/*.*')},
    'COVID-CT':  {'kind': 'greyscale', 'modality': 'CT',
                  'glob': (DS / 'COVID-CT', '*/*.png')},
    'CBIS-DDSM': {'kind': 'greyscale', 'modality': 'mammography',
                  'glob': (DS / 'CBIS-DDSM', '*/*.jpg')},
    'MIAS':      {'kind': 'greyscale', 'modality': 'mammography',
                  'glob': (DS / 'MIAS', '*.pgm')},
    'ChestXray': {'kind': 'greyscale', 'modality': 'X-ray', 'pkl': 'chest_xray'},
}

N_PER = {'MESSIDOR': 300, 'HAM10000': 300, 'PlantVillage': 300, 'COVID-CT': 300,
         'CBIS-DDSM': 300, 'MIAS': 100}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def build_manifest(seed=2026):
    rnd = random.Random(seed)
    man = {}
    for name, s in SOURCES.items():
        if 'glob' in s:
            d, pat = s['glob']
            files = sorted(str(p) for p in d.glob(pat) if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.pgm'))
            pick = sorted(rnd.sample(files, min(N_PER[name], len(files))))
            man[name] = {'available': len(files), 'items': [{'path': Path(p).relative_to(DS).as_posix(), 'sha256_16': sha(p)} for p in pick]}
        else:
            d = pickle.load(open(PKL, 'rb'))
            idx = [i for i, src in enumerate(d['sources']) if src == s['pkl']]
            man[name] = {'available': len(idx), 'items': [{'pkl_index': i} for i in idx]}
        man[name].update(kind=s['kind'], modality=s['modality'])
        print(name, man[name]['available'], '->', len(man[name]['items']))
    json.dump(man, open(ROOT / 'results/manifest.json', 'w'), indent=1)
    return man


_PK = None


def _pkl():
    global _PK
    if _PK is None:
        _PK = pickle.load(open(PKL, 'rb'))
    return _PK


def load(item, protocol='p256'):
    """Return uint8 HxWx3 array plus the native channel mode string."""
    if 'pkl_index' in item:
        a = np.asarray(_pkl()['images'][item['pkl_index']]).astype(np.uint8)
        return a, 'stored-preprocessed-RGB'          # stored already p256-processed
    im = Image.open(DS / item['path'])
    mode = im.mode
    if mode in ('I;16', 'I'):
        arr = np.asarray(im).astype(np.float64)
        im = Image.fromarray((255 * arr / max(arr.max(), 1)).astype(np.uint8))
    im = im.convert('RGB')
    if protocol == 'p256':
        w, h = im.size
        if max(w, h) > 256:
            s = 256 / max(w, h)
            im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
        w, h = im.size; m = min(w, h)
        im = im.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m))
    return np.asarray(im, dtype=np.uint8), mode


def manifest():
    return json.load(open(ROOT / 'results/manifest.json'))


if __name__ == '__main__':
    build_manifest()
