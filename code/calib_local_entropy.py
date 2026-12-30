"""Monte-Carlo acceptance interval for the local Shannon entropy (k=30 blocks, 1936 bytes each) of ideal random bytes."""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import numpy as np, json
rng=np.random.default_rng(7); v=[]
for _ in range(20000):
    x=rng.integers(0,256,(30,1936))
    e=0
    for row in x:
        h=np.bincount(row,minlength=256)/1936.; h=h[h>0]; e+=-(h*np.log2(h)).sum()
    v.append(e/30)
v=np.array(v); r=dict(mean=float(v.mean()),sd=float(v.std()),lo_2_5=float(np.quantile(v,0.025)),hi_97_5=float(np.quantile(v,0.975)),n_sim=len(v))
print(r); json.dump(r,open((PKG + r'/results/local_entropy_calibration.json'),'w'),indent=1)
