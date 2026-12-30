"""Variance decomposition on subsets: pure channel/modality policies (A0, A1, A3); within S3 only;
plaintext-keyed pair (A0H vs A2)."""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import json, numpy as np, pandas as pd
from statsmodels.stats.anova import AnovaRM
R=(PKG + r'/results/')
df=pd.read_csv(R+'exp2_security.csv'); df['npcr_min']=df[[f'npcr_b{b}' for b in range(8)]].min(axis=1)
f=df[df.cipher.str.match(r'^A[0-9]')].copy(); f['A']=f.cipher.str.split('-').str[0]; f['S']=f.cipher.str.split('-').str[1]
f['subject']=f.dataset+'_'+f.img.astype(str)
out={}
def an(d,within,m):
    t=AnovaRM(d,m,'subject',within=within).fit().anova_table
    return {k:dict(F=float(r['F Value']),df1=float(r['Num DF']),df2=float(r['Den DF']),p=float(r['Pr > F']),
            eta_p=float(r['F Value']*r['Num DF']/(r['F Value']*r['Num DF']+r['Den DF']))) for k,r in t.iterrows()}
for m in ['npcr_b0','npcr_min','uaci_b0']:
    out[f'pure_{m}']=an(f[f.A.isin(['A0','A1','A3'])],['A','S'],m)
    out[f'S3only_{m}']=an(f[f.S=='S3'],['A'],m)
    print(m,'pure:',{k:(round(v['eta_p'],3),f"{v['p']:.1e}") for k,v in out[f'pure_{m}'].items()},'| S3 only:',{k:(round(v['eta_p'],4),f"{v['p']:.2f}") for k,v in out[f'S3only_{m}'].items()})
cell=f.groupby(['S','A'])[['npcr_b0','npcr_min','uaci_b0']].mean().round(4); print(cell)
cell.to_csv(R+'exp2_cells.csv'); json.dump(out,open(R+'exp2_subsets.json','w'),indent=1)
