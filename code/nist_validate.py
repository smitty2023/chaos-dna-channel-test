"""Validate nist.py (corrected copy) against the worked examples of NIST SP 800-22 Rev 1a."""
import os as _os
PKG = _os.environ.get('PKG_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import sys, numpy as np, mpmath, json
sys.path.insert(0, (PKG + r'/code'))
import nist as N
b=lambda s: np.array([int(c) for c in s],dtype=np.uint8)
E100='1100100100001111110110101010001000100001011010001100001000110100110001001100011001100010100010111000'
L128='11001100000101010110110001001100111000000000001001001101010100010001001111010110100000001101011111001100111001101101100010110010'
def const_bits(name, n):
    mpmath.mp.prec=n+64
    x={'e':mpmath.e,'pi':mpmath.pi}[name]
    ip=int(x); frac=x-ip
    v=int(mpmath.floor(frac*mpmath.mpf(2)**n))
    s=bin(ip)[2:]+bin(v)[2:].zfill(n)
    return s
res=[]
def chk(name,v,ref,tol=5e-4):
    ok=abs(v-ref)<tol; res.append((name,v,ref,ok)); print(f'{name:38s} got {v:.6f} ref {ref:.6f} {"OK" if ok else "MISMATCH"}')
chk('Frequency 2.1.8',N.frequency_test(b(E100)),0.109599)
chk('Frequency 2.1.4 (n=10)',N.frequency_test(b('1011010101')),0.527089)
chk('Block Frequency 2.2.8 M=10',N.block_frequency_test(b(E100),M=10),0.706438)
chk('Block Frequency 2.2.4 M=3',N.block_frequency_test(b('0110011010'),M=3),0.801252)
chk('Runs 2.3.8',N.runs_test(b(E100)),0.500798)
chk('Runs 2.3.4 (n=10)',N.runs_test(b('1001101011')),0.147232)
chk('Longest Run 2.4.8',N.longest_run_test(b(L128)),0.180609)
chk('FFT 2.6.4 (n=10)',N.fft_test(b('1001010011')),0.029523)
chk('FFT 2.6.8 (n=100)',N.fft_test(b(E100)),0.168669)
chk('CuSum fwd 2.13.8',N.cumulative_sums_test(b(E100),'forward'),0.219194)
chk('CuSum bwd 2.13.8',N.cumulative_sums_test(b(E100),'backward'),0.114866)
chk('CuSum fwd 2.13.4 (n=10)',N.cumulative_sums_test(b('1011010111'),'forward'),0.4116588)
chk('ApEn 2.12.8 m=2',N.approximate_entropy_test(b(E100),m=2),0.235301)
chk('ApEn 2.12.4 m=3 (n=10)',N.approximate_entropy_test(b('0100110101'),m=3),0.261961)
p1,p2=N.serial_test(b('0011011101'),m=3)
chk('Serial 2.11.4 m=3 P1',p1,0.808792); chk('Serial 2.11.4 m=3 P2',p2,0.670320)
for src in ('e','pi'):
    s=const_bits(src,1_000_000+8)
    for off in (0,1,2):
        bits=b(s[off:off+1_000_000]); n0=int((bits==0).sum())
        if n0==499971:
            p1,p2=N.serial_test(bits,m=2); print('1e6-bit source',src,'offset',off,'#0s',n0)
            chk('Serial 2.11.8 (1e6 bits of e) P1',p1,0.843764); chk('Serial 2.11.8 P2',p2,0.561915)
json.dump([dict(test=a,got=float(v),ref=r,ok=bool(o)) for a,v,r,o in res],open((PKG + r'/results/nist_validation.json'),'w'),indent=1)
