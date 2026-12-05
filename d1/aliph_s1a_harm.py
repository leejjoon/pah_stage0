# Gate S1a: harmonic C-H stretch modes, DFT reference (aliph_s1a_ref.py) against MACE v8 + polar_v7 (mlmd_polar.py ref):
# scaled frequency, IR intensity and sp3-H share of the H motion per mode; summed aliphatic / aromatic intensity.
#   python aliph_s1a_harm.py     (paths: /var/tmp/jjlee-pah/spherex_s1/s1a/{aimd,mlmd_final}/ref_*.npz)
import numpy as np, sys
S="/var/tmp/jjlee-pah/spherex_s1/s1a"
for m in ("M1","H2"):
  for q in (0,1):
    r={}
    for k,d in (("DFT",f"{S}/aimd"),("ML",f"{S}/mlmd_final")):
        z=np.load(f"{d}/ref_C18H12_2355_{m}_q{q}.npz"); sym=[str(s) for s in z["symbols"]]; P=z["pos"]; n=len(sym)
        D=np.linalg.norm(P[:,None]-P[None],axis=-1)
        nb=[sum(1 for j in range(n) if j!=i and D[i,j]<(1.2 if "H" in (sym[i],sym[j]) else 1.75)) for i in range(n)]
        sp3=[j for j in range(n) if sym[j]=="H" and nb[min((i for i in range(n) if sym[i]=="C"),key=lambda i:D[i,j])]==4]
        Hs=[j for j in range(n) if sym[j]=="H"]
        wn=z["wn"]*0.9578; L=z["L"].reshape(3*n,-1); sel=np.where(wn>2700)[0]; rows=[]
        for i in sel:
            v=L[:,i].reshape(n,3); w=(v**2).sum(1); f=w[sp3].sum()/w[Hs].sum()
            rows.append((wn[i],z["I"][i],f))
        r[k]=rows
    print(f"== {m} q{q}   (scaled wn, I km/mol, sp3-H fraction)")
    for a,b in zip(r["DFT"],r["ML"]):
        print(f"  DFT {a[0]:7.1f} {a[1]:6.1f} {a[2]:4.2f}   ML {b[0]:7.1f} {b[1]:6.1f} {b[2]:4.2f}   dwn {b[0]-a[0]:+6.1f}")
    for k in r:
        al=[x for x in r[k] if x[2]>0.5]; ar=[x for x in r[k] if x[2]<=0.5]
        print(f"  {k}: aliphatic sum I {sum(x[1] for x in al):6.1f} (mean wn {np.average([x[0] for x in al],weights=[x[1]+1e-9 for x in al]):.1f}), aromatic sum I {sum(x[1] for x in ar):6.1f}")
