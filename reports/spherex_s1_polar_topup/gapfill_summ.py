import json, numpy as np, sys, re
d=json.load(open(sys.argv[1]))
def carrier(k):
    if "_M" in k: return "methyl"
    if "_H2t" in k: return "H2t(CH+CH2)"
    if "_H2_" in k: return "H2(CH2CH2)"
    return "PAHdb superH"
rows=[]
for k,v in d.items():
    rows.append((carrier(k), v["charge"], v["n_C"], k, v))
def st(x):
    x=np.array([y for y in x if y is not None and np.isfinite(y)]); 
    return f"{np.median(x):5.2f} [{np.percentile(x,10):5.2f}-{np.percentile(x,90):5.2f}]" if len(x) else "  -  "
print(f"{'carrier':14s} q  n   C range | model/DFT median [p10-p90]: CH aliph       CH arom          6.2              11.2            | aliph share DFT -> model (median)")
for c in ("methyl","H2(CH2CH2)","H2t(CH+CH2)","PAHdb superH"):
    for q in (0,1):
        s=[r for r in rows if r[0]==c and r[1]==q]
        if not s: continue
        g=lambda key: [r[4][f"model_{key}"]/r[4][f"dft_{key}"] if r[4][f"dft_{key}"]>0.5 else None for r in s]
        print(f"{c:14s} {q} {len(s):3d} {min(r[2] for r in s):3d}-{max(r[2] for r in s):3d} | {st(g('CH_aliph'))}  {st(g('CH_arom'))}  {st(g('6.2'))}  {st(g('11.2'))} | {np.median([r[4]['aliph_share_dft'] for r in s]):.2f} -> {np.median([r[4]['aliph_share_model'] for r in s]):.2f}")
# size dependence for cations
print("\ncations: CH aliph ratio by size")
for lo,hi in ((0,30),(30,50),(50,70),(70,100)):
    s=[r for r in rows if r[1]==1 and lo<=r[2]<hi and r[4]['dft_CH_aliph']>0.5]
    if s: print(f"  {lo}-{hi} C n {len(s):2d}: CH aliph {st([r[4]['model_CH_aliph']/r[4]['dft_CH_aliph'] for r in s])}  CH arom {st([r[4]['model_CH_arom']/r[4]['dft_CH_arom'] for r in s if r[4]['dft_CH_arom']>0.5])}")
