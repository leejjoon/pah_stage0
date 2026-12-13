# MLMD ground-truth check of the 3.4 um asymmetry at SPHEREx resolution (coordinator 2026-12-13, guardrail 2.3): the
# isothermal MLMD absorption spectra of the Phase 1 sample (104 q0 v8 neutrals, 86 q1 S1 cations, 99 D1 cations; L = 16 ps)
# and the rules forward model of d1/tdep_rules_aliph_v1.csv (+ dA, the closure of d1/aliph_rules_fit.py) on the same
# sticks, both baseline-subtracted (2620-2700 / 3230-3310 cm^-1), put on a wavelength axis (per um) and convolved with a
# Gaussian of FWHM lambda / 35 (SPHEREx Band 4) or lambda / 2700 (NIRSpec). On the 3.36-3.60 um window: flux, centroid
# lam34 and red share A34 = F(3.47-3.60) / F(3.36-3.60), as slice/measure_spherex.py (raw: no 3.3 um wing removal).
# Prints rules - MLMD per (charge, carrier, T) and writes <out>.tsv.
# Run (gh200, container C): python d1/mlmd_r35_check.py d1/tdep_rules_aliph_v1.csv <out prefix>
import csv, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import aliph_rules_fit as A

rules_csv, out = sys.argv[1:3]
TS = A.TS; PW = A.PW
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
C_MD, C_FW, C_AR, C_HI, C_LO, C_DA = "#0b0b0b", "#eb6834", "#2a78d6", "#1f9e74", "#9b59b6", "#b8b6b0"
TCOL = {"300": "#2a78d6", "600": "#1f9e74", "900": "#eb6834"}
GROUPS = [(0, "CH3"), (0, "CH2"), (1, "CH3"), (1, "CH2"), (1, "arom")]
GNAME = {(0, "CH3"): "neutral, methyl", (0, "CH2"): "neutral, CH2", (1, "CH3"): "cation, methyl",
         (1, "CH2"): "cation, CH2/CH", (1, "arom"): "cation, aromatic (D1)"}

num = lambda s: float(s) if s not in ("", "nan") else np.nan
R = {}
for r in csv.DictReader(open(rules_csv)):
    R[(int(r["charge"]), r["carrier"], r["band"], r["quantity"])] = {k: (num(v) if k not in ("charge", "carrier", "band", "quantity", "unit", "note") else v) for k, v in r.items()}


def rv(q, car, b, qty, x):                       # as aliph_rules_fit.main: size term only where > 2 s.e.
    r = R.get((q, car, b, qty)) or R.get((q, "all", b, qty))
    bb = r["per_decade_Nc"] if np.isfinite(r["se_decade"]) and abs(r["per_decade_Nc"]) > 2 * r["se_decade"] else 0.0
    return r["at_Nc50"] + bb * x


def dA_of(q, NC, Tn):
    return {P: np.interp(Tn, [float(t) for t in TS], [R[(q, "all", f"dA_{P}", "d0")][f"v{t}"] + R[(q, "all", f"dA_{P}", "d1")][f"v{t}"] * NC
                                                       for t in TS]) for P in PW}


def forward(q, d, Tn):
    x = np.log10(d["NC"] / 50.0); dTe = (min(max(Tn, 300.0), 1200.0) - 300.0) / 100.0; car = d["car"]; pr = {}
    for b in set(d["band"]):
        pos = rv(q, car, b, "pos300", x) + rv(q, car, b, "position", x) * dTe
        w = rv(q, car, b, "width300", x) + rv(q, car, b, "width", x) * dTe
        if b == "3.3_arom":
            g = rv(q, car, b, "scale300", x) * np.clip(1 + rv(q, car, b, "strength", x) * dTe, 0.5, 2.0)
        else:
            rs = R[(q, car, b, "strength")]
            g = rv(q, car, b, "scale300", x) * np.interp(Tn, [300.0, rs["T600"], rs["T900"]], [1.0, rs["v600"], rs["v900"]])
        pr[b] = (pos, w, g)
    return A.model(d, pr, dA_of(q, d["NC"], Tn))



FINE = np.arange(2.5, 4.2, 0.0005)


def conv(lam, R):
    s = lam / R / 2.3548; K = np.exp(-0.5 * ((FINE[None, :] - FINE[:, None]) / s[:, None]) ** 2); return K / K.sum(1, keepdims=True)


KR = {35: conv(FINE, 35.0), 2700: None}


def mom(nu, sig, R):
    m = (nu > 2000) & (nu < 4500); lam = 1e4 / nu[m][::-1]; f = (sig[m] * nu[m] ** 2 / 1e4)[::-1]
    y = np.interp(FINE, lam, f)
    if R == 35:
        y = KR[35] @ y
    k = (FINE >= 3.36) & (FINE <= 3.60); kr = (FINE >= 3.47) & (FINE <= 3.60); k3 = (FINE >= 3.20) & (FINE <= 3.36)
    S = np.trapezoid(y[k], FINE[k]); return S, np.trapezoid(FINE[k] * y[k], FINE[k]) / S, np.trapezoid(y[kr], FINE[kr]) / S, np.trapezoid(y[k3], FINE[k3])


sp = A.samples("L16"); rows = []
for (q, j), d in sorted(sp.items()):
    for T in A.TS:
        xm, ym, Tn = A.load_mlmd(d["spec"][T]); fx = forward(q, d, Tn); tot = sum(fx.values())
        for Rr in (35, 2700):
            a = mom(xm, ym, Rr); b = mom(A.G, tot, Rr)
            rows.append(dict(charge=q, species=j, carrier=d["car"], NC=d["NC"], T=T, R=Rr, S34_mlmd=a[0], S34_rule=b[0], lam34_mlmd=a[1], lam34_rule=b[1],
                             A34_mlmd=a[2], A34_rule=b[2], S33_mlmd=a[3], S33_rule=b[3]))
with open(f"{out}.tsv", "w") as fo:
    k = list(rows[0]); fo.write("\t".join(k) + "\n")
    for r in rows:
        fo.write("\t".join(f"{r[c]:.5g}" if isinstance(r[c], float) else str(r[c]) for c in k) + "\n")
print("rules - MLMD (median [16, 84 pct]) per (charge, carrier, T, R): lam34 (nm), A34, S34 ratio rule/MLMD; and the CH2 - CH3 contrast of the medians")
med = {}
for q in (0, 1):
    for car in ("CH3", "CH2", "arom"):
        for T in A.TS:
            for Rr in (35, 2700):
                rr = [r for r in rows if r["charge"] == q and r["carrier"] == car and r["T"] == T and r["R"] == Rr]
                if not rr:
                    continue
                g = lambda k: np.array([r[k] for r in rr])
                dl = 1e3 * (g("lam34_rule") - g("lam34_mlmd")); dA = g("A34_rule") - g("A34_mlmd"); rs = g("S34_rule") / g("S34_mlmd")
                med[(q, car, T, Rr)] = (np.median(g("lam34_mlmd")), np.median(g("lam34_rule")), np.median(g("A34_mlmd")), np.median(g("A34_rule")))
                p = lambda x: f"{np.median(x):+.3f} [{np.percentile(x, 16):+.3f},{np.percentile(x, 84):+.3f}]"
                print(f"  q{q} {car:4s} {T} K R {Rr:4d} n {len(rr):3d}: d lam34 {p(dl)} nm, d A34 {p(dA)}, S34 rule/MLMD {np.median(rs):.3f}; "
                      f"MLMD lam34 {med[(q, car, T, Rr)][0]:.4f} A34 {med[(q, car, T, Rr)][2]:.3f}")
for q in (0, 1):
    for T in A.TS:
        for Rr in (35, 2700):
            a, b = med[(q, "CH2", T, Rr)], med[(q, "CH3", T, Rr)]
            print(f"  CH2 - CH3 q{q} {T} K R {Rr}: lam34 MLMD {1e3 * (a[0] - b[0]):+.1f} nm, rules {1e3 * (a[1] - b[1]):+.1f} nm; A34 MLMD {a[2] - b[2]:+.3f}, rules {a[3] - b[3]:+.3f}")
