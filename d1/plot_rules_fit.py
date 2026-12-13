# Figures of the carrier-split C-H stretch rules v1 (d1/aliph_rules_fit.py, L = 16 ps) against the MLMD.
#   <out>_spectra.png  one representative species per (charge, carrier) x T: baseline-subtracted MLMD spectrum and the
#                      forward model from the rules (tdep_rules_aliph_v1.csv + dA), with its band components.
#                      The species is the one whose 3.4_b closure (mean over T) is closest to its group median.
#   <out>_closure.png  rules forward / MLMD for every species: 3.3_b and 3.4_b against N_C, per T.
# Run (gh200, container C): python d1/plot_rules_fit.py <rules csv> <closure tsv> <out prefix> [dpi]
import csv, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import aliph_rules_fit as A

rules_csv, clos_tsv, out = sys.argv[1:4]; dpi = int(sys.argv[4]) if len(sys.argv) > 4 else 140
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


C = list(csv.DictReader(open(clos_tsv), delimiter="\t"))
for r in C:
    r["q"] = int(r["charge"])
    for c in ("3.3", "3.4"):
        r[f"r{c}"] = num(r[f"{c}_rule"]) / num(r[f"{c}_mlmd"]) if abs(num(r[f"{c}_mlmd"])) > 3 else np.nan
pick = {}
for g in GROUPS:
    rr = [r for r in C if (r["q"], r["carrier"]) == g]
    per = {}
    for r in rr:
        per.setdefault(r["species"], []).append(r["r3.4"])
    m = {s: np.nanmean(v) for s, v in per.items()}; med = np.nanmedian(list(m.values()))
    pick[g] = min(m, key=lambda s: abs(m[s] - med))

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF})

# ------------------------------------------------------------------ spectra
sp = A.samples("L16")
fig, ax = plt.subplots(len(GROUPS), 3, figsize=(13, 3.0 * len(GROUPS)), sharex=True)
for i, g in enumerate(GROUPS):
    k = (g[0], pick[g]); d = sp[k]
    for j, T in enumerate(TS):
        a = ax[i, j]; xm, ym, Tn = A.load_mlmd(d["spec"][T]); fx = forward(g[0], d, Tn); tot = sum(fx.values())
        a.axhline(0, color=INK2, lw=0.6)
        a.fill_between(A.G, 0, fx["dA"], color=C_DA, lw=0, alpha=0.6, label="ΔA (flat, per window)")
        a.plot(A.G, fx["3.3_arom"], color=C_AR, lw=1.0, ls="--", label="3.3_arom")
        for b, col in ((f"{d['car']}_hi", C_HI), (f"{d['car']}_lo", C_LO)):
            if b in fx:
                a.plot(A.G, fx[b], color=col, lw=1.0, ls="--", label=b.replace(d["car"], "sub-band"))
        a.plot(xm, ym, color=C_MD, lw=1.4, label="MLMD")
        a.plot(A.G, tot, color=C_FW, lw=1.6, label="rules forward")
        rc = next(r for r in C if r["species"] == pick[g] and r["T"] == T)
        a.text(0.02, 0.96, f"T_nve {Tn:.0f} K\n3.3_b {rc['r3.3']:.2f}\n3.4_b {rc['r3.4']:.2f}", transform=a.transAxes, va="top",
               family="monospace", fontsize=8, color=INK)
        for lo, hi in (A.WIN["3.4"], A.WIN["3.3"]):
            a.axvspan(lo, hi, color=GRID, alpha=0.35, lw=0, zorder=0)
        a.set_xlim(2700, 3200); a.grid(color=GRID, lw=0.5)
        top = max(ym[(xm > 2700) & (xm < 3200)].max(), tot[(A.G > 2700) & (A.G < 3200)].max())
        a.set_ylim(-0.08 * top, 1.1 * top)
        if i == 0:
            a.set_title(f"{T} K", fontsize=11, color=INK)
        if j == 0:
            a.set_ylabel(f"{GNAME[g]}\n{pick[g][:22]} (N_C {d['NC']})\nσ (km/mol per cm⁻¹)", fontsize=8.5)
        if i == len(GROUPS) - 1:
            a.set_xlabel("wavenumber (cm⁻¹)")
h = [plt.Line2D([], [], color=C_MD, lw=1.4, label="MLMD (baseline-subtracted)"),
     plt.Line2D([], [], color=C_FW, lw=1.6, label="rules forward (total)"),
     plt.Line2D([], [], color=C_AR, lw=1, ls="--", label="3.3_arom"),
     plt.Line2D([], [], color=C_HI, lw=1, ls="--", label="CH3/CH2 hi sub-band"),
     plt.Line2D([], [], color=C_LO, lw=1, ls="--", label="CH3/CH2 lo sub-band"),
     matplotlib.patches.Patch(color=C_DA, alpha=0.6, label="ΔA background"),
     matplotlib.patches.Patch(color=GRID, alpha=0.6, label="3.4_b / 3.3_b windows")]
fig.legend(handles=h, loc="lower center", ncol=7, frameon=False, fontsize=8.5)
fig.suptitle("Rules v1 (tdep_rules_aliph_v1.csv, L = 16 ps) forward model against the MLMD: one species per group, closest to the group's median 3.4_b closure.\n"
             "Numbers: forward / MLMD band integrals.", color=INK, fontsize=10.5)
fig.tight_layout(rect=(0, 0.025, 1, 0.965)); fig.savefig(f"{out}_spectra.png", dpi=dpi); plt.close(fig)

# ------------------------------------------------------------------ closure, every species
fig, ax = plt.subplots(2, 5, figsize=(16, 6.6), sharey="row")
for j, g in enumerate(GROUPS):
    for i, c in enumerate(("3.3", "3.4")):
        a = ax[i, j]
        for T in TS:
            rr = [r for r in C if (r["q"], r["carrier"]) == g and r["T"] == T]
            v = np.array([r[f"r{c}"] for r in rr])
            a.scatter([int(r["NC"]) + (int(T) - 600) / 150 for r in rr], v, s=12, color=TCOL[T], alpha=0.7, lw=0, label=f"{T} K")
            a.axhline(np.nanmedian(v), color=TCOL[T], lw=1.0, ls="--")
        a.axhline(1, color=INK, lw=0.9); a.axhspan(0.9, 1.1, color=GRID, lw=0, zorder=0)
        a.set_ylim(0.5, 1.6); a.grid(color=GRID, lw=0.5)
        if i == 0:
            a.set_title(GNAME[g], fontsize=10, color=INK)
        else:
            a.set_xlabel("N_C")
        if j == 0:
            a.set_ylabel(f"{c}_b: rules forward / MLMD")
ax[0, 0].legend(frameon=False, fontsize=8, loc="upper left", title="dashed: median", title_fontsize=7.5)
fig.suptitle("Rules v1 closure for every species (L = 16 ps). Band: ±10 %.", color=INK, fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f"{out}_closure.png", dpi=dpi)
