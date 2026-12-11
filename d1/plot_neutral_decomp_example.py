# plot_neutral_decomp_example.py <out.png>: example of the neutral 3.4 um decomposition (aliph_3p4_decomp_neutral.py).
# Two species near their class-median s (C40H16_7069_M4, 4 CH3; C62H20_6673_H2, 2 CH2) at 300/600/900 K: the
# 8-replica mean L16 MLMD spectrum (v8 + polar_v7) minus the 2620-2700 / 3230-3310 cm-1 linear baseline, the 0 K
# sticks below the axis (aromatic / aliphatic by sp3-H participation), and the A, s*I_aliph split of the 3.4 window.
# Reads neutral_mlmd_v1/{ref,spec/polar_L16} and decomp_neutral_v1/{per_species,a_model}_L16.tsv under spherex_s1/.
# Run in container C: apptainer exec C_cpu.sif python d1/plot_neutral_decomp_example.py <out.png>
import csv, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlmd_spectra import SCALE
from aliph_3p4_decomp_neutral import sp3_h, PCUT

S = "/var/tmp/jjlee-pah/spherex_s1"; O = f"{S}/neutral_mlmd_v1"; D = f"{S}/decomp_neutral_v1"
SPEC = [("C40H16_7069_M4_q0", "methyl (4 CH3)"), ("C62H20_6673_H2_q0", "dihydro (2 CH2)")]
TS = ("300", "600", "900")
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
AROM, ALIPH, WING = "#2a78d6", "#eb6834", "#9ec5f4"
per = {(r["species"], r["T"]): r for r in csv.DictReader(open(f"{D}/per_species_L16.tsv"), delimiter="\t")}
am = {r["T"]: r for r in csv.DictReader(open(f"{D}/a_model_L16.tsv"), delimiter="\t") if r["sticks"] == "polar" and r["model"] == "a0+a1*I_arom33"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF})
fig, ax = plt.subplots(2, 3, figsize=(13, 7.2), sharex=True)
for i, (job, lab) in enumerate(SPEC):
    r = np.load(f"{O}/ref/ref_{job}.npz"); sym = [str(s) for s in r["symbols"]]; h3, _ = sp3_h(sym, r["pos"])
    idx = np.r_[[3 * k + c for k in h3 for c in range(3)]].astype(int); p = (r["L"][idx] ** 2).sum(0)
    f0 = r["wn"] * SCALE; I0 = r["I"]; ch = (f0 > 2600) & (f0 < 3300); al = ch & (p > PCUT); ar = ch & ~al
    for j, T in enumerate(TS):
        a = ax[i, j]; z = np.load(f"{O}/spec/polar_L16/{T}/{job}_{T}K.npz"); f = z["freq"]; s = z["sigma"]
        kl = (f >= 2620) & (f <= 2700); kh = (f >= 3230) & (f <= 3310)
        yl = np.median(s[:, kl], 1); yh = np.median(s[:, kh], 1)
        base = yl[:, None] + (yh - yl)[:, None] * (f[None] - 2660) / (3270 - 2660)
        y = (s - base).mean(0); k = (f > 2560) & (f < 3360); y = y[k]; fx = f[k]; ymax = y.max()
        a.axvspan(2750, 2990, color=GRID, lw=0, zorder=0)
        for lo, hi in ((2620, 2700), (3230, 3310)):
            a.axvspan(lo, hi, ymin=0, ymax=0.03, color=INK2, lw=0)
        a.axhline(0, color=INK2, lw=0.6)
        a.plot(fx, y / ymax, color=INK, lw=1.4, zorder=3)
        # 0 K sticks (v8 modes, polar_v7 intensities), heights relative to the largest C-H stick of the species
        sc = 0.55 / I0[ch].max()
        a.vlines(f0[ar], 0, -I0[ar] * sc, color=AROM, lw=2)
        a.vlines(f0[al], 0, -I0[al] * sc, color=ALIPH, lw=2)
        q = per[(job, T)]; A = float(q["A"]); sv = float(q["s"]); Ia = float(q["I_aliph"]); y34 = float(q["I34_b"])
        txt = (f"3.4_b (MLMD)      {y34:6.0f}\n"
               f"  aromatic wing A {A:6.0f}\n"
               f"  aliphatic s·I   {sv * Ia:6.0f}\n"
               f"harmonic I_aliph  {Ia:6.0f}\n"
               f"s = {sv:.2f}   (km/mol)")
        a.text(0.02, 0.97, txt, transform=a.transAxes, va="top", ha="left", family="monospace", fontsize=8, color=INK)
        a.set_ylim(-0.62, 1.12); a.set_xlim(2560, 3360); a.set_yticks([])
        a.grid(axis="x", color=GRID, lw=0.6)
        if i == 0:
            a.set_title(f"{T} K", color=INK, fontsize=11)
        if j == 0:
            a.set_ylabel(f"{job.replace('_q0', '')}\n{lab}\n\nMLMD σ − baseline (norm.)  |  0 K sticks", color=INK)
        if i == 1:
            a.set_xlabel("wavenumber (cm⁻¹, ×0.9578 scaled)")
h = [plt.Line2D([], [], color=INK, lw=1.4, label="MLMD spectrum (v8 + polar_v7, L = 16 ps, 8 replicas), baseline removed"),
     plt.Line2D([], [], color=AROM, lw=2, label="0 K aromatic C–H sticks"),
     plt.Line2D([], [], color=ALIPH, lw=2, label="0 K aliphatic C–H sticks (sp3-H participation > 0.5)"),
     matplotlib.patches.Patch(color=GRID, label="3.4 µm window 2750–2990 cm⁻¹"),
     matplotlib.patches.Patch(color=INK2, label="baseline anchors")]
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=8.5, labelcolor=INK)
a1 = ", ".join(f"{T} K {float(am[T]['a1']):.3f}" for T in TS)
fig.suptitle("Neutral 3.4 µm decomposition: 3.4_b = A + s·I_aliph,   A = a0 + a1·I_arom,3.3   (a1: " + a1 + ")",
             color=INK, fontsize=11.5)
fig.tight_layout(rect=(0, 0.06, 1, 0.96))
fig.savefig(sys.argv[1], dpi=150)
