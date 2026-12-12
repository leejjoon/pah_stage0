# Figure of the coordinator items 1-2 fits (d1/aliph_3p4_refit.py output), L = 16 ps.
#   Row 1  neutral methyl species: 3.4_b - W - s*I_aliph against N_C, with the fit dA = a0 + a1*N_C   (item 2)
#   Row 2  cations (hyb): the same for D1 aromatic cations (I_aliph = 0) + methyl cations, joint Huber fit  (item 2)
#   Row 3  cations (hyb), item 1: residual of 3.4_b - (a0 + a1*N_C + s*I_aliph) against I_arom,3.3, with the
#          a2 slope of the two-term fit A = a0 + a1*N_C + a2*I_arom,3.3 (a2 ~ 0)
# W = emission.py's rule-broadened 3.3 um aromatic wing in the 3.4 window; s = s_CH3 of the same fit.
# Run: apptainer exec C_cpu.sif python d1/plot_refit.py <results dir> <out.png>
import csv, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, out = sys.argv[1], sys.argv[2]
TS = ("300", "600", "900")
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
METH, D1, FIT = "#eb6834", "#2a78d6", "#0b0b0b"
P = [r for r in csv.DictReader(open(f"{R}/refit_per_species_L16.tsv"), delimiter="\t")]
F = {(r["set"], r["kind"], r["T"], r["target"], r["sample"], r["model"]): r
     for r in csv.DictReader(open(f"{R}/refit_fits_L16.tsv"), delimiter="\t")}
v = lambda r, k: float(r[k])
cf = lambda r: [float(x) for x in r["coef"].split(",")]
ce = lambda r: [float(x) for x in r["se"].split(",")]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF})
# a2 with C94H26_v4u9427 left out (Huber refit, same model; /var/tmp scratch check 2026-12-12)
LOO = {"300": "0.023 ± 0.020", "600": "−0.020 ± 0.026", "900": "−0.067 ± 0.036"}
fig, ax = plt.subplots(3, 3, figsize=(13, 11))
for j, T in enumerate(TS):
    for i, (st, kd, smp) in enumerate((("neu", "polar", "methyl"), ("cat", "hyb", "D1+methyl"))):
        a = ax[i, j]; f = F[(st, kd, T, "3.4_b-W", smp, "a0+a1*NC")]; c = cf(f); s = float(f["s_CH3"])
        rr = [r for r in P if r["set"] == st and r["kind"] == kd and r["T"] == T]
        d1 = [r for r in rr if r["src"] == "d1"]; me = [r for r in rr if r["src"] == "gapfill" and r["cls"] == "CH3"]
        if d1:
            a.scatter([v(r, "NC") for r in d1], [v(r, "3.4_b") - v(r, "W") for r in d1], s=14, color=D1, alpha=0.55, lw=0,
                      label="D1 aromatic cations (I_aliph = 0)")
        a.scatter([v(r, "NC") for r in me], [v(r, "3.4_b") - v(r, "W") - s * v(r, "I_aliph") for r in me], s=22, color=METH,
                  edgecolor=SURF, lw=0.6, label="methyl species", zorder=3)
        x = np.linspace(min(v(r, "NC") for r in rr if r in d1 + me) - 2, max(v(r, "NC") for r in rr if r in d1 + me) + 2, 50)
        sg = float(f["robust_sigma"])
        a.fill_between(x, c[0] + c[1] * x - sg, c[0] + c[1] * x + sg, color=GRID, lw=0, zorder=0)
        a.plot(x, c[0] + c[1] * x, color=FIT, lw=1.6, zorder=4)
        a.axhline(0, color=INK2, lw=0.6)
        a.text(0.03, 0.97, f"ΔA = {c[0]:.1f} + {c[1]:.2f}·N_C\nσ = {sg:.1f},  s_CH3 = {s:.2f}  (n={f['n']})",
               transform=a.transAxes, va="top", family="monospace", fontsize=8.5, color=INK)
        a.set_xlabel("N_C"); a.grid(color=GRID, lw=0.6)
        if i == 0:
            a.set_title(f"{T} K", fontsize=11, color=INK)
        if j == 0:
            a.set_ylabel(("neutrals (polar_v7 sticks)" if st == "neu" else "cations (hyb: DFT / PAHdb sticks)")
                         + "\n3.4_b − W − s·I_aliph  (km/mol)")
    # item 1: two-term cation model, residual against I_arom,3.3
    a = ax[2, j]; f2 = F[("cat", "hyb", T, "3.4_b", "D1+methyl", "a0+a1*NC+a2*Iar")]; c2 = cf(f2); e2 = ce(f2); s2 = float(f2["s_CH3"])
    rr = [r for r in P if r["set"] == "cat" and r["kind"] == "hyb" and r["T"] == T and (r["src"] == "d1" or (r["src"] == "gapfill" and r["cls"] == "CH3"))]
    for grp, col, lab in (("d1", D1, "D1 aromatic cations"), ("gapfill", METH, "methyl cations")):
        g = [r for r in rr if r["src"] == grp]
        a.scatter([v(r, "I_arom33") for r in g],
                  [v(r, "3.4_b") - c2[0] - c2[1] * v(r, "NC") - s2 * v(r, "I_aliph") for r in g],
                  s=14 if grp == "d1" else 22, color=col, alpha=0.55 if grp == "d1" else 1, lw=0 if grp == "d1" else 0.6,
                  edgecolor=SURF, label=lab, zorder=2 if grp == "d1" else 3)
    x = np.linspace(0, 1150, 50)
    a.plot(x, c2[2] * x, color=FIT, lw=1.6, zorder=4)
    a.set_xlim(-20, 1150)          # C94H26_v4u9427 (I_arom 2883, 3x any other) is off-axis: it carries the a2 bound
    o = [r for r in rr if v(r, "I_arom33") > 1150]
    if o:
        r = o[0]; yo = v(r, "3.4_b") - c2[0] - c2[1] * v(r, "NC") - s2 * v(r, "I_aliph")
        a.annotate(f"{r['species'][:14]} off-axis\n(I_arom {v(r, 'I_arom33'):.0f}, resid {yo:+.0f})", xy=(1.0, 0.03), xycoords="axes fraction",
                   ha="right", va="bottom", fontsize=7.5, color=INK2)
    a.axhline(0, color=INK2, lw=0.6)
    a.text(0.03, 0.97, f"a2 = {c2[2]:.3f} ± {e2[2]:.3f}\n  w/o C94H26_v4u9427: {LOO[T]}\nσ = {float(f2['robust_sigma']):.1f} (vs {float(F[('cat', 'hyb', T, '3.4_b', 'D1+methyl', 'a0+a1*NC')]['robust_sigma']):.1f} without a2)",
           transform=a.transAxes, va="top", family="monospace", fontsize=8.5, color=INK)
    a.set_xlabel("I_arom,3.3  (0 K aromatic C–H sticks, km/mol)"); a.grid(color=GRID, lw=0.6)
    if j == 0:
        a.set_ylabel("cations (hyb), two-term fit\n3.4_b − a0 − a1·N_C − s·I_aliph  (km/mol)")
fig.suptitle("3.4 µm background refit (L = 16 ps).  Rows 1–2: residual ΔA = A − W after emission.py's 3.3 µm wing W, against N_C.\n"
             "Row 3: coordinator's two-term cation form A = a0 + a1·N_C + a2·I_arom,3.3 — no positive I_arom slope a2.  Band: ±robust σ.",
             color=INK, fontsize=11)
h = [plt.Line2D([], [], marker="o", ls="", color=D1, alpha=0.6, label="D1 aromatic cations (PAHdb sticks, I_aliph = 0)"),
     plt.Line2D([], [], marker="o", ls="", color=METH, label="methyl species (gap-fill, CH3)"),
     plt.Line2D([], [], color=FIT, lw=1.6, label="fit"), matplotlib.patches.Patch(color=GRID, label="± robust σ")]
fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(out, dpi=int(sys.argv[3]) if len(sys.argv) > 3 else 140)
