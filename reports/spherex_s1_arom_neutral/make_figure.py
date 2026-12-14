# Figure for reports/spherex_s1_arom_neutral/README.md: the 3.4 um residual background dA of the 28 aromatic neutrals
# against N_C (ref sticks, L16), in the rules space of tdep_rules_aliph_v1.csv (top) and the Section 9.2 space (bottom).
#   python make_figure.py   (reads results/arom_dA_L16.tsv; writes figures/arom_dA_vs_NC.png)
import csv, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__))
rows = [r for r in csv.DictReader(open(f"{H}/results/arom_dA_L16.tsv"), delimiter="\t") if r["sticks"] == "ref"]
V1 = {"300": (7.6233, 0.19322), "600": (8.8055, 0.75835), "900": (-10.518, 2.316)}       # tdep_rules_aliph_v1.csv q0 dA_3.4
CAND = {}
for r in csv.DictReader(open(f"{H}/results/tdep_rules_aliph_v2cand_L16.csv")):
    if r["charge"] == "0" and r["band"] == "dA_3.4":
        for T in ("300", "600", "900"):
            CAND.setdefault(T, [0, 0])[0 if r["quantity"] == "d0" else 1] = float(r[f"v{T}"])
M92 = {"300": (-7.2, 0.08), "600": (-8.6, 0.70), "900": (-0.8, 1.22)}                   # Phase 1 Section 9.2, 39 methyl
Q92 = {"300": (-5.3, 0.40), "600": (-14.4, 0.84), "900": (-29.3, 1.56)}                 # Section 9.2 cations
INK, MUTED = "#222222", "#888888"; C1, C2, C3 = "#2a6fdb", "#d1495b", "#3a9d5d"
fig, ax = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
x = np.linspace(18, 102, 50)
for i, T in enumerate(("300", "600", "900")):
    v = [r for r in rows if r["T"] == T]; nc = np.array([float(r["NC"]) for r in v])
    a = ax[0, i]; a.scatter(nc, [float(r["need_3.4"]) for r in v], s=22, color=INK, zorder=3, label="MLMD − rules lines (needed)")
    a.plot(x, V1[T][0] + V1[T][1] * x, color=C2, lw=2, label="v1 table dA (CH3+CH2 fit)")
    a.plot(x, CAND[T][0] + CAND[T][1] * x, color=C1, lw=2, ls="--", label="v2 candidate (+28 aromatic)")
    a.set_title(f"{T} K, rules space"); a.axhline(0, color=MUTED, lw=0.6)
    b = ax[1, i]; b.scatter(nc, [float(r["dA92"]) for r in v], s=22, color=INK, zorder=3, label="3.4_b − W (v5 wing)")
    b.plot(x, M92[T][0] + M92[T][1] * x, color=C3, lw=2, label="§9.2 neutral fit (39 methyl)")
    b.plot(x, Q92[T][0] + Q92[T][1] * x, color=MUTED, lw=1.5, ls=":", label="§9.2 cation fit")
    b.set_title(f"{T} K, §9.2 space"); b.axhline(0, color=MUTED, lw=0.6); b.set_xlabel("N_C")
ax[0, 0].set_ylabel("dA in 2750–2990 cm⁻¹ (km/mol)"); ax[1, 0].set_ylabel("dA in 2750–2990 cm⁻¹ (km/mol)")
ax[0, 0].legend(fontsize=8, frameon=False); ax[1, 0].legend(fontsize=8, frameon=False)
for a in ax.flat:
    a.spines[["top", "right"]].set_visible(False); a.grid(alpha=0.2)
fig.suptitle("28 aromatic neutrals (MACE v8 + polar_v7, ref sticks, L = 16 ps): residual 3.4 µm background")
fig.tight_layout(); os.makedirs(f"{H}/figures", exist_ok=True); fig.savefig(f"{H}/figures/arom_dA_vs_NC.png", dpi=130)
print("wrote figures/arom_dA_vs_NC.png")
