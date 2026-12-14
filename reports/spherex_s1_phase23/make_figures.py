# Figures for the SPHEREx Stage 1 Phases 2-3 failure report (reports/spherex_s1_phase23/README.md).
#   apptainer exec <C_cpu.sif> python reports/spherex_s1_phase23/make_figures.py <phase2 dir> <out dir> [<suffix> <results dir>]
#   Without a suffix: the version 1 tables (feat_*.csv, template_v1.json, measure_spherex V1) and results/. With e.g.
#   "_v2b results_v2rules": feat_*_v2b.csv, template_v2b.json, the v2b extractors and that results dir (gate outputs of
#   spherex_gates.py; variant_shift_net.tsv is written there). mlmd_r35_check.tsv is always read from results/.
# Reads the Phase 2 populations and measurement tables, results/ of this report; writes fig_*.png:
#   fig_spectra      median 3.0-3.7 um spectra of pure-aromatic, pure-CH3 and pure-CH2 populations, native and at R = 35
#   fig_measure      the two extractors on one population at S/N 30 (single pointing)
#   fig_s2           Gate S2: control f_hat median / p95 vs S/N; f_hat vs excitation energy
#   fig_root         MLMD CH2 vs CH3 3.4 um centroids at R = 35 against the instrument FWHM
#   fig_s3_scatter   Gate S3: pooled CV eta_hat vs eta on the uniform third (S/N 80)
#   fig_variants     cross bias of the tdep-trained eta model on each rule variant, with the model's own bias on tdep
#   results/variant_shift_net.tsv  per variant, mode, S/N: the largest |shift| over cells of mean eta_hat - eta, net of
#                    the tdep model's own per-cell bias (gate_s3.tsv cross_bias includes that bias)
import csv, json, os, sys
import numpy as np
import h5py
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "slice"))
import measure_spherex as ms
P, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
SUF = sys.argv[3] if len(sys.argv) > 3 else ""
ms.V1 = not SUF                                      # version 1 tables and template_v1.json unless a suffix is given
RES0 = os.path.join(os.path.dirname(__file__), "results")
RES = os.path.join(os.path.dirname(__file__), sys.argv[4]) if len(sys.argv) > 4 else RES0
GREY, BLUE, ORANGE, GREEN, PURPLE, RED = "#8a8f98", "#2a6fdb", "#d9822b", "#2f9e66", "#8e5cc7", "#c94a4a"
MODEC = {"single": BLUE, "dither": GREEN, "nirspec": ORANGE}
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False})
fl = lambda x: float(x) if x not in ("", "nan") else np.nan
ms.setup(["single", "dither", "nirspec"])
T = json.load(open(f"{P}/template{SUF or '_v1'}.json")); ms.TEMPL.update({m: np.array(T[m]) for m in T})
FW35 = 3.45 / 35.0


def smooth(f, R):                                         # Gaussian of FWHM lam / R evaluated on the FINE grid
    lam = ms.FINE[(ms.FINE > 2.9) & (ms.FINE < 3.8)]
    return lam, ms.kernel(lam, lam / R) @ f


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=130, bbox_inches="tight"); plt.close(fig); print("wrote", name)


# ---------------------------------------------------------------- fig_spectra
hs = h5py.File(f"{P}/pop_s3grid.h5", "r"); grid = hs["grid"][:]
Ls = list(csv.DictReader(open(f"{P}/pop_s3grid_labels.csv")))
hm = h5py.File(f"{P}/pop_v5_ch2_ch3.h5", "r"); Lm = list(csv.DictReader(open(f"{P}/pop_v5_ch2_ch3_labels.csv")))


def norm_spec(h, i):
    f = ms.to_flambda(grid, h["tdep"][i]); k = (ms.FINE > 3.25) & (ms.FINE < 3.32); return f / f[k].max()


sets = [("pure aromatic (f = 0)", GREY, [norm_spec(hm, i) for i, r in enumerate(Lm) if float(r["f_aliph_target"]) == 0.0]),
        ("pure CH3, f ≈ 0.29", PURPLE, [norm_spec(hs, i) for i, r in enumerate(Ls) if r["cell"] == "6" and r["eta_set"] == "pure0"]),
        ("pure CH2, f ≈ 0.29", BLUE, [norm_spec(hs, i) for i, r in enumerate(Ls) if r["cell"] == "6" and r["eta_set"] == "pure1"])]
fig, ax = plt.subplots(1, 3, figsize=(14, 4.0))
k = (ms.FINE > 3.0) & (ms.FINE < 3.7); lamS, fwS = ms.MODES["single"]["lam"], ms.MODES["single"]["fwhm"]
med = {}
for lab, c, S in sets:
    S = np.median(np.array(S), 0); med[lab] = S
    ax[0].plot(ms.FINE[k], S[k], color=c, lw=1.3, label=lab)
    l35, s35 = smooth(S, 35); n = s35[(l35 > 3.25) & (l35 < 3.32)].max()
    ax[1].plot(l35, s35 / n, color=c, lw=1.6, label=lab)
    ys = (ms.MODES["single"]["K"] @ S) / n; kk = (lamS > 3.0) & (lamS < 3.7)
    ax[1].plot(lamS[kk], ys[kk], "o", color=c, ms=6, mec="white", mew=1)
a, b = med["pure CH2, f ≈ 0.29"], med["pure CH3, f ≈ 0.29"]
ax[2].plot(ms.FINE[k], (a - b)[k], color=GREY, lw=1.1, label="native")
l35, d35 = smooth(a, 35)[0], smooth(a, 35)[1] / smooth(a, 35)[1][(l35 > 3.25) & (l35 < 3.32)].max() - smooth(b, 35)[1] / smooth(b, 35)[1][(l35 > 3.25) & (l35 < 3.32)].max()
ax[2].plot(l35, d35, color=BLUE, lw=1.8, label="R = 35")
ax[2].axhline(0, color="#555", lw=0.7)
for j, (y0, txt) in enumerate(((1.0, "SPHEREx channel FWHM"),)):
    c0 = 3.55; ax[1].errorbar(c0, 0.70, xerr=c0 / 70, color="#333", capsize=3, lw=1); ax[1].text(c0, 0.73, txt, ha="center", fontsize=8.5)
for i in ax[:2]:
    i.set_ylabel("F_λ / peak at 3.3 µm (continuum excluded)")
ax[0].set_title("(a) population spectra, native resolution"); ax[1].set_title("(b) at SPHEREx R = 35 (dots: Band 4 channel centres)")
ax[2].set_title("(c) pure CH2 − pure CH3 (same f_aliph)"); ax[2].set_ylabel("difference, units of the 3.3 µm peak")
for n_, i in enumerate(ax):
    i.set_xlabel("wavelength (µm)"); i.set_xlim(3.0, 3.7); i.legend(fontsize=8.5, loc="lower right" if n_ == 2 else "upper right")
ax[1].set_ylim(-0.03, 1.15)
fig.suptitle("Median spectra (variant tdep; 300 control and 50 + 50 S3 populations; continuum and ice excluded). The two pure sets differ in their 3.3 µm band too, not only in the 3.4–3.6 µm shoulder.", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.93)); save(fig, "fig_spectra")

# ---------------------------------------------------------------- fig_measure
i = next(j for j, r in enumerate(Ls) if r["cell"] == "3" and r["eta_set"] == "uniform" and r["cont_type"] == "orion")
lab = Ls[i]; f = ms.to_flambda(grid, hs["tdep"][i]); pk35 = float((ms.MODES["_ref"]["K"] @ f)[0])
cont = ms.continuum(lab) * float(lab["cont_level"]) * pk35; tau = 0.25
scene = (f + cont) * np.exp(-tau * ms.ice_phi(ms.FINE))
M = ms.MODES["single"]; y0 = M["K"] @ scene; pk = y0[(M["lam"] > 3.25) & (M["lam"] < 3.32)].max(); sig = pk / 30
y = y0 + np.random.default_rng(3).standard_normal(y0.size) * sig
o, r = ms.slin(M["lam"], y, ms.TEMPL["single"])
xs, ys_ = [], []
for lo, hi in ms.ANCH:
    kk = (M["lam"] >= lo) & (M["lam"] <= hi)
    if not kk.any():
        kk = np.zeros(M["lam"].size, bool); kk[np.argmin(np.abs(M["lam"] - 0.5 * (lo + hi)))] = True
    xs.append(M["lam"][kk].mean()); ys_.append(y[kk].mean())
from scipy.interpolate import PchipInterpolator
cl = PchipInterpolator(xs, ys_, extrapolate=True)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
kf = (ms.FINE > 2.6) & (ms.FINE < 3.98)
ax[0].plot(ms.FINE[kf], (ms.kernel(ms.FINE[kf], ms.FINE[kf] / 35) @ scene) / pk, color=GREY, lw=1.0, label="scene at R = 35 (noise-free)")
ax[0].errorbar(M["lam"], y / pk, yerr=sig / pk, fmt="o", color=BLUE, ms=5, capsize=2, label="single pointing, S/N 30")
ax[0].plot(ms.FINE[kf], cl(ms.FINE[kf]) / pk, color=ORANGE, lw=1.5, label="Slin continuum (PCHIP)")
for lo, hi in ms.ANCH:
    ax[0].axvspan(lo, min(hi, 3.98), color=ORANGE, alpha=0.10, lw=0)
ax[0].set_xlim(2.6, 3.98); ax[0].set_title(f"(a) one S3 population (f_aliph {float(lab['f_aliph']):.2f}, η_CH2 {float(lab['eta_CH2']):.2f}, Orion-type continuum, ice τ {tau})")
ax[0].set_ylabel("F_λ / 3.3 µm sample peak"); ax[0].set_xlabel("wavelength (µm)"); ax[0].legend(fontsize=8.5, loc="upper left")
ax[0].text(2.83, ax[0].get_ylim()[0] + 0.03, "shaded: continuum anchor windows", fontsize=8, color=ORANGE)
kr = (ms.FINE > 3.1) & (ms.FINE < 3.75); tm = ms.TEMPL["single"] * o["Slin_33"]
ax[1].plot(ms.FINE[kr], r[kr] / pk, color=GREY, lw=1.2, label="residual r (data − continuum)")
ax[1].plot(ms.FINE[kr], tm[kr] / pk, color=ORANGE, lw=1.2, ls="--", label="3.3 µm red wing: I33 × template")
ral = r - tm; kw = (ms.FINE >= ms.W34[0]) & (ms.FINE <= ms.W34[1])
ax[1].fill_between(ms.FINE[kw], 0, ral[kw] / pk, color=BLUE, alpha=0.35, lw=0, label="r − wing = 3.4–3.6 µm aliphatic signal")
ax[1].axvspan(*ms.W33, color=GREY, alpha=0.08, lw=0); ax[1].text(3.28, ax[1].get_ylim()[1] * 0.9, "I33\nwindow", ha="center", fontsize=8)
ax[1].axhline(0, color="#555", lw=0.7); ax[1].axvline(o["lam34"], color=BLUE, lw=1, ls=":")
ax[1].text(o["lam34"] + 0.005, ax[1].get_ylim()[1] * 0.55, f"centroid λ̄_3.4 = {o['lam34']:.3f} µm\nA_3.4 (red share) = {o['A34']:.2f}\n3.4/3.3 = {o['Slin_34'] / o['Slin_33']:.2f}", fontsize=8.5)
ax[1].set_ylabel("residual / 3.3 µm sample peak"); ax[1].set_xlim(3.1, 3.75); ax[1].set_title("(b) Slin: continuum-subtracted, wing-removed, then moments"); ax[1].set_xlabel("wavelength (µm)")
ax[1].legend(fontsize=8.5, loc="upper right")
fig.tight_layout(); save(fig, "fig_measure")

# ---------------------------------------------------------------- fig_s2
s2 = [{k: (v if k in ("mode", "estimator", "variant") else fl(v)) for k, v in r.items()} for r in csv.DictReader(open(f"{RES}/gate_s2.tsv"), delimiter="\t")]
coef = json.load(open(f"{RES}/s2_estimator.json"))
fig, ax = plt.subplots(1, 3, figsize=(14, 4.0))
snrs = [0, 20, 30, 50, 80, 200]; xpos = np.arange(len(snrs))
for m in ("single", "dither", "nirspec"):
    rr = sorted([r for r in s2 if r["mode"] == m and r["estimator"] == "inv" and r["variant"] == "tdep"], key=lambda r: snrs.index(int(r["snr"])))
    ax[0].plot(xpos, [r["p95"] for r in rr], "-o", color=MODEC[m], label=f"{m}: 95th pct", ms=5)
    ax[0].plot(xpos, [r["bias_median"] for r in rr], "--s", color=MODEC[m], label=f"{m}: median", ms=4, alpha=0.8)
ax[0].axhline(0.02, color=RED, lw=1.2); ax[0].text(5.05, 0.026, "gate p95 < 0.02", color=RED, fontsize=8.5, ha="right")
ax[0].axhspan(-0.005, 0.005, color=RED, alpha=0.12, lw=0)
ax[0].set_xticks(xpos); ax[0].set_xticklabels(["noise-\nfree"] + [str(s) for s in snrs[1:]]); ax[0].set_xlabel("S/N per channel at the 3.3 µm peak")
ax[0].set_ylabel("f̂_aliph on pure-aromatic controls"); ax[0].set_title("(a) false aliphatic fraction vs S/N (inverse calibration)")
ax[0].legend(fontsize=7.5, ncol=2, loc="lower right", bbox_to_anchor=(1, 0.14))
rows = []
for r in csv.DictReader(open(f"{P}/feat_main_tdep{SUF}.csv")):
    if r["mode"] == "single" and r["snr"] == "0" and r["split"] == "held":
        rows.append(r)
lab = {int(r["pop"]): r for r in Lm}
c = coef["single|0|inv"]; ctrl = [(fl(r["Slin_34"]) / fl(r["Slin_33"]), lab[int(r["pop"])]) for r in rows if float(lab[int(r["pop"])]["f_aliph_target"]) == 0.0]
fh = np.array([(rl - c["intercept"]) / c["coef"][0] for rl, _ in ctrl]); E = np.array([fl(l["E_eV"]) for _, l in ctrl]); Nc = np.array([fl(l["logNc"]) for _, l in ctrl])
sc = ax[1].scatter(E, fh, c=Nc, cmap="Blues", s=22, edgecolors="#555", linewidths=0.4)
ax[1].axhline(0, color="#555", lw=0.7); ax[1].axhspan(-0.02, 0.02, color=RED, alpha=0.10, lw=0)
ax[1].set_xlabel("mean absorbed photon energy E (eV)"); ax[1].set_ylabel("f̂_aliph (true value 0)")
ax[1].set_title(f"(b) controls, single, noise-free: r(f̂, E) = {np.corrcoef(fh, E)[0, 1]:+.2f}")
plt.colorbar(sc, ax=ax[1], fraction=0.05, label="log10 Nc")
for v, col in (("tdep", BLUE), ("noda", GREY), ("hb343", ORANGE), ("mai33", PURPLE), ("da_p25", "#1b7f8c"), ("da_m25", "#7fc4cc")):
    if not any(r["variant"] == v for r in s2):
        continue
    rr = sorted([r for r in s2 if r["mode"] == "single" and r["estimator"] == "inv_self" and r["variant"] == v], key=lambda r: snrs.index(int(r["snr"])))
    ax[2].plot(xpos, [r["spread"] for r in rr], "-o", color=col, ms=5, label=v + (" (no ΔA)" if v == "noda" else ""))
ax[2].axhline(0.02, color=RED, lw=1.2); ax[2].text(5.05, 0.026, "spread allowed by the gate", color=RED, fontsize=8.5, ha="right")
ax[2].set_xticks(xpos); ax[2].set_xticklabels(["noise-\nfree"] + [str(s) for s in snrs[1:]]); ax[2].set_xlabel("S/N")
ax[2].set_ylabel("p95 − median of f̂ on controls"); ax[2].set_title("(c) spread per rule variant, each self-calibrated (single)")
ax[2].legend(fontsize=8.5); ax[2].set_ylim(0, None)
fig.tight_layout(); save(fig, "fig_s2")

# ---------------------------------------------------------------- fig_root
mr = [r for r in csv.DictReader(open(f"{RES0}/mlmd_r35_check.tsv"), delimiter="\t") if r["R"] == "35"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
for j, q in enumerate(("0", "1")):
    a = ax[j]
    for t, T_ in enumerate(("300", "600", "900")):
        for kq, (car, col) in enumerate((("arom", GREY), ("CH3", PURPLE), ("CH2", BLUE))):
            v = np.array([fl(r["lam34_mlmd"]) for r in mr if r["charge"] == q and r["T"] == T_ and r["carrier"] == car])
            v = v[np.isfinite(v)]
            if not v.size:
                continue
            x = t + (kq - 1) * 0.22 + np.random.default_rng(kq + 10 * t).uniform(-0.06, 0.06, v.size)
            a.scatter(x, v * 1e3, s=8, color=col, alpha=0.45, lw=0, label=car if t == 0 else None)
            a.plot([t + (kq - 1) * 0.22 - 0.09, t + (kq - 1) * 0.22 + 0.09], [np.median(v) * 1e3] * 2, color=col, lw=2.5)
        d = np.median([fl(r["lam34_mlmd"]) for r in mr if r["charge"] == q and r["T"] == T_ and r["carrier"] == "CH2"]) - \
            np.median([fl(r["lam34_mlmd"]) for r in mr if r["charge"] == q and r["T"] == T_ and r["carrier"] == "CH3"])
        a.text(t, 3505, f"CH2 − CH3\n{d * 1e3:+.0f} nm", ha="center", fontsize=8.5)
    a.errorbar(2.72, 3440, yerr=FW35 * 1e3 / 2, color=RED, capsize=4, lw=1.5)
    a.text(2.80, 3440, f"instrument\nFWHM\n{FW35 * 1e3:.0f} nm", color=RED, ha="left", va="center", fontsize=8.5)
    a.set_xticks(range(3)); a.set_xticklabels(["300 K", "600 K", "900 K"]); a.set_xlim(-0.5, 3.35)
    a.set_title(f"({'ab'[j]}) {'neutral' if q == '0' else 'cation'} MLMD species: 3.3–3.6 µm centroid at R = 35")
    a.legend(fontsize=8.5, loc="lower left", title="carrier", title_fontsize=8.5)
ax[0].set_ylabel("flux-weighted centroid λ̄_3.4 (nm)"); ax[0].set_ylim(3375, 3530)
fig.suptitle("Plan premise: CH2 and CH3 centroids ≈ 1 FWHM apart. MLMD: ≈ 0.2–0.25 FWHM at 300 K, ≈ 0.1 at 600–900 K, reversed for 900 K cations (lines = medians).", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.93)); save(fig, "fig_root")

# ---------------------------------------------------------------- fig_s3_scatter (pooled CV, as spherex_gates.py, tdep, S/N 80)
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ETAF = ["A34", "lam34", "W351", "lam33", "rl", "rf"]
labs = {int(r["pop"]): r for r in Ls}
fs = []
for r in csv.DictReader(open(f"{P}/feat_s3_all{SUF}.csv")):
    if r["variant"] != "tdep" or r["snr"] not in ("80", "0") or r["mode"] not in ("single", "nirspec"):
        continue
    lb = labs[int(r["pop"])]
    if lb["eta_set"] != "uniform":
        continue
    d = {k: fl(r[k]) for k in ("A34", "lam34", "W351", "lam33", "Slin_34", "Slin_33", "Sfit_34", "Sfit_33")}
    d.update(rl=d["Slin_34"] / d["Slin_33"], rf=d["Sfit_34"] / d["Sfit_33"] if d["Sfit_33"] > 0 else np.nan, mode=r["mode"], snr=r["snr"],
             pop=int(r["pop"]), eta=fl(lb["eta_CH2"]), f=fl(lb["f_aliph"]), cell=int(lb["cell"]))
    if all(np.isfinite([d[c] for c in ETAF])):
        fs.append(d)
fig, ax = plt.subplots(1, 3, figsize=(14, 4.3), sharey=True)
for j, (m, snr) in enumerate((("single", "80"), ("nirspec", "80"), ("single", "0"))):
    rr = [d for d in fs if d["mode"] == m and d["snr"] == snr]
    X = np.array([[d[c] for c in ETAF] for d in rr]); ye = np.array([d["eta"] for d in rr]); g = np.array([d["pop"] for d in rr])
    pe = np.clip(cross_val_predict(make_pipeline(StandardScaler(), LinearRegression()), X, ye, cv=GroupKFold(5), groups=g), 0, 1)
    fc = np.array([d["f"] for d in rr])
    sc = ax[j].scatter(ye, pe, c=fc, cmap="viridis", s=12, alpha=0.75, lw=0, vmin=0, vmax=0.3)
    ax[j].plot([0, 1], [0, 1], color="#555", lw=0.8); ax[j].fill_between([0, 1], [-0.2, 0.8], [0.2, 1.2], color=GREY, alpha=0.12, lw=0)
    hi = fc > 0.2
    ax[j].set_title(f"({'abc'[j]}) {m}, {'noise-free' if snr == '0' else 'S/N ' + snr}: RMSE {np.sqrt(np.mean((pe - ye) ** 2)):.2f} all, "
                    f"{np.sqrt(np.mean((pe[hi] - ye[hi]) ** 2)):.2f} at f > 0.2", fontsize=9.5)
    ax[j].set_xlabel("true η_CH2"); ax[j].set_xlim(0, 1); ax[j].set_ylim(-0.02, 1.02)
ax[0].set_ylabel("predicted η_CH2 (pooled model, grouped CV)")
plt.colorbar(sc, ax=ax, fraction=0.025, label="realised f_aliph")
fig.suptitle("Gate S3, uniform-η populations, variant tdep, linear model pooled over f_aliph cells (shape features + 3.4/3.3). Grey band: |error| ≤ 0.20.", fontsize=10)
save(fig, "fig_s3_scatter")

# ---------------------------------------------------------------- fig_variants
s3 = [{k: (v if k in ("variant", "mode") else fl(v)) for k, v in r.items()} for r in csv.DictReader(open(f"{RES}/gate_s3.tsv"), delimiter="\t")]
VC = {"noda": GREY, "mai33": PURPLE, "ch2m15": GREEN, "ch2p15": ORANGE, "hb343": RED, "da_p25": "#1b7f8c", "da_m25": "#7fc4cc"}
VL = {"noda": "noda (no ΔA background)", "mai33": "mai33 (Mai+ 3.3 µm)", "ch2m15": "ch2m15 (CH2 strength −15 %)", "ch2p15": "ch2p15 (CH2 strength +15 %)", "hb343": "hb343 (3.43 µm hot band)",
      "da_p25": "da_p25 (ΔA × 1.25)", "da_m25": "da_m25 (ΔA × 0.75)"}
SHAPE = ["A34", "lam34", "W351", "lam33"]
uni = {}
for r in csv.DictReader(open(f"{P}/feat_s3_all{SUF}.csv")):
    lb = labs[int(r["pop"])]
    if r["snr"] == "80" and r["mode"] in ("single", "nirspec") and lb["eta_set"] == "uniform":
        x = [fl(r[c]) for c in SHAPE]
        if all(np.isfinite(x)):
            uni.setdefault((r["variant"], r["mode"]), []).append((x, fl(lb["eta_CH2"]), int(lb["cell"])))
selfb = {}
for m in ("single", "nirspec"):
    X, ye, ce = (np.array(z) for z in zip(*uni[("tdep", m)]))
    pe = np.clip(make_pipeline(StandardScaler(), LinearRegression()).fit(X, ye).predict(X), 0, 1)
    selfb[m] = [(np.median([fl(r["f_real"]) for r in s3 if r["variant"] == "tdep" and r["cell"] == c]), float(np.mean((pe - ye)[ce == c]))) for c in sorted(set(ce))]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.0), sharey=True)
for j, m in enumerate(("single", "nirspec")):
    ax[j].plot(*zip(*selfb[m]), "-", color="#222", lw=2.2, label="tdep itself (the model's own bias)")
    for v in [v for v in VC if any(r["variant"] == v for r in s3)]:
        rr = sorted([r for r in s3 if r["variant"] == v and r["mode"] == m and r["snr"] == 80.0], key=lambda r: r["cell"])
        ax[j].plot([r["f_real"] for r in rr], [r["cross_bias"] for r in rr], "-o", color=VC[v], ms=4.5, label=VL[v])
    ax[j].axhline(0, color="#555", lw=0.7); ax[j].axhspan(-0.2, 0.2, color=GREY, alpha=0.08, lw=0)
    ax[j].set_xlabel("realised f_aliph (cell median)"); ax[j].set_title(f"({'ab'[j]}) {m}, S/N 80: tdep-trained shape model applied to each variant")
ax[0].set_ylabel("mean η̂ − η (uniform third)"); ax[1].legend(fontsize=8.5, loc="best")
fig.tight_layout(); save(fig, "fig_variants")

# ---------------------------------------------------------------- variant shifts net of the model's own bias
U = {}
for r in csv.DictReader(open(f"{P}/feat_s3_all{SUF}.csv")):
    lb = labs[int(r["pop"])]
    if lb["eta_set"] == "uniform":
        x = [fl(r[c]) for c in SHAPE]
        if all(np.isfinite(x)):
            U.setdefault((r["variant"], r["mode"], r["snr"]), []).append((x, fl(lb["eta_CH2"]), int(lb["cell"])))
with open(f"{RES}/variant_shift_net.tsv", "w") as fo:
    fo.write("variant\tmode\tsnr\tnet_shift\traw_cross_bias\n")
    for v in [v for v in ("noda", "hb343", "mai33", "ch2p15", "ch2m15", "da_p25", "da_m25") if any(r["variant"] == v for r in s3)]:
        for m in ("single", "dither", "nirspec"):
            for snr in ("0", "20", "30", "50", "80", "200"):
                X, y, c = (np.array(z) for z in zip(*U[("tdep", m, snr)])); mdl = make_pipeline(StandardScaler(), LinearRegression()).fit(X, y)
                Xv, yv, cv = (np.array(z) for z in zip(*U[(v, m, snr)]))
                pt, pv = np.clip(mdl.predict(X), 0, 1), np.clip(mdl.predict(Xv), 0, 1)
                d = [np.mean((pv - yv)[cv == k]) - np.mean((pt - y)[c == k]) for k in sorted(set(c))]
                raw = [r["cross_bias"] for r in s3 if r["variant"] == v and r["mode"] == m and r["snr"] == float(snr)]
                fo.write(f"{v}\t{m}\t{snr}\t{max(d, key=abs):+.4f}\t{max(raw, key=abs):+.4f}\n")
print("wrote variant_shift_net.tsv")
