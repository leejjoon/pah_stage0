# Generate publication figures for SPHEREx Stage 1 Phases 4-5 (reports/spherex_sr_v1/figures/).
#   python reports/spherex_sr_v1/make_figures.py <phase23_v2_dir> <sr_v1_dir> <out_fig_dir>
import csv, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../slice"))
import regress as R1  # noqa: E402
import regress_spherex as RS  # noqa: E402

P23, SR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5, "legend.fontsize": 8.0, "figure.dpi": 160})

res = json.load(open(os.path.join(SR, "results.json")))["tasks"]
orion_sub = json.load(open(os.path.join(SR, "orion/orion_subbands_miri.json")))
orion_spec = json.load(open(os.path.join(SR, "orion/orion_spectra_sampled.json")))
REGIONS = ["HII", "APDR", "DF1", "DF2", "DF3"]

# Reload test-set arrays for scatter plots in Fig 1
labs_list = R1.read(os.path.join(P23, "pop_v5_ch2_ch3_labels.csv"))
labs_map = {int(r["pop"]): r for r in labs_list}
n_main = len(labs_list)
perm = np.random.default_rng(0).permutation(n_main)
n1, n2 = int(0.7 * n_main), int(0.85 * n_main)
te_idx = perm[n2:]
ho_idx = perm[n1:]
ctrl_mask = np.array([int(r["ctrl"]) == 1 for r in labs_list])
f_true = np.array([float(r["f_aliph"]) for r in labs_list])
E_true = np.array([float(r["E_eV"]) for r in labs_list])

rows_s80 = {}
for r in R1.read(os.path.join(P23, "feat_main_tdep_v2b.csv")):
    if r["mode"] == "single" and float(r["snr"]) == 80.0 and int(r["real"]) == 0:
        rows_s80[int(r["pop"])] = r
F_s80 = RS.extract_features([rows_s80[i] for i in range(n_main)], labs_map)

# ------------------------------------------------------------------ Fig 1: f_aliph SR & Gate S2
fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))

# (a) RMSE(f_aliph) vs S/N
ax = axes[0]
snrs_plot = [0, 20, 30, 50, 80, 200]
x_pos = np.arange(len(snrs_plot))
curves = [
    ("main|single|snr80|M1", "one_feat", "SPHEREx 1-feat", "C7", "--", "o"),
    ("main|single|snr80|M1", "formula_full", "SPHEREx M1 PySR (c<=12)", "C0", "-", "s"),
    ("main|single|snr80|M2c", "formula_full", "SPHEREx+W3(cont) PySR", "C1", "-", "^"),
    ("main|single|snr80|M3", "formula_full", "SPHEREx+MIRI PySR", "C2", "-", "D"),
    ("main|nirspec|snr80|M1", "formula_full", "NIRSpec M1 PySR", "C3", "-.", "v"),
]
for tkey, pkey, lbl, col, ls, mk in curves:
    if tkey in res and pkey in res[tkey]["targets"]["f_aliph"]:
        sc = res[tkey]["targets"]["f_aliph"][pkey]["snr_curve"]
        ys = [sc[str(s)]["rmse"] for s in snrs_plot]
        ax.plot(x_pos, ys, color=col, ls=ls, marker=mk, ms=5, lw=1.6, label=lbl)
ax.axhline(0.03, color="k", ls=":", lw=1.0, label="0.03 reference")
ax.set_xticks(x_pos); ax.set_xticklabels(["clean", "20", "30", "50", "80", "200"])
ax.set_xlabel("Channel S/N at 3.3 µm peak")
ax.set_ylabel("Held-out test RMSE($f_{\\mathrm{aliph}}$)")
ax.set_title("(a) $f_{\\mathrm{aliph}}$ accuracy across S/N")
ax.set_ylim(0.012, 0.086)
ax.grid(alpha=0.25)
ax.legend(loc="upper right", frameon=True)

# (b) Predicted vs true f_aliph on test set (SPHEREx+MIRI M3 PySR full at S/N=80)
ax = axes[1]
t_m3 = res["main|single|snr80|M3"]["targets"]["f_aliph"]
eq_m3 = t_m3["formula_full"]["equation"]
cols_m3 = res["main|single|snr80|M3"]["features"]
fn_m3 = R1.compile_eq(eq_m3, cols_m3)
X_te_m3 = R1.mat(F_s80, cols_m3, te_idx)
p_te_m3 = RS.clip_pred(R1.evalf(fn_m3, X_te_m3), "f_aliph")
sc_pts = ax.scatter(f_true[te_idx], p_te_m3, c=E_true[te_idx], cmap="plasma", s=14, alpha=0.78, edgecolors="none")
cb = fig.colorbar(sc_pts, ax=ax, pad=0.02)
cb.set_label("$E_{\\mathrm{photon}}$ (eV)")
ax.plot([0, 0.155], [0, 0.155], "k--", lw=1.1)
ax.set_xlim(-0.005, 0.155); ax.set_ylim(-0.03, 0.175)
ax.set_xlabel("True $f_{\\mathrm{aliph}}$")
ax.set_ylabel("Predicted $\\hat{f}_{\\mathrm{aliph}}$ (SPHEREx+MIRI PySR)")
ax.set_title(f"(b) SPHEREx+MIRI PySR (S/N=80, RMSE={t_m3['formula_full']['test']:.3f})")
ax.grid(alpha=0.25)

# (c) Gate S2 pure-aromatic controls: naive 3.4/3.3 calibration vs M1 & M3 PySR vs E_photon
ax = axes[2]
ho_ctrl = np.array([i for i in ho_idx if ctrl_mask[i]], int)
tr_idx = perm[:n1]
# Fit naive rl = a + b f_aliph on train S/N=80 and invert
rl_tr, f_tr = F_s80["rl"][tr_idx], f_true[tr_idx]
b_inv, a_inv = np.polyfit(f_tr, rl_tr, 1)
p_ctrl_naive = (F_s80["rl"][ho_ctrl] - a_inv) / b_inv
p_ctrl_m3 = RS.clip_pred(R1.evalf(fn_m3, R1.mat(F_s80, cols_m3, ho_ctrl)), "f_aliph")
t_m1 = res["main|single|snr80|M1"]["targets"]["f_aliph"]
fn_m1 = R1.compile_eq(t_m1["formula_full"]["equation"], res["main|single|snr80|M1"]["features"])
p_ctrl_m1 = RS.clip_pred(R1.evalf(fn_m1, R1.mat(F_s80, res["main|single|snr80|M1"]["features"], ho_ctrl)), "f_aliph")

ax.scatter(E_true[ho_ctrl], p_ctrl_naive, color="C3", alpha=0.55, s=18, label=f"3.4/3.3 only (p95={np.percentile(p_ctrl_naive,95):.2f})")
ax.scatter(E_true[ho_ctrl], p_ctrl_m1, color="C0", alpha=0.65, s=18, marker="s", label=f"M1 PySR (p95={np.percentile(p_ctrl_m1,95):.2f})")
ax.scatter(E_true[ho_ctrl], p_ctrl_m3, color="C2", alpha=0.75, s=20, marker="D", label=f"M3 PySR (p95={np.percentile(p_ctrl_m3,95):.2f})")
ax.axhline(0.0, color="k", lw=0.9); ax.axhline(0.02, color="k", ls=":", lw=1.0)
ax.set_xlabel("$E_{\\mathrm{photon}}$ (eV) on $f_{\\mathrm{aliph}}=0$ controls")
ax.set_ylabel("False-positive $\\hat{f}_{\\mathrm{aliph}}$ (S/N=80)")
ax.set_title("(c) Excitation bias removal on controls")
ax.set_ylim(-0.10, 0.22)
ax.grid(alpha=0.25)
ax.legend(loc="upper left", frameon=True)

fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_f_aliph_sr.png"))
plt.close(fig)

# ------------------------------------------------------------------ Fig 2: Gate S3 eta_CH2 (OLS vs PySR vs RF)
fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))

# (a) Cell-by-cell RMSE at S/N=80 (5-fold GKF OLS vs RF, plus held-out PySR)
ax = axes[0]
for mode, m_lbl, col_ols, col_rf, col_sr in [
    ("single", "SPHEREx R=35", "C0", "C0", "navy"),
    ("nirspec", "NIRSpec R=2700", "C3", "C3", "darkred"),
]:
    tk = f"s3|{mode}|snr80|M1"
    gkf = res[tk]["targets"]["eta_CH2"]["gkf5_s3_comparison"]
    cks = sorted(gkf.keys(), key=int)
    fs = [gkf[c]["f_real"] for c in cks]
    ax.plot(fs, [gkf[c]["ols_rmse"] for c in cks], color=col_ols, ls="--", marker="o", ms=4.5, lw=1.3, label=f"{m_lbl} OLS (5-fold)")
    ax.plot(fs, [gkf[c]["rf_rmse"] for c in cks], color=col_rf, ls="-", marker="s", ms=5.0, lw=1.8, label=f"{m_lbl} RF (5-fold)")
    if "formula_full" in res[tk]["targets"]["eta_CH2"]:
        s3h = res[tk]["targets"]["eta_CH2"]["formula_full"]["gate_s3_held"]["by_snr"]["80"]["cells"]
        ax.plot(fs, [s3h[c]["rmse"] for c in cks], color=col_sr, ls=":", marker="^", ms=5.0, lw=1.6, label=f"{m_lbl} PySR (held)")
ax.axhline(0.20, color="k", ls="--", lw=1.0, label="Gate S3 0.20 target")
ax.axhline(0.2887, color="gray", ls=":", lw=1.0, label="Uniform null (0.289)")
ax.set_xlabel("Realised $f_{\\mathrm{aliph}}$")
ax.set_ylabel("RMSE($\\eta_{\\mathrm{CH_2}}$) at S/N = 80")
ax.set_title("(a) $\\eta_{\\mathrm{CH_2}}$ regression across $f_{\\mathrm{aliph}}$")
ax.set_ylim(0.06, 0.34)
ax.grid(alpha=0.25)
ax.legend(loc="lower left", fontsize=7.2, frameon=True)

# (b) Binary CH2 vs CH3 AUC across f_aliph
ax = axes[1]
for tk, snr_k, lbl, col, ls, mk in [
    ("s3|single|snr30|M1", "30", "SPHEREx S/N=30 (RF)", "C1", "--", "o"),
    ("s3|single|snr80|M1", "80", "SPHEREx S/N=80 (RF)", "C0", "-", "s"),
    ("s3|single|snr200|M1", "200", "SPHEREx S/N=200 (RF)", "C2", "-", "^"),
    ("s3|nirspec|snr80|M1", "80", "NIRSpec S/N=80 (RF)", "C3", "-.", "D"),
]:
    if tk in res:
        gkf = res[tk]["targets"]["eta_CH2"]["gkf5_s3_comparison"]
        cks = sorted(gkf.keys(), key=int)
        ax.plot([gkf[c]["f_real"] for c in cks], [gkf[c]["rf_auc"] for c in cks], color=col, ls=ls, marker=mk, ms=5, lw=1.6, label=lbl)
ax.axhline(0.85, color="k", ls="--", lw=1.0, label="AUC = 0.85")
ax.set_xlabel("Realised $f_{\\mathrm{aliph}}$")
ax.set_ylabel("AUC (pure $\\mathrm{CH_2}$ vs. pure $\\mathrm{CH_3}$)")
ax.set_title("(b) Carrier-family classification AUC")
ax.set_ylim(0.55, 1.03)
ax.grid(alpha=0.25)
ax.legend(loc="lower right", frameon=True)

# (c) Rule-variant systematic shifts on eta_CH2 (PySR full, f >= 0.15, S/N=80)
ax = axes[2]
vlist = ["da_p25", "da_m25", "mai33", "hb343", "ch2p15", "ch2m15", "noda"]
x_v = np.arange(len(vlist))
w_b = 0.36
for off, tk, lbl, col in [
    (-w_b / 2, "s3|single|snr80|M1", "SPHEREx R=35 PySR", "C0"),
    (+w_b / 2, "s3|nirspec|snr80|M1", "NIRSpec R=2700 PySR", "C3"),
]:
    vdict = res[tk]["targets"]["eta_CH2"]["formula_full"]["gate_s3_held"]["variants_snr80"]
    vals = [vdict[v]["mean_f15"] for v in vlist]
    ax.bar(x_v + off, vals, width=w_b, color=col, alpha=0.82, label=lbl)
ax.axhline(0, color="k", lw=0.8)
ax.axhspan(-0.05, 0.05, color="green", alpha=0.10, label="$\\pm 0.05$ band")
ax.set_xticks(x_v); ax.set_xticklabels(["$\\Delta A$+25%", "$\\Delta A$-25%", "mai33", "hb343", "ch2+15", "ch2-15", "no-$\\Delta A$"], rotation=28, ha="right")
ax.set_ylabel("Mean net shift $\\Delta\\hat{\\eta}_{\\mathrm{CH_2}}$ ($f\\geq 0.15$)")
ax.set_title("(c) Rule-variant systematics on $\\hat{\\eta}_{\\mathrm{CH_2}}$")
ax.grid(axis="y", alpha=0.25)
ax.legend(loc="lower left", frameon=True)

fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_eta_ch2_s3.png"))
plt.close(fig)

# ------------------------------------------------------------------ Fig 3: Mode 3 5-Parameter Recovery
fig, axes = plt.subplots(1, 5, figsize=(14.5, 3.6))
tgts_5 = [("f_aliph", "$f_{\\mathrm{aliph}}$"), ("eta_CH2", "$\\eta_{\\mathrm{CH_2}}$ ($f\\geq 0.03$)"),
          ("f_cation", "$f_{\\mathrm{cation}}$"), ("logNc", "$\\log_{10} N_{\\mathrm{C}}$ (dex)"), ("E_eV", "$E_{\\mathrm{photon}}$ (eV)")]
configs_5 = [
    ("main|single|snr80|MIRI", "MIRI\nonly", "C7"),
    ("main|single|snr80|M1", "SPHEREx\nonly", "C0"),
    ("main|single|snr80|M3", "SPHEREx\n+MIRI", "C2"),
    ("main|nirspec|snr80|M3", "NIRSpec\n+MIRI", "C3"),
]
for ax, (tg, t_lbl) in zip(axes, tgts_5):
    xs, rf_v, sr_v, c7_v, lbls, cols = [], [], [], [], [], []
    for k_i, (tk, clbl, col) in enumerate(configs_5):
        if tk in res and tg in res[tk]["targets"]:
            T = res[tk]["targets"][tg]
            xs.append(len(lbls)); lbls.append(clbl); cols.append(col)
            rf_v.append(T["rf"]["test"])
            sr_v.append(T["formula_full"]["test"] if "formula_full" in T else np.nan)
            c7_v.append(T["formula_compact"]["test"] if "formula_compact" in T else np.nan)
    xp = np.arange(len(lbls))
    ax.bar(xp - 0.18, rf_v, width=0.34, color=cols, alpha=0.55, label="Random Forest")
    ax.bar(xp + 0.18, sr_v, width=0.34, color=cols, alpha=0.95, edgecolor="k", lw=0.6, label="PySR (c<=12)")
    ax.plot(xp + 0.18, c7_v, "ko", ms=4.5, label="PySR (c<=7)")
    # Null reference
    null_v = res["main|single|snr80|M3"]["targets"][tg]["constant"]["test"]
    ax.axhline(null_v, color="gray", ls=":", lw=1.0, label="Null std")
    ax.set_xticks(xp); ax.set_xticklabels(lbls, fontsize=8.2)
    ax.set_title(t_lbl)
    if tg == "f_aliph":
        ax.set_ylabel("Held-out test RMSE (S/N = 80)")
        ax.legend(loc="upper right", fontsize=7.0, frameon=True)
    ax.grid(axis="y", alpha=0.25)

fig.suptitle("Survey Mode 3 Synergy: 5-Parameter PAH Recovery (SPHEREx R=35 + MIRI vs. MIRI-Only & NIRSpec + MIRI)", y=1.02, fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_mode3_5param.png"), bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ Fig 4: Orion Bar Spectra (R=2700 vs R=35 & Gas Lines)
fig, axes = plt.subplots(2, 5, figsize=(14.8, 6.2), sharex="row")
for j, reg in enumerate(REGIONS):
    sd = orion_spec["regions"][reg]
    ln = np.array(sd["nirspec_lam"]); fn_c = np.array(sd["nirspec_clean"]); fn_r = np.array(sd["nirspec_raw"])
    ls = np.array(sd["single_lam"]); fs_c = np.array(sd["single_clean"]); fs_r = np.array(sd["single_raw"]); fs_b = np.array(sd["single_bra"])

    # Continuum-normalized view around 3.15-3.65 um
    ax = axes[0, j]
    kn = (ln >= 3.15) & (ln <= 3.65)
    ks = (ls >= 3.10) & (ls <= 3.70)
    pk = fn_c[(ln > 3.27) & (ln < 3.31)].max()
    ax.plot(ln[kn], np.clip(fn_r[kn] / pk, 0, 1.35), color="0.78", lw=0.7, label="NIRSpec raw (gas lines)")
    ax.plot(ln[kn], fn_c[kn] / pk, color="C3", lw=1.1, label="NIRSpec R=2700 (cleaned)")
    ax.plot(ls[ks], fs_c[ks] / pk, "o-", color="C0", ms=4.5, lw=1.4, label="SPHEREx R=35 (cleaned)")
    for w_sb in (3.29, 3.40, 3.46, 3.51, 3.56):
        ax.axvline(w_sb, color="k", ls=":", lw=0.5, alpha=0.4)
    ax.set_xlim(3.15, 3.65); ax.set_ylim(0, 1.28)
    ax.set_title(f"Orion Bar: {reg}")
    if j == 0:
        ax.set_ylabel("Normalized $F_\\lambda / F_{\\lambda,3.29}$")
        ax.legend(loc="upper right", fontsize=7.0)
    ax.grid(alpha=0.2)

    # Bottom row: SPHEREx R=35 raw vs Br-alpha Case B subtracted vs fully line-cleaned over 2.7-4.15 um
    ax2 = axes[1, j]
    ks2 = (ls >= 2.70) & (ls <= 4.15)
    pk_s = fs_c[(ls > 3.20) & (ls < 3.36)].max()
    ax2.plot(ls[ks2], fs_r[ks2] / pk_s, "s--", color="C1", ms=3.5, lw=1.1, alpha=0.85, label="SPHEREx raw (with Pf$\\delta$/Br$\\alpha$/H$_2$)")
    ax2.plot(ls[ks2], fs_b[ks2] / pk_s, "^-.", color="C2", ms=3.8, lw=1.2, label="SPHEREx Br$\\alpha$ Case-B sub.")
    ax2.plot(ls[ks2], fs_c[ks2] / pk_s, "o-", color="C0", ms=3.8, lw=1.3, label="SPHEREx all-line cleaned")
    ax2.set_xlim(2.70, 4.15)
    ax2.set_ylim(0, min(max((fs_r[ks2] / pk_s).max() * 1.05, 1.3), 2.8))
    ax2.set_xlabel("Wavelength (µm)")
    if j == 0:
        ax2.set_ylabel("SPHEREx $F_\\lambda / F_{\\lambda,3.3}$")
        ax2.legend(loc="upper right", fontsize=6.8)
    ax2.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_orion_spectra.png"))
plt.close(fig)

# ------------------------------------------------------------------ Fig 5: Orion Bar Spatial Trends (HII -> DF3)
fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.9))
xr = np.arange(len(REGIONS))

# Helper to pull Orion predictions (val +/- mc_sd) at S/N=80 clean
def get_ori(tkey, tgt, pkey, key="clean|snr=80"):
    o = res[tkey]["targets"][tgt][pkey]["orion"][key]
    return np.array([o[r]["val"] for r in REGIONS]), np.array([o[r]["mc_sd"] for r in REGIONS])

# (a) f_aliph across HII -> DF3
ax = axes[0]
for tkey, pkey, key, lbl, col, mk, ls in [
    ("main|nirspec|snr80|M1", "formula_full", "clean|snr=-1", "NIRSpec M1 PySR (native err)", "C3", "D", "-"),
    ("main|single|snr80|M1", "formula_full", "clean|snr=80", "SPHEREx M1 PySR (S/N=80)", "C0", "s", "-"),
    ("main|single|snr80|M3", "formula_full", "clean|snr=80", "SPHEREx+MIRI M3 PySR (S/N=80)", "C2", "o", "-"),
    ("main|single|snr80|M3", "rf", "clean|snr=80", "SPHEREx+MIRI RF (S/N=80)", "darkgreen", "^", "--"),
    ("main|single|snr80|M1", "formula_full", "bra_sub|snr=80", "SPHEREx M1 PySR (Br$\\alpha$-sub)", "C1", "v", ":"),
]:
    v, e = get_ori(tkey, "f_aliph", pkey, key)
    ax.errorbar(xr, v, yerr=e, color=col, marker=mk, ls=ls, ms=5, lw=1.5, capsize=3, label=lbl)
ax.set_xticks(xr); ax.set_xticklabels(REGIONS)
ax.set_ylabel("Recovered $f_{\\mathrm{aliph}}$")
ax.set_title("(a) Aliphatic fraction across Orion Bar")
ax.grid(alpha=0.25)
ax.legend(loc="upper left", fontsize=6.8, frameon=True)

# (b) CH2 vs CH3 asymmetry: NIRSpec & SPHEREx eta_CH2 + empirical R=2700 red-wing & MIRI 7.25/6.85
ax = axes[1]
for tkey, pkey, key, lbl, col, mk, ls in [
    ("s3|nirspec|snr80|M1", "formula_full", "clean|snr=-1", "NIRSpec S3 PySR $\\hat{\\eta}_{\\mathrm{CH_2}}$", "C3", "D", "-"),
    ("s3|nirspec|snr80|M1", "rf", "clean|snr=-1", "NIRSpec S3 RF $\\hat{\\eta}_{\\mathrm{CH_2}}$", "darkred", "^", "--"),
    ("s3|single|snr80|M1", "formula_full", "clean|snr=80", "SPHEREx S3 PySR (S/N=80)", "C0", "s", "-"),
]:
    v, e = get_ori(tkey, "eta_CH2", pkey, key)
    ax.errorbar(xr, v, yerr=e, color=col, marker=mk, ls=ls, ms=5, lw=1.5, capsize=3, label=lbl)
# Overlay Peeters+2024 PAHG red-wing share (3.51+3.56)/3.4_narrow and MIRI (1 - 0.5 * I725/I685) trend on secondary / scaled axis
pahg_red = [orion_sub[r]["peeters2024"]["PAHG_red_share"] for r in REGIONS]
ax.plot(xr, pahg_red, "k*:", ms=7, lw=1.2, label="Peeters+24 (3.51+3.56)/3.4")
ax.set_xticks(xr); ax.set_xticklabels(REGIONS)
ax.set_ylim(-0.02, 1.05)
ax.set_ylabel("$\\hat{\\eta}_{\\mathrm{CH_2}}$ (1 = $-\\mathrm{CH_2}-$, 0 = $-\\mathrm{CH_3}$)")
ax.set_title("(b) Superhydrogenation vs. methylation")
ax.grid(alpha=0.25)
ax.legend(loc="upper right", fontsize=6.8, frameon=True)

# (c) Independent MIRI 7.25/6.85 (-CH3 umbrella / total bend) vs NIRSpec (3.40+3.46)/3.4_tot
ax = axes[2]
r725_685 = [orion_sub[r]["miri_ratios"]["I725_I685"] for r in REGIONS]
r685_112 = [orion_sub[r]["miri_ratios"]["I685_I112"] * 20.0 for r in REGIONS]
our_ch3_share = [1.0 - orion_sub[r]["our_r2700_subbands"]["red_share_narrow"] for r in REGIONS]
ax.plot(xr, r725_685, "s-", color="purple", ms=5.5, lw=1.6, label="MIRI $I_{7.25} / I_{6.85}$ ($-\\mathrm{CH_3}$ umbrella)")
ax.plot(xr, our_ch3_share, "o--", color="C1", ms=5.0, lw=1.5, label="NIRSpec $1 - (I_{3.51}+I_{3.56})/I_{3.4}$")
ax.plot(xr, r685_112, "^:", color="C2", ms=5.0, lw=1.4, label="$20 \\times I_{6.85} / I_{11.2}$")
ax.set_xticks(xr); ax.set_xticklabels(REGIONS)
ax.set_ylabel("Dimensionless bend / sub-band ratio")
ax.set_title("(c) MIRI 7.25/6.85 vs. NIRSpec sub-bands")
ax.grid(alpha=0.25)
ax.legend(loc="upper left", fontsize=6.8, frameon=True)

# (d) Mode 3 SPHEREx+MIRI f_cation & E_photon across Orion Bar
ax = axes[3]
fc_v, fc_e = get_ori("main|single|snr80|M3", "f_cation", "formula_full", "clean|snr=80")
ev_v, ev_e = get_ori("main|single|snr80|M3", "E_eV", "formula_full", "clean|snr=80")
ax.errorbar(xr, fc_v, yerr=fc_e, color="C0", marker="o", lw=1.6, capsize=3, label="$\\hat{f}_{\\mathrm{cation}}$ (M3 PySR)")
ax.set_ylabel("$\\hat{f}_{\\mathrm{cation}}$", color="C0")
ax.set_ylim(0, 1.0)
ax_r = ax.twinx()
ax_r.errorbar(xr, ev_v, yerr=ev_e, color="C3", marker="s", ls="--", lw=1.6, capsize=3, label="$\\hat{E}_{\\mathrm{photon}}$ (eV)")
ax_r.set_ylabel("$\\hat{E}_{\\mathrm{photon}}$ (eV)", color="C3")
ax_r.set_ylim(3, 13)
ax.set_xticks(xr); ax.set_xticklabels(REGIONS)
ax.set_title("(d) SPHEREx+MIRI $f_{\\mathrm{cation}}$ & $E_{\\mathrm{UV}}$")
ax.grid(alpha=0.25)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax_r.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.0, frameon=True)

fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_orion_trends.png"))
plt.close(fig)
print("Generated fig1..fig5 in", OUT, flush=True)
