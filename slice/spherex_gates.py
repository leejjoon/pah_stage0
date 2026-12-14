# Gates S2 and S3 of SPHEREx Stage 1 Phase 3 (SPHEREX_STAGE1_PLAN.md) from slice/measure_spherex.py tables.
#   python slice/spherex_gates.py <phase2 dir> <out dir> [feature suffix, e.g. _v2]
# Version 2 (2026-12-14; suffix _v2 = slice/measure_spherex.py v2 tables): S2 adds the excitation-corrected inverse
#   calibrations rl = a + b f + c . z with z = (c33, w33) "inv_c33", (c33, log Slin_33/IW3) "inv_m2" (+ WISE W3),
#   (c33, log Slin_33/I112, log I77/I112) "inv_m3" (+ MIRI); S3 drops the f_aliph = 0.02 cell (f_target < 0.03, plan:
#   eta is undefined at f -> 0) from training and scoring, and writes cross_bias_net (variant shift relative to the same
#   pooled model on tdep in the same cell; cross_bias includes that model's own bias).
# Inputs in <phase2 dir>: pop_v5_ch2_ch3_labels.csv, feat_main_tdep.csv, feat_main_var.csv, pop_s3grid_labels.csv,
# feat_s3_all.csv.
# f_aliph estimator (frozen before the gate is read; PySR comes in Phase 4): per (mode, S/N), ordinary least squares on
#   the training populations (variant tdep, every realisation) of f_aliph on X = [Slin_34/Slin_33, Slin_34_raw/Slin_33,
#   Sfit_34/Sfit_33, lam33, 1] ("multi"), and on [Slin_34/Slin_33, 1] alone ("ratio"). Both regress toward the mean
#   f_aliph when the features are noisy, which biases the controls upward; so also the classical (inverse) calibrations
#   "inv" (Slin_34/Slin_33 = a + b f, inverted) and "inv_lam33" (+ c lam33, the 3.3 um centroid as the excitation
#   proxy). "inv_self" calibrates the inverse on each variant's own training split (is a variant's false-positive
#   spread, not just its offset, smaller?). Coefficients -> s2_estimator.json.
# Gate S2: on the held-out pure-aromatic controls (f_aliph = 0), median f_hat (bias) and its 95th percentile, per
#   variant (tdep, hb343, noda, mai33), mode and S/N. Pass at S/N = 30: |median| < 0.005 and p95 < 0.02.
# Gate S3 (populations of pop_s3grid: f_aliph cells, eta 0 / 1 / uniform thirds). Primary: per (variant, mode, S/N)
#   ONE model on the shape features only [A34, lam34, W351, lam33] (no 3.4/3.3 amplitude: f_aliph is unknown in the sky),
#   pooled over all cells, 5-fold GroupKFold by population (the noise draws of one population stay in one fold), scored
#   per cell: AUC of pure CH2 (eta 1) against pure CH3 (eta 0) from a logistic regression, RMSE(eta) on the uniform third
#   from a linear regression clipped to [0, 1] (null = sd of eta), with a population bootstrap 16-84 % range. Single-
#   feature AUCs (A34, lam34, W351; CH2 = redder). Upper bound "fixedf": a per-cell model that also sees 3.4/3.3 (f known).
#   Also "pall": the same pooled model with the measured 3.4/3.3 ratios added (observables; pooled over cells, so they
#   cannot stand in for eta at a known f). Threshold per (variant, mode, S/N), on pall: the smallest realised f_aliph
#   cell from which on RMSE <= 0.20 and AUC >= 0.85 (point), and with the 84th-percentile bootstrap RMSE <= 0.20 (robust). Variants: scored with their own pooled models,
#   and the tdep pooled model applied to them ("cross_bias", mean predicted - true eta on the uniform third).
# Also: eta regression on the main populations (train -> held-out, f_aliph >= 0.03) per mode and S/N.
import csv, json, os, sys
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

P, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True); SUF = sys.argv[3] if len(sys.argv) > 3 else ""
V2 = SUF.startswith("_v2"); FMIN = 0.03 if V2 else -1.0
fl = lambda x: float(x) if x not in ("", "nan") else np.nan
SNRS = (0.0, 20.0, 30.0, 50.0, 80.0, 200.0); MODES = ("single", "dither", "nirspec")
ETAF = ["A34", "lam34", "W351", "lam33", "rl", "rf"]


def load(path, labels):
    L = {int(r["pop"]): r for r in csv.DictReader(open(labels))}
    rows = []
    for r in csv.DictReader(open(path)):
        d = {k: (v if k in ("variant", "mode", "split") else fl(v)) for k, v in r.items()}
        lb = L[int(d["pop"])]
        d["rl"] = d["Slin_34"] / d["Slin_33"]
        if "IW3" in d:
            lg = lambda a, b: float(np.log10(a / b)) if a > 0 and b > 0 else np.nan
            d["l33w3"] = lg(d["Slin_33"], d["IW3"]); d["l33112"] = lg(d["Slin_33"], d["I112"]); d["l77112"] = lg(d["I77"], d["I112"])
        d["rraw"] = d["Slin_34_raw"] / d["Slin_33"]; d["rf"] = d["Sfit_34"] / d["Sfit_33"] if d["Sfit_33"] > 0 else np.nan
        d.update(f_aliph=fl(lb["f_aliph"]), eta=fl(lb["eta_CH2"]), f_target=fl(lb["f_aliph_target"]),
                 cell=lb.get("cell", ""), eta_set=lb.get("eta_set", ""), E=fl(lb["E_eV"]))
        rows.append(d)
    return rows


def Xs(rows, cols):
    X = np.array([[r[c] for c in cols] for r in rows], float); return X


log = []
Pr = lambda *a: (print(*a, flush=True), log.append(" ".join(str(x) for x in a)))
main = load(f"{P}/feat_main_tdep{SUF}.csv", f"{P}/pop_v5_ch2_ch3_labels.csv") + load(f"{P}/feat_main_var{SUF}.csv", f"{P}/pop_v5_ch2_ch3_labels.csv")
G = defaultdict(list)
for r in main:
    G[(r["variant"], r["mode"], r["snr"], r["split"])].append(r)
# variants present in the tables (da_p25 / da_m25 exist from the v2 rules run on, 2026-12-14)
VS2 = [v for v in ("tdep", "hb343", "noda", "mai33", "da_p25", "da_m25") if any(k[0] == v for k in G)]

# ------------------------------------------------------------------ Gate S2
EST = {"multi": ["rl", "rraw", "rf", "lam33"], "ratio": ["rl"]}
coef = {}; s2 = []
for m in MODES:
    for snr in SNRS:
        tr = [r for r in G[("tdep", m, snr, "train")] if all(np.isfinite([r[c] for c in EST["multi"]]))]
        INV = [("inv", ["rl"]), ("inv_lam33", ["rl", "lam33"]), ("inv_self", ["rl"])]
        if V2:
            INV += [("inv_c33", ["rl", "c33", "w33"]), ("inv_m2", ["rl", "c33", "l33w3"]), ("inv_m3", ["rl", "c33", "l33112", "l77112"])]
            tr = [r for r in tr if all(np.isfinite([r[c] for c in ("c33", "w33", "l33w3", "l33112", "l77112")]))]
        for en, cols in list(EST.items()) + INV:
            y = np.array([r["f_aliph"] for r in tr])
            if en == "inv_self":
                pass                                                                  # calibrated per variant below
            elif en.startswith("inv"):                                                # classical calibration: rl = a + b f (+ c lam33), inverted
                Z = np.column_stack([y] + [[r[c] for r in tr] for c in cols[1:]]); cal = LinearRegression().fit(Z, [r["rl"] for r in tr])
                mdl = type("Inv", (), {"predict": staticmethod(lambda X, cal=cal: (X[:, 0] - cal.intercept_ - (X[:, 1:] @ cal.coef_[1:] if X.shape[1] > 1 else 0)) / cal.coef_[0])})
                coef[f"{m}|{snr:g}|{en}"] = dict(cols=cols, calib="rl = a + b f" + "".join(f" + c_{c} {c}" for c in cols[1:]), coef=cal.coef_.tolist(), intercept=float(cal.intercept_))
            else:
                X = Xs(tr, cols); mdl = LinearRegression().fit(X, y); coef[f"{m}|{snr:g}|{en}"] = dict(cols=cols, coef=mdl.coef_.tolist(), intercept=float(mdl.intercept_))
            for v in VS2:
                if en == "inv_self":
                    trv = [r for r in G[(v, m, snr, "train")] if np.isfinite(r["rl"])]
                    cal = LinearRegression().fit(np.array([[r["f_aliph"]] for r in trv]), [r["rl"] for r in trv])
                    mdl = type("Inv", (), {"predict": staticmethod(lambda X, cal=cal: (X[:, 0] - cal.intercept_) / cal.coef_[0])})
                ho = [r for r in G[(v, m, snr, "held")] if all(np.isfinite([r[c] for c in cols]))]
                c0 = [r for r in ho if r["f_target"] == 0.0]; al = [r for r in ho if r["f_target"] > 0]
                if not c0:
                    continue
                fh = mdl.predict(Xs(c0, cols)); fa = mdl.predict(Xs(al, cols)) - np.array([r["f_aliph"] for r in al])
                s2.append(dict(mode=m, snr=snr, estimator=en, variant=v, n_ctrl=len(c0), bias_median=np.median(fh), p95=np.percentile(fh, 95),
                               spread=np.percentile(fh, 95) - np.median(fh),
                               p05=np.percentile(fh, 5), rmse_all=float(np.sqrt(np.mean(fa ** 2))), r_E=float(np.corrcoef(fh, [r["E"] for r in c0])[0, 1])))
json.dump(coef, open(f"{OUT}/s2_estimator.json", "w"), indent=1)
with open(f"{OUT}/gate_s2.tsv", "w") as fo:
    k = list(s2[0]); fo.write("\t".join(k) + "\n")
    for r in s2:
        fo.write("\t".join(f"{r[c]:.5g}" if isinstance(r[c], float) else str(r[c]) for c in k) + "\n")
Pr("Gate S2 (held-out pure-aromatic controls; f_hat median / p95; pass |median| < 0.005 and p95 < 0.02 at S/N 30):")
for r in s2:
    if r["snr"] in (0.0, 30.0, 80.0, 200.0) and (r["estimator"].startswith("inv") or r["variant"] == "tdep"):
        ok = abs(r["bias_median"]) < 0.005 and r["p95"] < 0.02
        Pr(f"  {r['mode']:7s} S/N {r['snr']:>3.0f} {r['estimator']:5s} {r['variant']:6s} n={r['n_ctrl']:3d}: median {r['bias_median']:+.4f}, "
           f"p95 {r['p95']:.4f} (p95 - median {r['spread']:.4f}), p05 {r['p05']:+.4f}, r(f_hat, E) {r['r_E']:+.2f}; f_aliph RMSE on aliphatic held-out {r['rmse_all']:.4f}"
           + ("  PASS" if (ok and r['snr'] == 30.0) else ("  FAIL" if r['snr'] == 30.0 else "")))

# ------------------------------------------------------------------ eta on the main populations
Pr("eta_CH2 on the main populations (train -> held-out, f_aliph >= 0.03; linear on " + ",".join(ETAF) + "; null = sd):")
eta_main = []
for m in MODES:
    for snr in SNRS:
        tr = [r for r in G[("tdep", m, snr, "train")] if r["f_aliph"] >= 0.03 and all(np.isfinite([r[c] for c in ETAF]))]
        ho = [r for r in G[("tdep", m, snr, "held")] if r["f_aliph"] >= 0.03 and all(np.isfinite([r[c] for c in ETAF]))]
        mdl = make_pipeline(StandardScaler(), LinearRegression()).fit(Xs(tr, ETAF), [r["eta"] for r in tr])
        pe = np.clip(mdl.predict(Xs(ho, ETAF)), 0, 1); ye = np.array([r["eta"] for r in ho])
        eta_main.append((m, snr, float(np.sqrt(np.mean((pe - ye) ** 2))), float(ye.std()), len(ho)))
        Pr(f"  {m:7s} S/N {snr:>3.0f}: RMSE {eta_main[-1][2]:.3f} (null {eta_main[-1][3]:.3f}, n {len(ho)})")

# ------------------------------------------------------------------ Gate S3
s3rows = load(f"{P}/feat_s3_all{SUF}.csv", f"{P}/pop_s3grid_labels.csv")
S = defaultdict(list)
for r in s3rows:
    S[(r["variant"], r["mode"], r["snr"], int(r["cell"]))].append(r)
VS3 = [v for v in ("tdep", "hb343", "noda", "mai33", "ch2p15", "ch2m15", "da_p25", "da_m25") if any(k[0] == v for k in S)]
s3rows = [r for r in s3rows if r["f_target"] >= FMIN]
cells = sorted({int(r["cell"]) for r in s3rows})
fcell = {c: np.median([r["f_aliph"] for r in s3rows if int(r["cell"]) == c and r["variant"] == "tdep"]) for c in cells}
ftgt = {c: np.median([r["f_target"] for r in s3rows if int(r["cell"]) == c]) for c in cells}
SHAPE = ["A34", "lam34", "W351", "lam33"]                                            # shape only: no 3.4/3.3 amplitude
fset = {(c, es): np.median([r["f_aliph"] for r in s3rows if int(r["cell"]) == c and r["eta_set"] == es and r["variant"] == "tdep"])
        for c in cells for es in ("pure0", "pure1", "uniform")}
rng_b = np.random.default_rng(0)


def boot_rmse(pe, ye, pops, nb=300):
    up = np.unique(pops); idx = {u: np.where(pops == u)[0] for u in up}; out = []
    for _ in range(nb):
        k = np.concatenate([idx[u] for u in rng_b.choice(up, up.size)]); out.append(np.sqrt(np.mean((pe[k] - ye[k]) ** 2)))
    return np.percentile(out, [16, 84])


res = []; pooled = {}
for v in VS3:
    for m in MODES:
        for snr in SNRS:
            rr = [r for c in cells for r in S[(v, m, snr, c)] if all(np.isfinite([r[k] for k in ETAF]))]
            pure = [r for r in rr if r["eta_set"] in ("pure0", "pure1")]; uni = [r for r in rr if r["eta_set"] == "uniform"]
            yb = np.array([1 if r["eta_set"] == "pure1" else 0 for r in pure]); ye = np.array([r["eta"] for r in uni])
            gp, gu = np.array([r["pop"] for r in pure]), np.array([r["pop"] for r in uni])
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)); reg = make_pipeline(StandardScaler(), LinearRegression())
            pp = cross_val_predict(clf, Xs(pure, SHAPE), yb, cv=GroupKFold(5), groups=gp, method="predict_proba")[:, 1]
            pe = np.clip(cross_val_predict(reg, Xs(uni, SHAPE), ye, cv=GroupKFold(5), groups=gu), 0, 1)
            ppa = cross_val_predict(clf, Xs(pure, ETAF), yb, cv=GroupKFold(5), groups=gp, method="predict_proba")[:, 1]   # + measured 3.4/3.3
            pea = np.clip(cross_val_predict(reg, Xs(uni, ETAF), ye, cv=GroupKFold(5), groups=gu), 0, 1)
            if v == "tdep":
                pooled[(m, snr)] = (clf.fit(Xs(pure, SHAPE), yb), reg.fit(Xs(uni, SHAPE), ye))
            cp = np.array([int(r["cell"]) for r in pure]); cu = np.array([int(r["cell"]) for r in uni])
            for c in cells:
                kp, ku = cp == c, cu == c
                out = dict(variant=v, mode=m, snr=snr, cell=c, f_target=ftgt[c], f_real=fcell[c], f_pure0=fset[(c, "pure0")], f_pure1=fset[(c, "pure1")],
                           f_uni=fset[(c, "uniform")], n_pure=int(kp.sum()), n_uni=int(ku.sum()))
                for k in ("A34", "lam34", "W351"):
                    out[f"auc_{k}"] = roc_auc_score(yb[kp], [pure[i][k] for i in np.where(kp)[0]])
                out["auc_cv"] = roc_auc_score(yb[kp], pp[kp])
                out["rmse_cv"] = float(np.sqrt(np.mean((pe[ku] - ye[ku]) ** 2))); out["null"] = float(ye[ku].std())
                out["rmse_lo"], out["rmse_hi"] = boot_rmse(pe[ku], ye[ku], gu[ku])
                out["auc_pall"] = roc_auc_score(yb[kp], ppa[kp]); out["rmse_pall"] = float(np.sqrt(np.mean((pea[ku] - ye[ku]) ** 2)))
                out["rmse_pall_lo"], out["rmse_pall_hi"] = boot_rmse(pea[ku], ye[ku], gu[ku])
                # fixed-f upper bound: per-cell model with the 3.4/3.3 amplitudes as well (f known), grouped folds
                pc = [pure[i] for i in np.where(kp)[0]]; uc = [uni[i] for i in np.where(ku)[0]]
                pp2 = cross_val_predict(clf, Xs(pc, ETAF), yb[kp], cv=GroupKFold(5), groups=gp[kp], method="predict_proba")[:, 1]
                pe2 = np.clip(cross_val_predict(reg, Xs(uc, ETAF), ye[ku], cv=GroupKFold(5), groups=gu[ku]), 0, 1)
                out["auc_fixedf"] = roc_auc_score(yb[kp], pp2); out["rmse_fixedf"] = float(np.sqrt(np.mean((pe2 - ye[ku]) ** 2)))
                res.append(out)
for out in res:                                                                       # pooled tdep shape models applied to the variants
    uni = [r for r in S[(out["variant"], out["mode"], out["snr"], out["cell"])] if r["eta_set"] == "uniform" and all(np.isfinite([r[k] for k in ETAF]))]
    pe = np.clip(pooled[(out["mode"], out["snr"])][1].predict(Xs(uni, SHAPE)), 0, 1); ye = np.array([r["eta"] for r in uni])
    out["cross_bias"] = float(np.mean(pe - ye)) if out["variant"] != "tdep" else 0.0
    ut = [r for r in S[("tdep", out["mode"], out["snr"], out["cell"])] if r["eta_set"] == "uniform" and all(np.isfinite([r[k] for k in ETAF]))]
    pt = np.clip(pooled[(out["mode"], out["snr"])][1].predict(Xs(ut, SHAPE)), 0, 1)
    out["cross_bias_net"] = out["cross_bias"] - float(np.mean(pt - np.array([r["eta"] for r in ut]))) if out["variant"] != "tdep" else 0.0
with open(f"{OUT}/gate_s3.tsv", "w") as fo:
    k = list(res[0]); fo.write("\t".join(k) + "\n")
    for r in res:
        fo.write("\t".join(f"{r[c]:.5g}" if isinstance(r[c], (float, np.floating)) else str(r[c]) for c in k) + "\n")
Pr("Gate S3 cells: f_aliph target -> realised median (pure CH3 / pure CH2 / uniform): " + ", ".join(f"{ftgt[c]:.2f}->{fset[(c, 'pure0')]:.3f}/{fset[(c, 'pure1')]:.3f}/{fset[(c, 'uniform')]:.3f}" for c in cells))
Pr("  models pooled over cells (GroupKFold by population, scored per cell): 'pooled+ratio' on A34, lam34, W351, lam33 + the measured Slin and Sfit 3.4/3.3 (the gate's threshold); 'shape-only' without the ratios; 'fixed-f' per-cell model with the ratios (f known; upper bound)")
thr = {}
for v in VS3:
    for m in MODES:
        for snr in SNRS:
            rr = sorted([r for r in res if r["variant"] == v and r["mode"] == m and r["snr"] == snr], key=lambda r: r["cell"])
            ok = [r["rmse_pall"] <= 0.20 and r["auc_pall"] >= 0.85 for r in rr]                # threshold on the pooled model with 3.4/3.3
            okr = [r["rmse_pall_hi"] <= 0.20 and r["auc_pall"] >= 0.85 for r in rr]          # robust: the 84th-pct bootstrap RMSE passes too
            first = next((rr[i]["f_real"] for i in range(len(rr)) if all(ok[i:])), None)
            firstr = next((rr[i]["f_real"] for i in range(len(rr)) if all(okr[i:])), None); thr[(v, m, snr)] = (first, firstr)
            if v == "tdep" or snr in (80.0, 200.0):
                Pr(f"  {v:6s} {m:7s} S/N {snr:>3.0f}: pooled+ratio RMSE " + " ".join(f"{r['rmse_pall']:.2f}" for r in rr) + " AUC " + " ".join(f"{r['auc_pall']:.2f}" for r in rr)
                   + " | shape-only RMSE " + " ".join(f"{r['rmse_cv']:.2f}" for r in rr) + " AUC " + " ".join(f"{r['auc_cv']:.2f}" for r in rr)
                   + " | fixed-f RMSE " + " ".join(f"{r['rmse_fixedf']:.2f}" for r in rr) + " AUC " + " ".join(f"{r['auc_fixedf']:.2f}" for r in rr)
                   + f" | threshold f_aliph {first if first is None else round(first, 3)} (robust {firstr if firstr is None else round(firstr, 3)})"
                   + ("" if v == "tdep" else " | cross bias " + " ".join(f"{r['cross_bias']:+.2f}" for r in rr)))
json.dump({f"{k[0]}|{k[1]}|{k[2]:g}": dict(point=v[0], robust_84pct=v[1]) for k, v in thr.items()}, open(f"{OUT}/gate_s3_thresholds.json", "w"), indent=1)
open(f"{OUT}/gates_summary.txt", "w").write("\n".join(log) + "\n")

# ------------------------------------------------------------------ figure: S3 map (tdep)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 3, figsize=(14, 7.5), sharey=True)
for j, m in enumerate(MODES):
    for i, (key, lab, cmap, vmin, vmax) in enumerate((("rmse_pall", "RMSE(η_CH2), pooled CV", "viridis_r", 0.05, 0.30), ("auc_pall", "AUC pure CH2 vs CH3, pooled CV", "viridis", 0.5, 1.0))):
        Z = np.array([[next(r[key] for r in res if r["variant"] == "tdep" and r["mode"] == m and r["snr"] == s and r["cell"] == c) for c in cells] for s in SNRS[1:]])
        a = ax[i, j]; im = a.imshow(Z, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        for (yy, xx), z in np.ndenumerate(Z):
            good = (z <= 0.20) if key == "rmse_pall" else (z >= 0.85)
            a.text(xx, yy, f"{z:.2f}", ha="center", va="center", fontsize=7.5, color="white" if (z > 0.2 if key == "rmse_pall" else z < 0.75) else "black",
                   fontweight="bold" if good else "normal")
        a.set_xticks(range(len(cells))); a.set_xticklabels([f"{fcell[c]:.3f}" for c in cells], fontsize=7.5)
        a.set_yticks(range(len(SNRS) - 1)); a.set_yticklabels([f"{s:.0f}" for s in SNRS[1:]])
        a.set_title(f"{m}: {lab}", fontsize=9.5)
        if i == 1:
            a.set_xlabel("realised f_aliph (cell median)")
        if j == 0:
            a.set_ylabel("S/N per channel at 3.3 µm peak")
        plt.colorbar(im, ax=a, fraction=0.04)
fig.suptitle("Gate S3 (variant tdep; one model per mode and S/N pooled over cells, shape features + measured 3.4/3.3): bold = RMSE ≤ 0.20 / AUC ≥ 0.85.\n single = SPHEREx Band 4 one pointing (R = 35, 17 ch); dither = 4× sampled; nirspec = R 2700",
             fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f"{OUT}/gate_s3_map.png", dpi=110)
