# SPHEREx Stage 1 Phases 4-5: Symbolic regression (PySR), Random Forest ceilings, Gate S2/S3 non-linear evaluation,
# rule-variant systematics, and JWST Orion Bar (HII -> DF3) benchmark across Survey Modes 1-3 (SPHEREX_STAGE1_PLAN.md).
# Runs on x86_64 (z2mini) with uv + PySR 2.7.2.
#
# Usage:
#   python slice/regress_spherex.py <phase23_v2_dir> <out_dir> [--orion feat_orion_spherex.csv]
#       [--tasks <task_spec_list>] [--niter 200] [--procs 10] [--rf-jobs 10] [--merge dir1 dir2 ...]
#
# Task spec format (comma-separated in --tasks, or "all"):
#   main:<mode>:<snr>:<set>:<targets_plus_sep>[+pysr]
#   s3:<mode>:<snr>:<set>:eta_CH2[+pysr]
#
# Observable sets (all ratios dimensionless; wavelength offsets in um relative to 3.29 / 3.40 um):
#   M1      SPHEREx-only (or NIRSpec-only) 3.2-3.6 um: rl, rfit, W351, A34, dlam34, dc33, w33, dlam33 (+ fw33 on nirspec)
#   M1_lin  Non-parametric Slin-only 3.2-3.6 um: rl, rraw, A34, dlam34, dc33, w33
#   M2      SPHEREx + WISE W3 (PAH-only optimistic bound): M1 + r33_W3 (= Slin_33 / IW3)
#   M2c     SPHEREx + WISE W3 (realistic dust-continuum-included W3): M1 + r33_W3c (= Slin_33 / IW3_tot)
#   M3      SPHEREx + MIRI 6.2-12.7 um: M1 + s62, s77, s86, s127, s33 (band / I112)
#   MIRI    MIRI-only baseline (no 3.3-3.6 um): s62, s77, s86, s127
import argparse, csv, json, os, sys, time, warnings
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regress as R1  # noqa: E402

fl = R1.fl
rmse = R1.rmse
HC_K = 1.438776877
W3_GRID = np.linspace(7.6, 16.4, 177)
VARIANTS = ("da_p25", "da_m25", "noda", "mai33", "hb343", "ch2p15", "ch2m15")
SNRS_ALL = (0.0, 20.0, 30.0, 50.0, 80.0, 200.0)
ABS_TARGET = {"f_aliph": 0.03, "eta_CH2": 0.20, "f_cation": 0.10, "logNc": 0.05, "E_eV": 1.5}
BOUNDS = {"f_aliph": (-0.5, 1.0), "eta_CH2": (0.0, 1.0), "f_cation": (0.0, 1.0), "logNc": (1.0, 2.6), "E_eV": (0.5, 20.0)}
NUIS_COLS = ["f_cation", "logNc", "E_eV", "f_aliph", "eta_CH2", "solo_frac", "trio_frac", "quartet_frac", "N_frac", "own_frac", "cont_level"]

BASE_M1 = ["rl", "rfit", "W351", "A34", "dlam34", "dc33", "w33", "dlam33"]
SETS_DEF = {
    "M1": BASE_M1,
    "M1_lin": ["rl", "rraw", "A34", "dlam34", "dc33", "w33"],
    "M2": BASE_M1 + ["r33_W3"],
    "M2c": BASE_M1 + ["r33_W3c"],
    "M3": BASE_M1 + ["s62", "s77", "s86", "s127", "s33"],
    "MIRI": ["s62", "s77", "s86", "s127"],
}


def set_cols(sname, mode):
    cols = list(SETS_DEF[sname])
    if mode == "nirspec" and sname in ("M1", "M2", "M2c", "M3"):
        cols.append("fw33")
    return cols


def synth_w3_cont(labels_by_pop, pop_ids, I112):
    """Synthesize realistic 7.6-16.4 um dust continuum under WISE W3 from each population's (cont_type, cont_par, cont_level),
    following slice/measure.py: continuum at 11.25 um = 0.3 * cont_level * peak_11.2, with peak_11.2 ~ I112 / 0.020
    (calibrated so median IW3_pah / IW3_tot ~ 0.38, matching Orion Bar APDR/DF1-DF3 0.26-0.52)."""
    out = np.zeros(len(pop_ids))
    # Precompute Orion-like multi-T MBB shape on W3_GRID (1 at 11.25 um)
    nu_w = 1e4 / W3_GRID
    nu_0 = 1e4 / 11.25
    orion_shape = (
        0.55 * (nu_w ** 5 / np.expm1(HC_K * nu_w / 200.0)) / (nu_0 ** 5 / np.expm1(HC_K * nu_0 / 200.0))
        + 0.45 * (nu_w ** 5 / np.expm1(HC_K * nu_w / 120.0)) / (nu_0 ** 5 / np.expm1(HC_K * nu_0 / 120.0))
    )
    for idx, pid in enumerate(pop_ids):
        lb = labels_by_pop.get(int(pid))
        if lb is None or not np.isfinite(I112[idx]) or I112[idx] <= 0:
            continue
        ct = lb.get("cont_type", "orion")
        par = float(lb.get("cont_par", 0.5))
        lev = float(lb.get("cont_level", 1.0))
        if ct == "orion":
            sh = orion_shape
        elif ct == "pl":
            sh = (W3_GRID / 11.25) ** (1.5 + 2.0 * par)
        else:
            T = 150.0 * (500.0 / 150.0) ** par
            f = lambda w: (1e4 / w) ** 4.5 / np.expm1(HC_K * (1e4 / w) / T)
            sh = f(W3_GRID) / f(11.25)
        # In slice/measure.py, Win_11.2 = int (pah / w^2) dw over 10.9-11.7 (FWHM ~ 0.22 um -> Win_11.2 ~ pk * 0.22 / 11.25^2 = 0.00174 * pk)
        # and continuum I_nu(11.25) = 0.3 * lev * pk -> int (cont / w^2) dw = 0.3 * lev * (I112 / 0.00174) * int (sh / w^2) dw
        pk_equiv = I112[idx] / 0.00174
        out[idx] = float(0.3 * lev * pk_equiv * np.trapezoid(sh / W3_GRID ** 2, W3_GRID))
    return out


def extract_features(rows, labels_by_pop=None):
    """Build feature arrays from measure_spherex.py v2b rows."""
    n = len(rows)
    C = {}
    num_keys = ("Slin_33", "Slin_34", "Slin_34_raw", "Sfit_33", "Sfit_34", "W351", "A34", "A34_raw",
                "lam34", "lam34_raw", "c33", "w33", "lam33", "fw33", "tau_ice", "tau_fit",
                "I62", "I77", "I86", "I112", "I127", "IW3", "IW3_tot")
    for k in num_keys:
        if k in rows[0]:
            C[k] = np.array([fl(r.get(k)) for r in rows])
    F = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        s33_ok = np.isfinite(C["Slin_33"]) & (C["Slin_33"] > 0)
        sf33_ok = np.isfinite(C["Sfit_33"]) & (C["Sfit_33"] > 0)
        F["rl"] = np.where(s33_ok, C["Slin_34"] / C["Slin_33"], np.nan)
        F["rraw"] = np.where(s33_ok, C["Slin_34_raw"] / C["Slin_33"], np.nan)
        F["rfit"] = np.where(sf33_ok, C["Sfit_34"] / C["Sfit_33"], np.nan)
        # When Sfit_34 == 0 (pure-aromatic spectra), W351 is 0/0 -> set to 0.0 rather than dropping pure-aromatic controls!
        F["W351"] = np.where(np.isfinite(C["W351"]), C["W351"], np.where(C["Sfit_34"] == 0, 0.0, np.nan))
        F["A34"] = C["A34"]
        F["A34_raw"] = C["A34_raw"]
        F["dlam34"] = C["lam34"] - 3.40
        F["dc33"] = C["c33"] - 3.29
        F["dlam33"] = C["lam33"] - 3.29
        F["w33"] = C["w33"]
        F["fw33"] = C.get("fw33", np.full(n, np.nan))
        F["tau_ice"] = C.get("tau_ice", np.full(n, 0.0))
        if "I112" in C:
            m_ok = np.isfinite(C["I112"]) & (C["I112"] > 0)
            for b in ("62", "77", "86", "127"):
                F[f"s{b}"] = np.where(m_ok, C[f"I{b}"] / C["I112"], np.nan)
            F["s33"] = np.where(m_ok & s33_ok, C["Slin_33"] / C["I112"], np.nan)
            w3_ok = np.isfinite(C["IW3"]) & (C["IW3"] > 0) & s33_ok
            F["r33_W3"] = np.where(w3_ok, C["Slin_33"] / C["IW3"], np.nan)
            if "IW3_tot" in C:
                F["r33_W3c"] = np.where(s33_ok & (C["IW3_tot"] > 0), C["Slin_33"] / C["IW3_tot"], np.nan)
            elif labels_by_pop is not None and "pop" in rows[0]:
                pids = [int(float(r["pop"])) for r in rows]
                iw3_c = synth_w3_cont(labels_by_pop, pids, C["I112"])
                F["r33_W3c"] = np.where(w3_ok, C["Slin_33"] / (C["IW3"] + iw3_c), np.nan)
            else:
                F["r33_W3c"] = F["r33_W3"]
    return F


def clip_pred(p, tgt):
    lo, hi = BOUNDS[tgt]
    return np.clip(p, lo, hi)


def auc_score(y01, score):
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(score)
    if ok.sum() < 4 or len(set(y01[ok])) < 2:
        return np.nan
    a = float(roc_auc_score(y01[ok], score[ok]))
    return max(a, 1.0 - a) if False else a  # directional: higher eta_hat must correspond to CH2 (y=1)!


def default_tasks():
    tasks = [
        # 1. Fiducial SPHEREx single-pointing at S/N = 80 across all Survey Modes 1-3 + PySR
        "main:single:80:M1:f_aliph+eta_CH2+pysr",
        "main:single:80:M1_lin:f_aliph+eta_CH2+pysr",
        "main:single:80:M2:f_aliph+eta_CH2+E_eV+pysr",
        "main:single:80:M2c:f_aliph+eta_CH2+E_eV+pysr",
        "main:single:80:M3:f_aliph+eta_CH2+f_cation+logNc+E_eV+pysr",
        "main:single:80:MIRI:f_cation+logNc+E_eV+pysr",
        # 2. All-Sky (S/N = 30) & Deep-Field (S/N = 200) SPHEREx single-pointing PySR
        "main:single:30:M1:f_aliph+eta_CH2+pysr",
        "main:single:30:M2c:f_aliph+eta_CH2+pysr",
        "main:single:30:M3:f_aliph+eta_CH2+pysr",
        "main:single:200:M1:f_aliph+eta_CH2+pysr",
        "main:single:200:M2c:f_aliph+eta_CH2+pysr",
        "main:single:200:M3:f_aliph+eta_CH2+pysr",
        # 3. SPHEREx Deep-Field dithered super-sampling (S/N = 80, 200)
        "main:dither:80:M1:f_aliph+eta_CH2+pysr",
        "main:dither:80:M3:f_aliph+eta_CH2+pysr",
        "main:dither:200:M1:f_aliph+eta_CH2",
        "main:dither:200:M3:f_aliph+eta_CH2",
        # 4. JWST NIRSpec R = 2700 ceiling (S/N = 80, plus S/N = 0/200 RF/OLS)
        "main:nirspec:80:M1:f_aliph+eta_CH2+pysr",
        "main:nirspec:80:M1_lin:f_aliph+eta_CH2+pysr",
        "main:nirspec:80:M3:f_aliph+eta_CH2+f_cation+logNc+E_eV+pysr",
        "main:nirspec:200:M1:f_aliph+eta_CH2",
        "main:nirspec:0:M1:f_aliph+eta_CH2",
        "main:single:0:M1:f_aliph+eta_CH2",
        "main:single:0:M3:f_aliph+eta_CH2",
        # 5. Gate S3 wide-f_aliph (0.05..0.30) non-linear PySR & RF separability tests
        "s3:single:80:M1:eta_CH2+pysr",
        "s3:single:80:M3:eta_CH2+pysr",
        "s3:single:200:M1:eta_CH2+pysr",
        "s3:nirspec:80:M1:eta_CH2+pysr",
        "s3:nirspec:80:M3:eta_CH2+pysr",
        "s3:nirspec:200:M1:eta_CH2+pysr",
        "s3:nirspec:30:M1:eta_CH2",
        "s3:single:30:M1:eta_CH2",
        "s3:dither:80:M1:eta_CH2",
        "s3:dither:200:M1:eta_CH2",
    ]
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("p23_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--orion", default="")
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--niter", type=int, default=200)
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--rf-jobs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--merge", nargs="*")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    if a.merge:
        merged = {"schema": "spherex_sr_v1", "tasks": {}}
        for d in a.merge:
            part = json.load(open(os.path.join(d, "results.json")))
            merged["tasks"].update(part["tasks"])
            if "meta" in part:
                merged["meta"] = part["meta"]
        json.dump(merged, open(os.path.join(a.out_dir, "results.json"), "w"), indent=2, default=float)
        print(f"Merged {len(merged['tasks'])} tasks into {a.out_dir}/results.json", flush=True)
        return

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LinearRegression
    from sklearn.neighbors import NearestNeighbors
    warnings.filterwarnings("ignore")

    t_start = time.time()
    print(f"Loading Phase 2-3 v2 tables from {a.p23_dir} ...", flush=True)
    main_labs_list = R1.read(os.path.join(a.p23_dir, "pop_v5_ch2_ch3_labels.csv"))
    main_labs = {int(r["pop"]): r for r in main_labs_list}
    n_main = len(main_labs_list)
    L_main = {c: np.array([fl(r[c]) for r in main_labs_list]) for c in main_labs_list[0] if c != "cont_type"}
    ctype_main = np.array([r.get("cont_type", "orion") for r in main_labs_list])
    ctrl_main = np.array([int(r["ctrl"]) == 1 for r in main_labs_list])

    perm_main = np.random.default_rng(a.seed).permutation(n_main)
    n1, n2 = int(0.7 * n_main), int(0.85 * n_main)
    part_main = {"train": perm_main[:n1], "val": perm_main[n1:n2], "test": perm_main[n2:]}
    split_of_main = {int(i): s for s, ix in part_main.items() for i in ix}

    s3_labs_list = R1.read(os.path.join(a.p23_dir, "pop_s3grid_labels.csv"))
    s3_labs = {int(r["pop"]): r for r in s3_labs_list}
    n_s3 = len(s3_labs_list)
    # Stratified 70/15/15 split of s3grid by (cell, eta_set) so every cell has exact 70/15/15 representation!
    part_s3 = {"train": [], "val": [], "test": []}
    by_ce = defaultdict(list)
    for r in s3_labs_list:
        by_ce[(int(r["cell"]), r["eta_set"])].append(int(r["pop"]))
    for key in sorted(by_ce):
        ps = np.random.default_rng([a.seed, key[0], ("pure0", "pure1", "uniform").index(key[1])]).permutation(by_ce[key])
        m1, m2 = int(round(0.7 * len(ps))), int(round(0.85 * len(ps)))
        part_s3["train"].extend(ps[:m1].tolist())
        part_s3["val"].extend(ps[m1:m2].tolist())
        part_s3["test"].extend(ps[m2:].tolist())
    part_s3 = {k: np.array(sorted(v), int) for k, v in part_s3.items()}
    split_of_s3 = {int(i): s for s, ix in part_s3.items() for i in ix}

    # Index main tdep rows by (mode, snr, real) -> list ordered by pop 0..2999
    main_tdep_raw = defaultdict(dict)
    for r in R1.read(os.path.join(a.p23_dir, "feat_main_tdep_v2b.csv")):
        main_tdep_raw[(r["mode"], float(r["snr"]), int(r["real"]))][int(r["pop"])] = r
    main_tdep = {}
    for (m, snr, kr), d in main_tdep_raw.items():
        if len(d) == n_main:
            ordered = [d[i] for i in range(n_main)]
            main_tdep[(m, snr, kr)] = extract_features(ordered, main_labs)

    # Index main variant rows by (variant, mode, snr) -> ordered by pop
    main_var_raw = defaultdict(dict)
    for r in R1.read(os.path.join(a.p23_dir, "feat_main_var_v2b.csv")):
        main_var_raw[(r["variant"], r["mode"], float(r["snr"]))][int(r["pop"])] = r
    main_var = {}
    for (v, m, snr), d in main_var_raw.items():
        if len(d) == n_main:
            main_var[(v, m, snr)] = extract_features([d[i] for i in range(n_main)], main_labs)

    # Index s3grid rows by (variant, mode, snr, real) -> dict pop -> row, build arrays aligned to pop 0..1049
    s3_raw = defaultdict(dict)
    for r in R1.read(os.path.join(a.p23_dir, "feat_s3_all_v2b.csv")):
        s3_raw[(r["variant"], r["mode"], float(r["snr"]), int(r["real"]))][int(r["pop"])] = r
    s3_feat = {}
    for (v, m, snr, kr), d in s3_raw.items():
        if len(d) == n_s3:
            s3_feat[(v, m, snr, kr)] = extract_features([d[i] for i in range(n_s3)], s3_labs)

    L_s3 = {
        "eta_CH2": np.array([fl(r["eta_CH2"]) for r in s3_labs_list]),
        "f_aliph": np.array([fl(r["f_aliph"]) for r in s3_labs_list]),
        "f_target": np.array([fl(r["f_aliph_target"]) for r in s3_labs_list]),
        "cell": np.array([int(r["cell"]) for r in s3_labs_list]),
        "eta_set": np.array([r["eta_set"] for r in s3_labs_list]),
    }

    # Optional Orion Bar table
    orion_rows, orion_F = None, None
    if a.orion and os.path.exists(a.orion):
        orion_rows = R1.read(a.orion)
        orion_F = extract_features(orion_rows, None)
        print(f"Loaded {len(orion_rows)} Orion Bar rows from {a.orion}", flush=True)

    task_list = default_tasks() if a.tasks == "all" else [x.strip() for x in a.tasks.split(",") if x.strip()]
    results = {
        "schema": "spherex_sr_v1",
        "meta": {"p23_dir": a.p23_dir, "n_main": n_main, "n_s3": n_s3, "niter": a.niter, "seed": a.seed},
        "tasks": {},
    }

    def eval_s3_grid(pf, mode, cols, held_only=False):
        """Evaluate an eta_CH2 predictor across all S3 cells (f=0.05..0.29) and S/N tiers (0,20,30,50,80,200),
        plus rule-variant net shifts at S/N=80."""
        out = {"by_snr": {}, "variants_snr80": {}}
        cells = sorted({int(c) for c in L_s3["cell"] if L_s3["f_target"][L_s3["cell"] == c][0] >= 0.03})
        pool_mask = np.isin(np.arange(n_s3), np.concatenate([part_s3["val"], part_s3["test"]])) if held_only else np.ones(n_s3, bool)
        for snr in SNRS_ALL:
            reals = [kr for kr in (0, 1) if ("tdep", mode, snr, kr) in s3_feat]
            if not reals:
                continue
            cell_res = {}
            for c in cells:
                cm = (L_s3["cell"] == c) & pool_mask
                um = cm & (L_s3["eta_set"] == "uniform")
                pm = cm & np.isin(L_s3["eta_set"], ["pure0", "pure1"])
                f_med = float(np.median(L_s3["f_aliph"][cm]))
                errs_pop = []
                aucs = []
                for kr in reals:
                    Fs = s3_feat[("tdep", mode, snr, kr)]
                    Xu = R1.mat(Fs, cols, um)
                    oku = np.all(np.isfinite(Xu), 1)
                    if oku.sum() >= 3:
                        pu = clip_pred(pf(Xu[oku]), "eta_CH2")
                        errs_pop.append((pu - L_s3["eta_CH2"][um][oku]) ** 2)
                    Xp = R1.mat(Fs, cols, pm)
                    okp = np.all(np.isfinite(Xp), 1)
                    if okp.sum() >= 4:
                        pp = clip_pred(pf(Xp[okp]), "eta_CH2")
                        yp = (L_s3["eta_set"][pm][okp] == "pure1").astype(int)
                        aucs.append(auc_score(yp, pp))
                if errs_pop:
                    # Stack realisations or average per-pop sq error for population bootstrap
                    sq = np.mean(np.stack(errs_pop, 0), 0) if len(errs_pop) > 1 and len(errs_pop[0]) == len(errs_pop[1]) else np.concatenate(errs_pop)
                    rm = float(np.sqrt(np.mean(sq)))
                    rng_b = np.random.default_rng([42, int(c), int(snr)])
                    boots = np.sqrt(np.mean(sq[rng_b.integers(0, len(sq), (500, len(sq)))], axis=1))
                    p84 = float(np.percentile(boots, 84))
                else:
                    rm, p84 = np.nan, np.nan
                cell_res[str(c)] = dict(f_real=round(f_med, 4), rmse=rm, rmse_p84=p84, auc=float(np.nanmean(aucs)) if aucs else np.nan, n_uni=int(um.sum()))
            # Threshold contour: lowest cell where it and ALL higher cells have rmse <= 0.20 and auc >= 0.85
            thr, thr_rob = None, None
            c_keys = [str(c) for c in cells]
            for j, ck in enumerate(c_keys):
                if all(cell_res[k]["rmse"] <= 0.20 and cell_res[k]["auc"] >= 0.85 for k in c_keys[j:]):
                    thr = cell_res[ck]["f_real"]; break
            for j, ck in enumerate(c_keys):
                if all(cell_res[k]["rmse_p84"] <= 0.20 and cell_res[k]["auc"] >= 0.85 for k in c_keys[j:]):
                    thr_rob = cell_res[ck]["f_real"]; break
            out["by_snr"][f"{snr:g}"] = dict(cells=cell_res, threshold_f=thr, threshold_f_robust=thr_rob)

        # Variant net shifts at S/N = 80 across cells >= 3 (f >= 0.15) and all cells
        if ("tdep", mode, 80.0, 0) in s3_feat:
            Ft0 = s3_feat[("tdep", mode, 80.0, 0)]
            for v in VARIANTS:
                if (v, mode, 80.0, 0) not in s3_feat:
                    continue
                Fv0 = s3_feat[(v, mode, 80.0, 0)]
                by_c = {}
                for c in cells:
                    um = (L_s3["cell"] == c) & pool_mask & (L_s3["eta_set"] == "uniform")
                    Xt, Xv = R1.mat(Ft0, cols, um), R1.mat(Fv0, cols, um)
                    ok = np.all(np.isfinite(Xt), 1) & np.all(np.isfinite(Xv), 1)
                    if ok.sum() >= 3:
                        pt = clip_pred(pf(Xt[ok]), "eta_CH2")
                        pv = clip_pred(pf(Xv[ok]), "eta_CH2")
                        by_c[str(c)] = float(np.mean(pv - pt))
                f15 = [by_c[str(c)] for c in cells if c >= 3 and str(c) in by_c]
                out["variants_snr80"][v] = dict(by_cell=by_c, max_abs_f15=float(max(abs(x) for x in f15)) if f15 else np.nan,
                                                mean_f15=float(np.mean(f15)) if f15 else np.nan)
        return out

    def eval_orion(pf, Xtr_ref, mode, cols, tgt):
        """Apply predictor to Orion Bar rows of the same mode (or nirspec/single), with kNN domain check and MC 1-sigma."""
        if orion_rows is None:
            return None
        mu = Xtr_ref.mean(0); sd = np.where(Xtr_ref.std(0) > 0, Xtr_ref.std(0), 1.0)
        Ztr = (Xtr_ref - mu) / sd
        nn = NearestNeighbors(n_neighbors=min(6, len(Ztr))).fit(Ztr)
        thr = float(np.percentile(nn.kneighbors(Ztr)[0][:, -1], 99))
        q1, q99 = np.percentile(Xtr_ref, [1, 99], axis=0)

        out = {}
        # Evaluate on matching mode across (line_mode, snr)
        groups = defaultdict(list)
        for i, r in enumerate(orion_rows):
            if r["mode"] == mode:
                groups[(r["line_mode"], float(r["snr"]), r["template"])].append(i)
        for (lmode, snr, reg), idxs in sorted(groups.items()):
            i0 = [i for i in idxs if int(orion_rows[i]["mc"]) == 0]
            imc = [i for i in idxs if int(orion_rows[i]["mc"]) > 0]
            if not i0:
                continue
            k0 = i0[0]
            X0 = R1.mat(orion_F, cols, [k0])
            ok0 = bool(np.all(np.isfinite(X0)))
            val0 = float(clip_pred(pf(X0), tgt)[0]) if ok0 else np.nan
            dist0 = float(nn.kneighbors(np.nan_to_num((X0 - mu) / sd, nan=99.0), n_neighbors=min(5, len(Ztr)))[0][0, -1]) if ok0 else np.nan
            oor = [cols[j] for j in range(len(cols)) if ok0 and (X0[0, j] < q1[j] or X0[0, j] > q99[j])]
            mc_sd, mc_med = np.nan, np.nan
            if imc:
                Xm = R1.mat(orion_F, cols, imc)
                okm = np.all(np.isfinite(Xm), 1)
                if okm.sum() >= 3:
                    pm = clip_pred(pf(Xm[okm]), tgt)
                    mc_sd = float(np.std(pm, ddof=1))
                    mc_med = float(np.median(pm))
            key = f"{lmode}|snr={snr:g}"
            out.setdefault(key, {})[reg] = dict(
                val=val0, mc_sd=mc_sd, mc_median=mc_med, fit_ok=ok0,
                knn_dist=dist0, knn_thr=thr, extrap=bool(ok0 and dist0 > thr), out_of_1_99=oor,
            )
        return out

    for spec in task_list:
        parts = spec.split(":")
        ds, mode, snr_s, sname, tgts_s = parts[0], parts[1], float(parts[2]), parts[3], parts[4]
        toks = tgts_s.split("+")
        do_pysr = "pysr" in toks
        tgts = [t for t in toks if t != "pysr"]
        cols = set_cols(sname, mode)
        tkey = f"{ds}|{mode}|snr{snr_s:g}|{sname}"
        print(f"\n================ {tkey} (targets={tgts}, pysr={do_pysr}) ================", flush=True)

        if ds == "main":
            F0 = main_tdep[(mode, snr_s, 0)]
            ok_feat = np.all(np.isfinite(R1.mat(F0, cols, slice(None))), 1)
            task_res = dict(dataset="main", mode=mode, snr_train=snr_s, set=sname, features=cols, targets={})
            for tgt in tgts:
                # For eta_CH2, restrict to f_aliph >= 0.03 per SPHEREX_STAGE1_PLAN.md L133
                ok = ok_feat & ((L_main["f_aliph"] >= 0.03) if tgt == "eta_CH2" else np.ones(n_main, bool))
                tr, va, te = [np.array([i for i in part_main[p] if ok[i]], int) for p in ("train", "val", "test")]
                y = L_main[tgt]
                X = lambda Fo, idx: R1.mat(Fo, cols, idx)

                T = dict(abs_target=ABS_TARGET.get(tgt), split=dict(train=len(tr), val=len(va), test=len(te)))
                T["constant"] = dict(val=rmse(y[va], y[tr].mean()), test=rmse(y[te], y[tr].mean()))

                ols_m = LinearRegression().fit(X(F0, tr), y[tr])
                rf_m = RandomForestRegressor(500, random_state=0, n_jobs=a.rf_jobs).fit(X(F0, tr), y[tr])
                one = {}
                for j, c in enumerate(cols):
                    im = IsotonicRegression(increasing="auto", out_of_bounds="clip").fit(F0[c][tr], y[tr])
                    one[c] = (im, rmse(y[va], clip_pred(im.predict(F0[c][va]), tgt)))
                b1 = min(one, key=lambda c: one[c][1])

                preds = {
                    "one_feat": lambda Xm, m=one[b1][0], j=cols.index(b1): m.predict(Xm[:, j]),
                    "ols": ols_m.predict,
                    "rf": rf_m.predict,
                }
                T["one_feat"] = dict(feature=b1, val=one[b1][1], test=rmse(y[te], clip_pred(preds["one_feat"](X(F0, te)), tgt)),
                                     all_val={c: round(one[c][1], 5) for c in cols})
                T["ols"] = dict(val=rmse(y[va], clip_pred(ols_m.predict(X(F0, va)), tgt)),
                                test=rmse(y[te], clip_pred(ols_m.predict(X(F0, te)), tgt)),
                                intercept=float(ols_m.intercept_), coef=dict(zip(cols, ols_m.coef_.tolist())))
                T["rf"] = dict(val=rmse(y[va], clip_pred(rf_m.predict(X(F0, va)), tgt)),
                               test=rmse(y[te], clip_pred(rf_m.predict(X(F0, te)), tgt)),
                               importance=dict(zip(cols, np.round(rf_m.feature_importances_, 4).tolist())))

                if do_pysr:
                    ptag = f"main_{mode}_s{int(snr_s)}_{sname}_{tgt}"
                    runs, T["pysr_log"] = R1.pysr_runs(X(F0, tr), y[tr], cols, a.out_dir, ptag, a.niter, a.procs)
                    T["deterministic_reproduces"] = (
                        [r["equation"] for r in runs["det"]] == [r["equation"] for r in runs["det_repeat"]]
                        if "det" in runs and "det_repeat" in runs else None
                    )
                    cand = []
                    for rname, fr in runs.items():
                        for r in fr:
                            pv = R1.evalf(r["f"], X(F0, va))
                            r["val"] = rmse(y[va], clip_pred(pv, tgt)) if np.all(np.isfinite(pv)) else float("inf")
                            r["run"] = rname
                            if rname not in ("shuffled", "det_repeat"):
                                cand.append(r)
                    if "shuffled" in runs:
                        svals = []
                        for r in runs["shuffled"]:
                            pv = R1.evalf(r["f"], X(F0, va))
                            if np.all(np.isfinite(pv)):
                                svals.append(rmse(y[va], clip_pred(pv, tgt)))
                        T["shuffled_best_val"] = min(svals) if svals else None
                    for label, cmax in (("compact", 7), ("full", 12)):
                        cc = [r for r in cand if r["complexity"] <= cmax and np.isfinite(r["val"])]
                        if not cc:
                            continue
                        best = min(cc, key=lambda r: r["val"])
                        pt = clip_pred(R1.evalf(best["f"], X(F0, te)), tgt)
                        # Guard rare test Inf/NaN from division by falling back to training mean on bad rows (counted!)
                        n_bad_te = int((~np.isfinite(pt)).sum())
                        pt_clean = np.where(np.isfinite(pt), pt, y[tr].mean())
                        T[f"formula_{label}"] = dict(
                            equation=best["equation"], complexity=best["complexity"], run=best["run"],
                            val=best["val"], test=rmse(y[te], pt_clean), n_bad_test=n_bad_te,
                            variables=R1.used_vars(best["equation"], cols),
                            vs_rf=rmse(y[te], pt_clean) / T["rf"]["test"],
                            vs_ols=rmse(y[te], pt_clean) / T["ols"]["test"],
                        )
                        preds[f"formula_{label}"] = lambda Xm, f=best["f"], ym=float(y[tr].mean()): np.where(
                            np.isfinite(R1.evalf(f, Xm)), R1.evalf(f, Xm), ym
                        )

                # Diagnostics, multi-S/N curve, Gate S2/S3, variants, Orion Bar for every predictor
                for pn, pf in preds.items():
                    d = T[pn]
                    pte = clip_pred(pf(X(F0, te)), tgt)
                    res_te = pte - y[te]
                    d["resid_corr"] = {
                        c: round(float(np.corrcoef(res_te, L_main[c][te])[0, 1]), 3)
                        for c in NUIS_COLS if c in L_main and c != tgt and L_main[c][te].std() > 0
                    }
                    if F0["tau_ice"][te].std() > 0:
                        d["resid_corr"]["tau_ice"] = round(float(np.corrcoef(res_te, F0["tau_ice"][te])[0, 1]), 3)
                    d["test_by_cont"] = {ct: rmse(y[te][ctype_main[te] == ct], pte[ctype_main[te] == ct]) for ct in sorted(set(ctype_main))}

                    # Multi-S/N transfer curve + 3-realisation MC scatter on test set
                    snr_curve = {}
                    for snr_ev in SNRS_ALL:
                        reals = [kr for kr in (0, 1, 2) if (mode, snr_ev, kr) in main_tdep]
                        if not reals:
                            continue
                        Pdraws = []
                        for kr in reals:
                            Fk = main_tdep[(mode, snr_ev, kr)]
                            Xk = X(Fk, te)
                            pk = np.where(np.all(np.isfinite(Xk), 1), clip_pred(pf(np.nan_to_num(Xk)), tgt), np.nan)
                            Pdraws.append(pk)
                        Pm = np.array(Pdraws)
                        ok_all = np.all(np.isfinite(Pm), 0)
                        sd_rms = float(np.sqrt(np.mean(np.std(Pm[:, ok_all], axis=0, ddof=1) ** 2))) if len(reals) > 1 and ok_all.sum() > 2 else 0.0
                        snr_curve[f"{snr_ev:g}"] = dict(
                            rmse=float(np.sqrt(np.nanmean((Pm[:, ok_all] - y[te][ok_all][None, :]) ** 2))),
                            sd_rms=sd_rms,
                            n=int(ok_all.sum()),
                        )
                    d["snr_curve"] = snr_curve

                    # Gate S2 pure-aromatic control audit for f_aliph (on held-out val+test controls, n~84, matching spherex_gates.py!)
                    if tgt == "f_aliph":
                        s2_ctrl = {}
                        ho_ctrl = np.array([i for i in np.concatenate([part_main["val"], part_main["test"]]) if ctrl_main[i]], int)
                        for snr_ev in (0.0, 30.0, 80.0, 200.0):
                            if (mode, snr_ev, 0) not in main_tdep:
                                continue
                            Fc = main_tdep[(mode, snr_ev, 0)]
                            Xc = X(Fc, ho_ctrl)
                            okc = np.all(np.isfinite(Xc), 1)
                            if okc.sum() >= 5:
                                pc = clip_pred(pf(Xc[okc]), tgt)
                                Ec = L_main["E_eV"][ho_ctrl][okc]
                                s2_ctrl[f"{snr_ev:g}"] = dict(
                                    n=int(okc.sum()),
                                    median=float(np.median(pc)),
                                    p95=float(np.percentile(pc, 95)),
                                    p05=float(np.percentile(pc, 5)),
                                    r_E=float(np.corrcoef(pc, Ec)[0, 1]) if pc.std() > 0 else 0.0,
                                )
                        d["gate_s2_ctrl"] = s2_ctrl

                    # Gate S3 evaluation on s3grid for eta_CH2
                    if tgt == "eta_CH2":
                        d["gate_s3"] = eval_s3_grid(pf, mode, cols, held_only=False)

                    # Rule-variant shifts on held-out main populations (val + test) at snr_train
                    ho_ev = np.concatenate([va, te])
                    pm0 = clip_pred(pf(X(F0, ho_ev)), tgt)
                    var_d = {}
                    for v in VARIANTS:
                        if (v, mode, snr_s) not in main_var:
                            continue
                        Fv = main_var[(v, mode, snr_s)]
                        Xv = X(Fv, ho_ev)
                        okv = np.all(np.isfinite(Xv), 1)
                        pv = clip_pred(pf(Xv[okv]), tgt)
                        var_d[v] = dict(
                            rmse=rmse(y[ho_ev][okv], pv),
                            bias=float(np.mean(pv - y[ho_ev][okv])),
                            shift=float(np.mean(pv - pm0[okv])),
                            n=int(okv.sum()),
                        )
                    d["variants_main"] = var_d

                    # Orion Bar application
                    d["orion"] = eval_orion(pf, X(F0, tr), mode, cols, tgt)

                msg = f"  [{tkey} {tgt:8s}] const {T['constant']['test']:.4f} | 1feat({b1}) {T['one_feat']['test']:.4f} | OLS {T['ols']['test']:.4f} | RF {T['rf']['test']:.4f}"
                if "formula_compact" in T:
                    msg += f" | c7 {T['formula_compact']['test']:.4f} | c12 {T['formula_full']['test']:.4f}"
                print(msg, flush=True)
                if "formula_compact" in T:
                    print(f"      c7 : {T['formula_compact']['equation']}", flush=True)
                    print(f"      c12: {T['formula_full']['equation']}", flush=True)
                    print(f"      det_repro={T['deterministic_reproduces']}, shuf_val={T.get('shuffled_best_val'):.4f} (const_val={T['constant']['val']:.4f})", flush=True)
                task_res["targets"][tgt] = T
            results["tasks"][tkey] = task_res

        elif ds == "s3":
            # Train regression strictly on eta_set == "uniform" (matching spherex_gates.py L169!), stacking real=0,1.
            # Also compute exact 5-fold GroupKFold out-of-fold RF & OLS across all 300 uniform pops (50/cell) + 600 pure pops for 1-to-1 Gate S3 comparison!
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.model_selection import GroupKFold, cross_val_predict

            reals_tr = [kr for kr in (0, 1) if ("tdep", mode, snr_s, kr) in s3_feat]
            # Build stacked arrays over reals_tr
            Xs_list, ys_list, pops_list, es_list, cells_list, ft_list = [], [], [], [], [], []
            for kr in reals_tr:
                Fk = s3_feat[("tdep", mode, snr_s, kr)]
                Xs_list.append(R1.mat(Fk, cols, slice(None)))
                ys_list.append(L_s3["eta_CH2"]); pops_list.append(np.arange(n_s3))
                es_list.append(L_s3["eta_set"]); cells_list.append(L_s3["cell"]); ft_list.append(L_s3["f_target"])
            X_all = np.concatenate(Xs_list, 0); y_all = np.concatenate(ys_list, 0); p_all = np.concatenate(pops_list, 0)
            es_all = np.concatenate(es_list, 0); c_all = np.concatenate(cells_list, 0); ft_all = np.concatenate(ft_list, 0)

            ok_all = (ft_all >= 0.03) & np.all(np.isfinite(X_all), 1)
            uni_m = ok_all & (es_all == "uniform")
            tr_m = uni_m & np.isin(p_all, part_s3["train"])
            va_m = uni_m & np.isin(p_all, part_s3["val"])
            te_m = uni_m & np.isin(p_all, part_s3["test"])
            tgt = "eta_CH2"

            T = dict(abs_target=0.20, split=dict(train=int(tr_m.sum()), val=int(va_m.sum()), test=int(te_m.sum())))
            T["constant"] = dict(val=rmse(y_all[va_m], y_all[tr_m].mean()), test=rmse(y_all[te_m], y_all[tr_m].mean()))

            ols_m = LinearRegression().fit(X_all[tr_m], y_all[tr_m])
            rf_m = RandomForestRegressor(500, min_samples_leaf=3, random_state=0, n_jobs=a.rf_jobs).fit(X_all[tr_m], y_all[tr_m])
            one = {}
            for j, c in enumerate(cols):
                im = IsotonicRegression(increasing="auto", out_of_bounds="clip").fit(X_all[tr_m, j], y_all[tr_m])
                one[c] = (im, rmse(y_all[va_m], clip_pred(im.predict(X_all[va_m, j]), tgt)))
            b1 = min(one, key=lambda c: one[c][1])

            preds = {
                "one_feat": lambda Xm, m=one[b1][0], j=cols.index(b1): m.predict(Xm[:, j]),
                "ols": ols_m.predict,
                "rf": rf_m.predict,
            }
            T["one_feat"] = dict(feature=b1, val=one[b1][1], test=rmse(y_all[te_m], clip_pred(preds["one_feat"](X_all[te_m]), tgt)))
            T["ols"] = dict(val=rmse(y_all[va_m], clip_pred(ols_m.predict(X_all[va_m]), tgt)),
                            test=rmse(y_all[te_m], clip_pred(ols_m.predict(X_all[te_m]), tgt)),
                            intercept=float(ols_m.intercept_), coef=dict(zip(cols, ols_m.coef_.tolist())))
            T["rf"] = dict(val=rmse(y_all[va_m], clip_pred(rf_m.predict(X_all[va_m]), tgt)),
                           test=rmse(y_all[te_m], clip_pred(rf_m.predict(X_all[te_m]), tgt)),
                           importance=dict(zip(cols, np.round(rf_m.feature_importances_, 4).tolist())))

            # Exact 5-fold GroupKFold across all 300 uniform pops (50 pops/cell) & 600 pure pops (apples-to-apples with spherex_gates.py!)
            gkf = GroupKFold(5)
            pe_ols_cv = clip_pred(cross_val_predict(LinearRegression(), X_all[uni_m], y_all[uni_m], cv=gkf, groups=p_all[uni_m]), tgt)
            pe_rf_cv = clip_pred(cross_val_predict(RandomForestRegressor(500, min_samples_leaf=3, random_state=0, n_jobs=a.rf_jobs),
                                                   X_all[uni_m], y_all[uni_m], cv=gkf, groups=p_all[uni_m]), tgt)
            pure_m = ok_all & np.isin(es_all, ["pure0", "pure1"])
            yb_pure = (es_all[pure_m] == "pure1").astype(int)
            pp_rf_cv = cross_val_predict(RandomForestClassifier(500, min_samples_leaf=3, random_state=0, n_jobs=a.rf_jobs),
                                         X_all[pure_m], yb_pure, cv=gkf, groups=p_all[pure_m], method="predict_proba")[:, 1]
            cv5_cells = {}
            cells_s3 = sorted(set(c_all[uni_m].tolist()))
            for c in cells_s3:
                ku = c_all[uni_m] == c; kp = c_all[pure_m] == c
                cv5_cells[str(c)] = dict(
                    f_real=round(float(np.median(L_s3["f_aliph"][L_s3["cell"] == c])), 4),
                    ols_rmse=rmse(y_all[uni_m][ku], pe_ols_cv[ku]),
                    rf_rmse=rmse(y_all[uni_m][ku], pe_rf_cv[ku]),
                    rf_auc=auc_score(yb_pure[kp], pp_rf_cv[kp]),
                )
            T["gkf5_s3_comparison"] = cv5_cells

            if do_pysr:
                ptag = f"s3_{mode}_s{int(snr_s)}_{sname}_eta"
                runs, T["pysr_log"] = R1.pysr_runs(X_all[tr_m], y_all[tr_m], cols, a.out_dir, ptag, a.niter, a.procs)
                T["deterministic_reproduces"] = (
                    [r["equation"] for r in runs["det"]] == [r["equation"] for r in runs["det_repeat"]]
                    if "det" in runs and "det_repeat" in runs else None
                )
                cand = []
                for rname, fr in runs.items():
                    for r in fr:
                        pv = R1.evalf(r["f"], X_all[va_m])
                        r["val"] = rmse(y_all[va_m], clip_pred(pv, tgt)) if np.all(np.isfinite(pv)) else float("inf")
                        r["run"] = rname
                        if rname not in ("shuffled", "det_repeat"):
                            cand.append(r)
                if "shuffled" in runs:
                    svals = []
                    for r in runs["shuffled"]:
                        pv = R1.evalf(r["f"], X_all[va_m])
                        if np.all(np.isfinite(pv)):
                            svals.append(rmse(y_all[va_m], clip_pred(pv, tgt)))
                    T["shuffled_best_val"] = min(svals) if svals else None
                for label, cmax in (("compact", 7), ("full", 12)):
                    cc = [r for r in cand if r["complexity"] <= cmax and np.isfinite(r["val"])]
                    if not cc:
                        continue
                    best = min(cc, key=lambda r: r["val"])
                    pt = clip_pred(R1.evalf(best["f"], X_all[te_m]), tgt)
                    pt_clean = np.where(np.isfinite(pt), pt, y_all[tr_m].mean())
                    T[f"formula_{label}"] = dict(
                        equation=best["equation"], complexity=best["complexity"], run=best["run"],
                        val=best["val"], test=rmse(y_all[te_m], pt_clean),
                        variables=R1.used_vars(best["equation"], cols),
                        vs_rf=rmse(y_all[te_m], pt_clean) / T["rf"]["test"],
                        vs_ols=rmse(y_all[te_m], pt_clean) / T["ols"]["test"],
                    )
                    preds[f"formula_{label}"] = lambda Xm, f=best["f"], ym=float(y_all[tr_m].mean()): np.where(
                        np.isfinite(R1.evalf(f, Xm)), R1.evalf(f, Xm), ym
                    )

            for pn, pf in preds.items():
                T[pn]["gate_s3_held"] = eval_s3_grid(pf, mode, cols, held_only=True)
                T[pn]["orion"] = eval_orion(pf, X_all[tr_m], mode, cols, tgt)

            msg = f"  [{tkey} eta_u  ] const {T['constant']['test']:.4f} | 1feat({b1}) {T['one_feat']['test']:.4f} | OLS {T['ols']['test']:.4f} | RF {T['rf']['test']:.4f}"
            if "formula_compact" in T:
                msg += f" | c7 {T['formula_compact']['test']:.4f} | c12 {T['formula_full']['test']:.4f}"
            print(msg, flush=True)
            print("      gkf5 (OLS->RF rmse):", {k: (round(v["ols_rmse"], 3), round(v["rf_rmse"], 3)) for k, v in cv5_cells.items()}, flush=True)
            if "formula_compact" in T:
                print(f"      c7 : {T['formula_compact']['equation']}", flush=True)
                print(f"      c12: {T['formula_full']['equation']}", flush=True)
            results["tasks"][tkey] = dict(dataset="s3", mode=mode, snr_train=snr_s, set=sname, features=cols, targets={"eta_CH2": T})

        # Checkpoint results.json after every task so progress is never lost
        json.dump(results, open(os.path.join(a.out_dir, "results.json"), "w"), indent=2, default=float)

    print(f"\nCompleted {len(task_list)} tasks in {time.time() - t_start:.1f} s -> {a.out_dir}/results.json", flush=True)


if __name__ == "__main__":
    main()
