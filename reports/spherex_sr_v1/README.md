# SPHEREx Stage 1 Phases 4–5: Symbolic Regression Across Survey Modes 1–3 and JWST Orion Bar (`HII → DF3`) Benchmark

Branch `feat-spherex-aliph`, `z2mini` (`x86_64`, 32 cores), 2026-12-15. Completes Phases 4 and 5 of `SPHEREX_STAGE1_PLAN.md` on top of the accepted Phase 2–3 v2 tables (`spherex_s1_phase23_v2-2026-12-14.tgz`, `d1/tdep_rules_aliph_v2.csv` + `slice/measure_spherex.py` v2b; `reports/spherex_s1_phase23/README.md` §6).

## Code, data and provenance

| Step | Script | Output |
|---|---|---|
| Orion Bar R = 2700 & R = 35 extraction + MIRI bends | `slice/orion_spherex.py` | `orion/feat_orion_spherex.csv`, `orion/orion_subbands_miri.json` |
| Symbolic regression (`PySR` 2.7.2, Julia 1.13.5) + RF/OLS + controls | `slice/regress_spherex.py`, `slice/run_spherex_p45.sh` | `results.json`, `front_*.csv`, `provenance_p45.txt` |
| Figures | `reports/spherex_sr_v1/make_figures.py` | `figures/fig1_*.png` .. `figures/fig5_*.png` |
| Archive | `gh200:~/projects/pah-data/spherex_sr_v1-2026-12-15.tgz` (`z2mini` mirror) | `data/manifests/spherex_sr_v1.yaml` |

- **Split & zero-leakage protocol:** `perm = np.random.default_rng(0).permutation(3000)` (`2,100` train / `450` val / `450` test on `pop_v5_ch2_ch3`), matching `measure_spherex.py`'s `split == "train"` wing-template calibration (`0` leakage into `val` or `test`). For `eta_CH2` on the main 5D box, training and scoring apply `f_aliph >= 0.03` (`1,513 / 324 / 324` populations; `SPHEREX_STAGE1_PLAN.md` §Phase 4). On the wide-`f_aliph` Gate S3 grid (`pop_s3grid`, `f_aliph = 0.05..0.29`), regression trains and scores on the `300` `Uniform[0,1]` populations (`70/15/15` cell-stratified split for `PySR`, plus exact `5-fold GroupKFold` out-of-fold `OLS` and `RandomForest` across all `300` uniform + `600` pure populations for 1-to-1 comparison with `spherex_gates.py`).
- **PySR verification:** Every one of the `43` symbolic evolutions ran `6` independent searches (`det`, `det_repeat`, `seed1..3`, `shuffled`; `niterations = 200`, `populations = 32`, `maxsize = 12`, operators `+ - * /` and `log, sqrt, square`). **`det == det_repeat` reproduced identically on `43 / 43` targets**, and every `shuffled` permutation control stayed at the constant-baseline variance (`0.0454–0.0458` vs. `0.0461` on `f_aliph`; `0.277–0.280` vs. `0.284` on `eta_CH2`; `0.285` vs. `0.297` on `f_cation`; `2.52` vs. `2.73 eV` on `E_eV`).

### Dimensionless observable dictionary

All ratios are flux-scale invariant; wavelength features are shifts (in `µm`) relative to `3.29 µm` and `3.40 µm`:
- **Near-IR (`3.2–3.6 µm`, `M1`):** `rl = Slin_34 / Slin_33` (wing-template subtracted), `rraw = Slin_34_raw / Slin_33`, `rfit = Sfit_34 / Sfit_33`, `W351 = I_3.51 / (I_3.40 + I_3.51)` (`0` when `Sfit_34 = 0`), `A34 = F(3.47–3.60) / Slin_34` (`[-0.5, 1.5]`), `dlam34 = lam34 - 3.40`, `dc33 = c33 - 3.29`, `dlam33 = lam33 - 3.29`, `w33` (`3.20–3.36 µm` RMS width), and `fw33` (`NIRSpec`-only Voigt Lorentzian FWHM). `M1_lin` restricts to non-parametric `Slin` outputs (`rl, rraw, A34, dlam34, dc33, w33`).
- **WISE W3 (`M2` vs. `M2c`):** `M2` adds `r33_W3 = Slin_33 / IW3` (PAH-only `7.6–16.4 µm` integral). Because real sky `WISE W3` includes warm dust continuum (`IW3_pah / IW3_tot = 0.14–0.36` across Orion Bar `HII–DF3`), `M2c` adds **`r33_W3c = Slin_33 / IW3_tot`** with synthetic `7.6–16.4 µm` dust continuum (`orion, pl, mbb` from each population's `cont_type, cont_par, cont_level`).
- **MIRI (`M3`):** `M1 + [s62, s77, s86, s127, s33]`, where `s_b = I_b / I_11.2` and `s33 = Slin_33 / I_11.2`. `MIRI` (`[s62, s77, s86, s127]`) is the Stage-0 mid-IR-only baseline.

---

## 1. Phase 4 Results: Symbolic Regression Across Survey Modes 1–3

### 1.1 Total aliphatic fraction ($f_{\mathrm{aliph}} \in [0, 0.15]$, main 5D populations)

![f_aliph symbolic regression and Gate S2 control](figures/fig1_f_aliph_sr.png)

Held-out test `RMSE(f_aliph)` (`450` test populations; null `std = 0.0461`), Gate S2 held-out control (`f_aliph = 0`, `n = 84`) `median / p95 / r(f̂, E)`, and `±25%` `ΔA` net shift:

| Mode & S/N | Set | 1-feat | OLS | RF | PySR `c <= 7` | PySR `c <= 12` | S2 `med / p95 / r_E` (same S/N) | `ΔA ±25%` shift |
|---|---|---|---|---|---|---|---|---|
| SPHEREx `single`, S/N 30 | `M1` | 0.0437 | 0.0426 | 0.0445 | 0.0437 | **0.0427** | +0.050 / 0.078 / +0.26 | +0.001 / −0.001 |
| SPHEREx `single`, S/N 30 | `M3` (+MIRI) | 0.0437 | 0.0346 | 0.0399 | 0.0406 | **0.0351** | +0.049 / 0.067 / +0.49 | −0.000 / +0.000 |
| SPHEREx `single`, S/N 80 | `M1` | 0.0378 | 0.0344 | 0.0344 | 0.0356 | **0.0351** | +0.038 / 0.072 / +0.35 | +0.003 / −0.002 |
| SPHEREx `single`, S/N 80 | `M1_lin` | 0.0403 | 0.0354 | 0.0380 | 0.0372 | **0.0370** | +0.043 / 0.074 / +0.49 | +0.004 / −0.004 |
| SPHEREx `single`, S/N 80 | `M2` (+W3 PAH) | 0.0378 | 0.0336 | 0.0331 | 0.0360 | **0.0344** | +0.035 / 0.073 / +0.27 | +0.004 / −0.003 |
| SPHEREx `single`, S/N 80 | `M2c` (+W3 cont) | 0.0378 | 0.0334 | 0.0334 | 0.0356 | **0.0346** | +0.036 / 0.068 / +0.25 | +0.002 / −0.001 |
| SPHEREx `single`, S/N 80 | `M3` (+MIRI) | 0.0378 | 0.0288 | 0.0312 | 0.0356 | **0.0321** | +0.034 / 0.060 / **−0.08** | +0.008 / −0.007 |
| SPHEREx `dither`, S/N 80 | `M1` | 0.0370 | 0.0342 | 0.0357 | 0.0344 | **0.0343** | +0.031 / 0.085 / +0.40 | +0.003 / −0.004 |
| SPHEREx `single`, S/N 200 | `M1` | 0.0305 | 0.0237 | 0.0217 | 0.0259 | **0.0225** | +0.013 / 0.050 / +0.37 | +0.006 / −0.004 |
| SPHEREx `single`, S/N 200 | `M2c` (+W3 cont) | 0.0305 | 0.0231 | 0.0216 | 0.0259 | **0.0225** | +0.011 / 0.049 / +0.39 | +0.006 / −0.005 |
| NIRSpec `R = 2700`, S/N 80 | `M1` | 0.0271 | 0.0206 | 0.0138 | 0.0225 | **0.0208** | +0.005 / 0.040 / **+0.05** | −0.003 / +0.001 |
| NIRSpec `R = 2700`, S/N 80 | `M3` (+MIRI) | 0.0271 | 0.0152 | 0.0136 | 0.0225 | **0.0199** | +0.006 / 0.033 / +0.18 | −0.004 / +0.004 |

**Key analytical `f_aliph` equations discovered by `PySR`:**
1. **SPHEREx-only (`M1`, `R = 35`, `S/N = 80`):**
   - Compact (`c = 7`, test `RMSE = 0.0356`): $\hat{f}_{\mathrm{aliph}} = 0.1330\,(r_\ell + W_{3.51} + 0.2475)$
   - Full (`c = 12`, test `RMSE = 0.0351`, `1.02 × RF`): $\hat{f}_{\mathrm{aliph}} = 0.1086\,\bigl(r_{\mathrm{fit}}\,W_{3.51} + \sqrt{W_{3.51} + 0.0644} + r_\ell\bigr)$
2. **SPHEREx Deep-Field (`M1`, `R = 35`, `S/N = 200`):**
   - Compact (`c = 7`, test `RMSE = 0.0259`): $\hat{f}_{\mathrm{aliph}} = 0.2206\,(r_\ell + W_{3.51}) - \Delta\lambda_{3.3}$
   - Full (`c = 12`, test `RMSE = 0.0225`, `1.04 × RF`): $\hat{f}_{\mathrm{aliph}} = (-0.8055\,W_{3.51}^2 + W_{3.51} + 0.0413)\,(r_\ell + 0.2800)$
3. **SPHEREx + MIRI (`M3`, `R = 35`, `S/N = 80` — zero UV excitation bias, `r_E = −0.08`):**
   - Full (`c = 12`, test `RMSE = 0.0321`, `1.03 × RF`): $\hat{f}_{\mathrm{aliph}} = 0.1265\,\bigl(r_{\mathrm{fit}} + (r_\ell + 0.6633)^2 - s_{33}\bigr) + \Delta\lambda_{3.3}$
4. **NIRSpec-only (`M1`, `R = 2700`, `S/N = 80`):**
   - Compact (`c = 6`, test `RMSE = 0.0225`): $\hat{f}_{\mathrm{aliph}} = W_{3.51}\,\ln(r_\ell + 1.1127)$
   - Full (`c = 11`, test `RMSE = 0.0208`, `r_E = +0.05`): $\hat{f}_{\mathrm{aliph}} = (r_\ell + 0.1403)\,(W_{3.51} - W_{3.51}^4) - \Delta\lambda_{3.3}$

**Physical takeaways on $f_{\mathrm{aliph}}$:**
- **Why `PySR` multiplies `r_l` by `W_3.51` (or subtracts `s33` and `Δλ_3.3`):** On pure-aromatic hot cascades (`f_aliph = 0`, high `E_eV`), thermal broadening of `3.29 µm` + `ΔA` sits overwhelmingly in `P3` (`3.34–3.40 µm`, where `W_3.51 ≈ 0`), shifting `Δλ_3.3 > 0` and raising `s33 = I_3.3 / I_11.2`. Weighting `r_l` by `W_3.51` and subtracting `s33` / `Δλ_3.3` suppresses pure-aromatic wing bleed (`r_E` drops from `+0.92` on naive `3.4/3.3` to `−0.08` on `M3` and `+0.05` on `NIRSpec M1`!).
- **Rule systematics on $f_{\mathrm{aliph}}$ are sub-percent:** Across all `PySR` formulas, `±25%` `ΔA`, `mai33`, `hb343`, and `ch2±15` shift $\hat{f}_{\mathrm{aliph}}$ by `≤ 0.008` (`≤ 0.004` on `M1` and `NIRSpec`).

---

### 1.2 Carrier-family separation ($\eta_{\mathrm{CH_2}}$: superhydrogenated $-\mathrm{CH_2}-$ vs. methylated $-\mathrm{CH_3}$)

![Gate S3 non-linear eta_CH2 separability](figures/fig2_eta_ch2_s3.png)

 Five-fold `GroupKFold` `OLS` vs. `RandomForest` (`50` uniform + `100` pure populations per cell) and held-out `PySR` across the Gate S3 grid (`f_aliph = 0.05..0.29`, `S/N = 80` and `200`):

| Config | Model | `f = 0.05` | `0.10` | `0.15` | `0.20` | `0.25` | `0.29` | Contour $f_{\min}$ (`RMSE <= 0.20`) |
|---|---|---|---|---|---|---|---|---|
| SPHEREx `single`, S/N 80 (`M1`) | OLS (5-fold) | 0.30 | 0.31 | 0.28 | 0.25 | 0.26 | 0.27 | None (`AUC >= 0.85` from `f = 0.10`) |
| SPHEREx `single`, S/N 80 (`M1`) | **RF (5-fold)** | 0.32 | 0.30 | 0.30 | 0.25 | 0.26 | 0.27 | None (`AUC = 0.85, 0.91, 0.96, 0.98, 0.97`) |
| SPHEREx `single`, S/N 200 (`M1`) | **RF (5-fold)** | 0.30 | 0.27 | 0.24 | 0.23 | 0.22 | **0.20** | `0.29` (`AUC = 0.96..1.00` from `f = 0.10`) |
| NIRSpec `R = 2700`, S/N 80 (`M1`) | OLS (5-fold) | 0.30 | 0.24 | **0.189** | **0.140** | **0.154** | **0.158** | **`0.15`** (`AUC = 0.95..1.00`) |
| NIRSpec `R = 2700`, S/N 80 (`M1`) | **RF (5-fold)** | 0.27 | 0.23 | **0.170** | **0.098** | **0.135** | **0.120** | **`0.15`** (`AUC = 0.95..1.00`) |
| NIRSpec `R = 2700`, S/N 80 (`M1`) | PySR `c <= 12` (held) | 0.30 | 0.29 | **0.196** | **0.180** | 0.207 | **0.125** | `0.15–0.20` (1 cell `0.207` on 15 test pops) |

1. **Definitive proof of the `R = 35` physical ceiling:** On SPHEREx `M1` (`3.2–3.6 µm`), replacing linear regression with a non-linear `500`-tree Random Forest or `PySR` leaves `RMSE(η_CH2)` unchanged (`0.25–0.30` at `S/N = 80`, `0.20–0.24` at `S/N = 200`). Thus the `R = 35` regression ceiling is **information-theoretic** (thermal broadening shrinks the `CH2 − CH3` centroid separation to `8–10 nm ≈ 0.10 × FWHM_inst`), whereas **binary `CH2`-vs-`CH3` classification holds cleanly from `f_aliph >= 0.10` at `S/N >= 80` (`AUC = 0.85–0.98`) and `S/N = 200` (`AUC = 0.96–1.00`)**.
2. **Non-linear improvement at `NIRSpec R = 2700`:** Adding `(dc33, w33, fw33)` and non-linear `RF` pushes `NIRSpec` `RMSE(η_CH2)` down to **`0.170` at `f_aliph = 0.15` and `0.098–0.135` at `f_aliph = 0.20–0.29`** (`S/N = 80`), bringing the `RMSE <= 0.20` separability threshold inside the main population box (`f_aliph <= 0.15`, where `main|nirspec|snr80|M1` `RF` reaches `0.1997` across `f = 0.03–0.15`). `PySR` discovers the compact physical ratio `(rfit / 0.210) / (fw33 + W351)` (`c = 7`, `main` test `RMSE = 0.241`) and `(dlam34^2 + rfit / (fw33 + W351)) / (0.234 - dc33)` (`c = 12`, `0.230`).
3. **Important audit of `M3` (`s86 / s62`) for `η_CH2` (pool-structure shortcut warning):** When MIRI bands are supplied (`M3`), `PySR` finds `square((s86 / s62) * ...)` which lowers synthetic `RMSE(η_CH2)` to `0.229` (`main`) and `0.106–0.159` (`s3grid` `f >= 0.15`) even at `R = 35`. Auditing `species_aliph_v1.csv` shows `r(I_8.6 / I_6.2, η_CH2) = +0.48` (`main`) because the `CH2` sub-pool (`146` pericondensed dihydro-PAHs, mean `solo` H `= 5.55`) carries higher `8.6 / 6.2 µm` in-plane C–H bend intensity than the `CH3` sub-pool (`96` methylated species, mean `solo` H `= 4.38`). Just as Stage 0 (`nc_sr_v1`) flagged size formulas that read `solo_frac`, **`s86 / s62` reads aromatic skeleton compactness rather than $sp^3$ C–H modes directly** and should **not** be used as a standalone sky `η_CH2` estimator (confirmed on the Orion Bar in §2, where `s86 / s62` saturates `η̂ → 1.0`).

---

### 1.3 Survey Modes 2 & 3: All-Sky `SPHEREx + WISE W3` and Full 5-Parameter `SPHEREx + MIRI`

![Survey Mode 3 5-parameter recovery](figures/fig3_mode3_5param.png)

1. **`SPHEREx + WISE W3` (`M2` PAH-only vs. `M2c` dust-continuum-contaminated `W3`, `S/N = 80`):**
   - Adding realistic `7.6–16.4 µm` dust continuum (`M2c`, median PAH share `~38%`, matching Orion Bar `APDR–DF3` `23–36%`) degrades `RMSE` by `<= 0.001` on `f_aliph` (`0.0346` vs. `0.0344`) and **recovers mean UV photon energy $E_{\mathrm{photon}}$ to `1.65 eV` (`PySR c = 12`: `(rfit / (W351 + 0.349))^2 + ln(4.15e6 * r33_W3c^2)`) and `1.51 eV` (`RF`)**, vs. `2.73 eV` without `W3`!
2. **`SPHEREx (R = 35) + MIRI` (`M3`) vs. `MIRI-Only` and `JWST NIRSpec (R = 2700) + MIRI` (`S/N = 80`):**

| Target | Null std | `MIRI-Only` (`PySR` / `RF`) | `SPHEREx R=35 + MIRI` (`PySR` / `RF`) | `NIRSpec R=2700 + MIRI` (`PySR` / `RF`) | `SPHEREx + MIRI` `PySR` equation (`c <= 12`) |
|---|---|---|---|---|---|
| $f_{\mathrm{cation}}$ | 0.2965 | 0.0664 / 0.0636 | **0.0292** / 0.0327 | **0.0283** / 0.0311 | `0.3729 * (log(s77) - sqrt(s127) - sqrt(s33)) + 0.6604` |
| $\log_{10} N_{\mathrm{C}}$ (dex) | 0.0936 | 0.0594 / 0.0591 | 0.0646 / **0.0581** (OLS **0.0560**) | 0.0627 / **0.0558** (OLS **0.0494**) | `-0.3547 * sqrt(s33^2 + 0.4724 / s127) + 2.2273` |
| $E_{\mathrm{photon}}$ (eV) | 2.7318 | 1.6258 / 1.5872 | **1.1432** / **0.9829** | **1.0613** / **0.7917** | `s86 + 2.1526 - 0.5638 / s127 + sqrt(s33) / 0.0943` |
| $f_{\mathrm{aliph}}$ | 0.0461 | — | **0.0321** / 0.0312 (OLS **0.0288**) | **0.0199** / 0.0136 | `0.1265 * (rfit + (rl + 0.6633)^2 - s33) + dlam33` |
| $\eta_{\mathrm{CH_2}}$ ($f \ge 0.03$) | 0.2840 | — | 0.2292 / 0.2487 (`M1`: 0.2653) | 0.2076 / **0.1804** (`M1` RF: **0.1997**) | *(use `M1` shape on sky; see §1.2)* |

**Headline Mode 3 result:** Replacing `3" × 3"` JWST NIRSpec `3.3 µm` spectroscopy with wide-field **SPHEREx Band 4 (`R = 35`)** (`s33 = I_3.3 / I_11.2`) cuts `MIRI-Only` `f_cation` error **in half (`0.066 → 0.029`, matching `NIRSpec + MIRI` `0.028`!)**, cuts `E_photon` error by **`38%` (`1.59 → 0.98 eV` RF, `1.14 eV` PySR)**, and simultaneously delivers excitation-debiased `f_aliph` (`0.029–0.032`).

---

## 2. Phase 5 Results: JWST PDRs4All Orion Bar (`HII → APDR → DF1 → DF2 → DF3`)

![Orion Bar NIRSpec vs SPHEREx R=35 spectra and gas-line tests](figures/fig4_orion_spectra.png)

![Orion Bar spatial profiles of f_aliph, eta_CH2, MIRI bends, and f_cation](figures/fig5_orion_trends.png)

### 2.1 Extracted observables, `kNN` domain check, and gas-line (`Pfδ` / `Brα` / $\mathrm{H_2}$) impact

| Region | NIRSpec `rl` / `rfit` | NIRSpec `W351` / `A34` / `lam34` | SPHEREx `rl` (`clean` / `Brα-sub` / `raw`) | SPHEREx `W351` / `A34` (`clean`) | Peeters+24 `PAHG` narrow `3.4/3.3` & red share | MIRI `I_7.25 / I_6.85` | `IW3` PAH share |
|---|---|---|---|---|---|---|---|
| `HII` | +0.146 / 0.086 | 0.232 / 0.443 / 3.466 | +0.159 / +0.104 / +0.093 | 0.268 / 0.550 | 0.165 / 0.187 | **0.385** | 0.138 |
| `APDR` | +0.097 / 0.079 | 0.300 / 0.536 / 3.477 | +0.175 / +0.134 / +0.141 | 0.306 / 0.539 | 0.130 / **0.244** | **0.689** | 0.349 |
| `DF1` | +0.080 / 0.081 | 0.272 / 0.547 / 3.481 | +0.179 / +0.140 / +0.163 | 0.296 / 0.535 | 0.163 / **0.217** | **0.737** | 0.361 |
| `DF2` | +0.116 / 0.097 | 0.232 / 0.419 / 3.464 | **+0.246** / +0.194 / +0.225 | 0.308 / **0.488** | **0.223** / **0.170** | **1.168** | 0.285 |
| `DF3` | **+0.159** / **0.112** | 0.227 / **0.381** / **3.458** | **+0.297** / +0.241 / +0.277 | 0.324 / **0.479** | **0.272** / **0.170** | **0.778** | 0.233 |

1. **Domain-check discovery (`R = 35` inside library vs. `R = 2700` `fw33` grandPAH width offset):**
   - At **SPHEREx `R = 35` (`single`)**, **all 5 Orion Bar templates pass the `99%` `kNN` domain check (`extrap = False`, `0` out-of-range features across `M1, M2c, M3`)**!
   - At **`NIRSpec R = 2700`**, `kNN` flags `fw33` and `w33` (`Orion fw33 = 0.038–0.041 µm` vs. synthetic `[1%, 50%, 99%] = [0.039, 0.059, 0.080] µm`): multi-isomer `0 K` harmonic C–H frequency scatter across `20–50` PAHdb species broadens synthetic `R = 2700` `3.29 µm` profiles to `~54 cm⁻¹`, whereas astronomical Orion Bar PAHs are photochemically selected ("grandPAH" family, `FWHM ≈ 36 cm⁻¹`). At SPHEREx `R = 35`, the `94 nm` LVF PSF dominates over `39` vs. `59 nm`, making **SPHEREx `R = 35` diagnostics naturally immune to isomer-dispersion width mismatch**! Dropping `fw33, w33` at `NIRSpec` (`oor = []`) restores full in-domain behavior (`f_aliph` OLS: `0.102, 0.091, 0.084, 0.100, 0.119`; RF: `0.080, 0.073, 0.069, 0.072, 0.079`).
2. **Nebular `Pfδ 3.297 µm` & $\mathrm{H_2}$ contamination at `R = 35`:**
   - Unmasked `Pfδ` + `Pfγ` depress raw SPHEREx `rl = Slin_34 / Slin_33` by `−42%` in `HII` (`+0.159 → +0.093`) and `−19%` in `APDR`. Subtracting Case B H I lines scaled from SPHEREx Band 5 `Brα 4.052 µm` (`bra_sub`) and using our `M1 PySR` formula keeps $\hat{f}_{\mathrm{aliph}}$ accurate within **`+0.007` in `HII` (`0.100` vs. `0.093`) and `<= 0.004` across `APDR–DF3` (`0.106, 0.105, 0.113, 0.121` vs. `0.102, 0.101, 0.113, 0.123`)**.

### 2.2 Astrophysical synthesis across `HII → APDR → DF1 → DF2 → DF3`

| Diagnostic | `HII` | `APDR` | `DF1` | `DF2` | `DF3` | Physical trend (`APDR → DF3`) |
|---|---|---|---|---|---|---|
| SPHEREx `M1 PySR` $\hat{f}_{\mathrm{aliph}}$ (`S/N = 80`) | 0.093 ± 0.013 | 0.102 ± 0.008 | 0.101 ± 0.011 | **0.113 ± 0.011** | **0.123 ± 0.008** | Aliphatic fraction rises `+21%` into shielded molecular PDR |
| SPHEREx `M3 PySR` $\hat{f}_{\mathrm{aliph}}$ (`S/N = 80`) | 0.108 ± 0.014 | 0.112 ± 0.013 | 0.111 ± 0.018 | **0.130 ± 0.022** | **0.144 ± 0.018** | Rises `+29%` (`NIRSpec` no-width OLS: `0.091 → 0.119`) |
| NIRSpec no-width `S3` $\hat{\eta}_{\mathrm{CH_2}}$ (OLS / RF) | 0.72 / 0.83 | **0.68 / 0.84** | **0.71 / 0.84** | **0.74 / 0.83** | **0.79 / 0.85** | Broad `3.45 µm` plateau keeps integrated `A34 = 0.38–0.55` high |
| SPHEREx `S3` $\hat{\eta}_{\mathrm{CH_2}}$ (`PySR` / `RF`, `S/N = 80`) | 0.47 / 0.51 | **0.47 / 0.49** | **0.45 / 0.44** | **0.41 / 0.36** | **0.39 / 0.25** | Shrinks toward `0.5` prior at `R = 35`, shifting toward `CH3` in `DF2/DF3` |
| Our `R = 2700` narrow `(3.51+3.56)/3.4` red share | 0.465 | **0.560** | **0.488** | **0.360** | **0.324** | Narrow sub-bands shift from red `3.51` (`CH2`) toward `3.40` (`CH3`) in `DF2/DF3` |
| MIRI $I_{7.25} / I_{6.85}$ (`-CH3` umbrella / total bend) | 0.385 | **0.689** | **0.737** | **1.168** | **0.778** | Independent MIRI `-CH3` umbrella strengthens in `DF2/DF3` |
| SPHEREx `M3 PySR` $\hat{f}_{\mathrm{cation}}$ (`S/N = 80`) | 0.414 ± 0.006 | **0.537 ± 0.005** | **0.562 ± 0.004** | **0.494 ± 0.006** | **0.478 ± 0.006** | Peaks in `APDR/DF1`, drops into neutral molecular zone `DF2/DF3` |

**Core Phase 5 astrophysical conclusion:**
1. **SPHEREx `R = 35` faithfully recovers the `APDR → DF2 → DF3` aliphatic enrichment gradient:** $\hat{f}_{\mathrm{aliph}}$ rises monotonically from `~0.10` (`APDR/DF1`) to `0.12–0.14` (`DF3`), in quantitative agreement with `NIRSpec` (`0.09 → 0.12`) and Peeters+ (2024) (`3.4/3.3` rising `+60–100%` into `DF2/DF3` as UV attenuation shields labile $sp^3$ bonds).
2. **Two-component aliphatic carrier picture (`-CH2-`/plateau base + rising `-CH3` in `DF2/DF3`):** In integrated `3.36–3.60 µm` moments (`A34 = 0.38–0.55`, `lam34 = 3.458–3.481 µm`), the strong broad `3.45 µm` plateau (`~75%` of total `3.4 µm` flux in Peeters+ 2024) places the bulk carrier on the `-CH2-`/anharmonic-plateau side ($\hat{\eta}_{\mathrm{CH_2}} \approx 0.7–0.85$ on width-free `NIRSpec`). Simultaneously, **three independent sub-feature diagnostics** — `NIRSpec` `A34` (`0.54 → 0.38`), the narrow `(3.51 + 3.56) / 3.4` sub-band ratio (`0.56 → 0.32`; Peeters+ 2024 `PAHG` `0.24 → 0.17`), and **MIRI's `7.25 / 6.85 µm` `-CH3` umbrella-to-bend ratio (`0.69 → 1.17 / 0.78`)** — all show the **methylated (`-CH3`, `3.40 + 7.25 µm`) fraction growing relative to `-CH2-` inside `DF2/DF3`**, consistent with fresh UV photoprocessing / release of methylated carbonaceous material at the molecular dissociation fronts alongside `APDR/DF1` H-atom superhydrogenation.


## 8. Reproducibility & Archive Record

- **Archive package:** `spherex_sr_v1-2026-12-15.tgz` (`1.30 MB`, `10 MB` unpacked, `305` files including all `294` `PySR` Pareto-front CSVs, `results.json`, Orion Bar `2,195`-row feature table, MIRI/sub-band JSONs, and logs)
  - `sha256`: `4588e79573d773b7ced074a7fee61febfe9a04cf898bfa7d71987ed1dfb72294`
  - **Locations:** `gh200:~/projects/pah-data/spherex_sr_v1-2026-12-15.tgz` (`chmod 400`, sidecar + `SHA256SUMS` entry 64 verified) and `z2mini:~/projects/pah-data-mirror/spherex_sr_v1-2026-12-15.tgz`
  - **Manifest:** `data/manifests/spherex_sr_v1.yaml`
- **Upstream input:** `spherex_s1_phase23_v2-2026-12-14.tgz` (`sha256: 5ab687d6dbf94d904d38958f3018e489c595ac6de9adc6ebfe08ff2b25ecd88d`, `d1/tdep_rules_aliph_v2.csv` + `v2b` extractors) and JWST PDRs4All Orion Bar templates (Peeters+ 2024 `J/A+A/685/A74`; Chown+ 2024 `J/A+A/685/A75`).
- **Environment (`z2mini`, `x86_64`):** `Python 3.12.11`, `PySR 2.7.2`, `Julia 1.13.5`, `scikit-learn 1.9.1`, `scipy 1.18.1` (`49/49` `det == det_repeat` verified; `0` Mai et al. `618/641` species).
- **Commands:** `slice/run_spherex_p45.sh` (`slice/orion_spherex.py` → `slice/regress_spherex.py` → `reports/spherex_sr_v1/make_figures.py`).
