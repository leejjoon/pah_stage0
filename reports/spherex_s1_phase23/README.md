# SPHEREx Stage 1, Phases 2 and 3: carrier-split cascades, SPHEREx measurement, Gates S2 and S3

Branch `feat-spherex-aliph`, gh200, 2026-12-13. Plan: `SPHEREX_STAGE1_PLAN.md` (shared notes), Phases 2–3, with the
coordinator guardrails of 2026-12-12 16:37 and 2026-12-13 13:47. Rules: `d1/tdep_rules_aliph_v1.csv` (Phase 1,
accepted 2026-12-13).

**Results in brief** (first gate run; Gate S3 revised in §3, see there). **Version 2b (2026-12-14, coordinator
review): see §5. It changes the S2 and S3 numbers below. Both gates still fail against the plan's thresholds;
NIRSpec now reaches η RMSE ≤ 0.20 in the f_aliph 0.15–0.20 cells (robustly only at 0.20, S/N ≥ 80), not above.**
- **Gate S2 fails** at every sampling and S/N, NIRSpec included. With an unbiased (inverse) calibration of 3.4/3.3,
  pure-aromatic controls have a median f̂_aliph of about −0.02 but a 95th percentile of 0.09–0.12 even without noise
  (p95 − median ≈ 0.13).
  - The spread tracks photon energy: r(f̂, E) = 0.5–0.8.
  - It is the same without the ΔA background (variant `noda`, calibrated on its own training set): p95 − median ≈ 0.13.
  - ΔA shifts the offset (≈ 0.1 in f_aliph units), not the spread. The spread comes from population diversity: the
    temperature-dependent 3.3 µm red wing, which one fixed template cannot remove, and molecule-to-molecule 3.4/3.3
    differences.
- **Gate S3 fails at SPHEREx resolution, and nearly fails at NIRSpec.** Models are trained once across all f_aliph
  cells (f_aliph unknown, as on the sky), grouped by population.
  - Classifying pure CH2 against pure CH3 is feasible: AUC ≥ 0.85 from f_aliph ≈ 0.10 for SPHEREx at S/N ≥ 80, from
    0.15 for NIRSpec (0.10 with gradient boosting), and from 0.20 at S/N 30–50.
  - Regressing η_CH2 to RMSE ≤ 0.20 is not reached by linear models in any mode, not even NIRSpec without noise
    (0.22–0.30; null 0.29). A gradient-boosting model reaches 0.16–0.20 only for f_aliph ≳ 0.2–0.3, at SPHEREx S/N 200
    or NIRSpec.
  - At All-Sky S/N (20–50), η_CH2 is not recoverable at R = 35 at any f_aliph up to 0.29.
- **The asymmetry is small and shrinks with temperature.** The MLMD centroid contrast CH2 − CH3 at R = 35 is +20–26 nm
  at 300 K and +8–10 nm at 600–900 K, against an instrument FWHM of ≈ 99 nm. For cations at 900 K it reverses
  (−4 nm). The plan assumed 0.8–1.1 FWHM. The rules reproduce the contrast within about 5–8 nm and mostly
  underpredict it, so the gates are conservative in that respect.

## 1. Instrument correction to the plan

The 3.3–3.6 µm range lies in **SPHEREx Band 4, 2.42–3.82 µm at R ≈ 35** (17 channels). Band 5 covers 3.82–4.42 µm at
R ≈ 110. Sources: SPHEREx instrument page; Hui et al. 2026, arXiv 2602.09139. The plan's "Band 3 2.42–3.83 µm at
R = 41, Band 4 3.83–5.0 µm at R = 35" is wrong. Phase 3 uses R = 35 (Band 4) and R = 110 (Band 5, red anchor only).

## 2. Phase 2

| Step | Code | Output (gh200 `/var/tmp/jjlee-pah/spherex_s1/phase2/`) |
|---|---|---|
| Species table | `slice/aliph_pool.py` → `slice/species_aliph_v1.csv` | `gapfill_sticks_v1.npz` |
| Emission | `slice/emission.py --aliph-rules d1/tdep_rules_aliph_v1.csv --ped-ext 0.35 --grid-max 3950 --gapfill-sticks …` (+ the Stage-0 v5 clean and cation tables) | `emission_spherex_v1.h5` (2,613 species × 7 energies × 6 variants + harm; 3.6 GB) |
| Populations | `slice/populations.py --design v5_ch2_ch3 --n 3000 --n-ctrl 300 --nc 40,105 --faliph 0,0.15` | `pop_v5_ch2_ch3.h5`, `_labels.csv` |
| Gate S3 grid | same, `--s3-grid 0.02,0.05,0.10,0.15,0.20,0.25,0.30 --s3-n 150 --n 1050 --nc 40,56 --seed 11` | `pop_s3grid.h5` |

**Species (`species_aliph_v1.csv`, 2,613 used):**
- the 2,372 aromatic rows of `species_nc_v1.csv`;
- 90 PAHdb aliphatic rows (Phase 0, verdict ok, C/H only);
- 151 gap-fill DFT rows (q0: 39 CH3 + 26 CH2; q1: 39 CH3 + 47 CH2).

Aliphatic totals: q0 48 CH3 + 66 CH2, q1 48 CH3 + 79 CH2.

**CPHF-pole screen** (total > 500 km/mol per C, or > 1,500 km/mol of C–H stretch for aromatic species) drops 15
species. Among them are `C94H26_v4u9427_q1` and `C98H28_v4u566_q1` (I_CH = 459,000 km/mol), which were in the Stage-0
v5 pool. The C–H cap is not applied to aliphatic species: C96H47+ carries 5,600 km/mol of C–H without a pole.

**Frequency axes (guardrail 2.1):**
- PAHdb and own sticks, except aromatic cations, have their C–H stretches rescaled by 0.9578/0.9597. Aromatic cations
  stay as stored, because the D1 rule was fitted on stored sticks.
- Gap-fill sticks use PAHdb's piecewise scale below 1800 cm⁻¹ and 0.9578 above 2500 cm⁻¹.

**Emission (`--aliph-rules`):**
- Lines ≥ 2500 cm⁻¹ are routed as in the rules fit (FA = 3025 cm⁻¹) and take per-carrier position, width and strength.
  Every other line keeps the Stage-0 v5 tables.
- Choices:
  - neutral aromatics take the mean of the q0 CH3/CH2 3.3_arom rules;
  - the 3.3_arom `scale300` is divided out of all C–H bands and ΔA, so the 3.3 µm band keeps the DFT/PAHdb intensity at
    300 K (as the 6–17 µm bands do) and the 3.4/3.3 ratios stay those of the MLMD;
  - tabulated g and ΔA are held at their 900 K values above 900 K, and N_C is held within 20–120 C for size terms.
- ΔA = (d0 + d1·N_C)·φ_P(T) plus a per-species ε ~ N(0, σ(T)). σ is the robust s.d. of the 3.4_b residual:
  q0 9.9/11.7/25.1, q1 8.7/12.1/21.6 km/mol. ΔA is put on every species, as Gaussian-smoothed boxes
  (FWHM 38 cm⁻¹) renormalised to their 2750–2990 cm⁻¹ integral (guardrail 2.2), times the Planck factor.
- Variants:
  - `noda` (no ΔA);
  - `hb343` (v = 2 → 1 hot band at −110 cm⁻¹, FWHM 32, strength 2·exp(−hcν/kT));
  - `mai33` (Stage-0 Mai 3.3 µm rule on the 3.3_arom lines);
  - `ch2p15` / `ch2m15` (neutral CH2 ×1.15 and CH3 ×0.85, and the reverse).

**Checks:**
- Without `--aliph-rules`, output is byte-identical to the committed version on 4 test species.
- An isothermal evaluation of the same parameter code reproduces `rules_aliph_closure_L16.tsv` on the 184 q1 species:
  3.4_b 1.000; 3.3_b 1.000–1.011, where the extra up to 1.1% at 900 K is the ΔA tail above 2990 cm⁻¹.

**Populations (`v5_ch2_ch3`):**
- Definitions: f_aliph = Σw·nH_aliph / Σw·nH (number weights, the plan's definition), and
  η_CH2 = Σw·(nH_CH2 + nH_tert) / Σw·nH_aliph.
- The v3 weights (edges, N, own) are built on the aromatic species. Each 0.1 dex size bin then hands a share of its
  aromatic weight to its aliphatic species, so the size distribution is unchanged. The shares and per-carrier tilts
  are solved per charge for both targets.
- **The pool caps f_aliph.** No aliphatic species sit above 100 C, and few large superH neutrals exist (pure-CH2 q0
  reaches ≈ 0.10 at logNc0 = 2.02). The main box is therefore f_aliph ∈ [0, 0.15], not the plan's [0, 0.35].
  - Main set: |f_aliph miss| 95th percentile 0.0004, max 0.02; realised 5D |r| ≤ 0.027 for every pair.
  - Aliphatic n_eff: median 40.
- The Gate S3 grid uses logNc0 ∈ [1.60, 1.75], where higher f_aliph is reachable. Realised cell medians are
  0.020…0.286, with misses up to 0.11 in the 0.30 cell.
- The edge-target labels absorb the aliphatic species, so realised solo/trio fractions miss their targets (rms 0.04–0.09).
  They remain nuisance labels.

## 3. Phase 3

`slice/measure_spherex.py` (output under `phase2/feat_*.csv`; template `template_v1.json`).

**Instrument and scene:**
- Gaussian channel response of FWHM λ/R.
- Sampling modes:
  - `single`: 17 + 17 channel centres;
  - `dither`: 4× samples, per-sample noise ×2;
  - `nirspec`: R = 2700, Nyquist sampled, 2.87–4.20 µm.
- Continuum from the v3 labels: stellar + 800 K dust, power law, or modified blackbody, at cont_level × the 3.3 µm
  peak.
- 3.05 µm ice screen: τ = 0 for half the populations, U(0, 0.5) for the rest.
- S/N per channel at the 3.3 µm peak: 20/30/50/80/200, plus noise-free.

**Extractors:**
- **Slin:** PCHIP anchors; the 3.29 µm wing is removed with the median r/I33 template of the noise-free training
  controls. Gives Slin_34, λ̄_3.4 and A_3.4.
- **Sfit:** quadratic continuum × ice + 3.29/3.40/3.51 µm Gaussians. Gives W_3.51 and λ_3.3.

`slice/spherex_gates.py` produces `results/gate_s2.tsv`, `gate_s3.tsv`, `gate_s3_thresholds.json`, `s2_estimator.json`,
`gates_summary.txt` and `gate_s3_map.png`. The ground-truth check is `d1/mlmd_r35_check.py` → `results/mlmd_r35_check.tsv`.

### Gate S2 (pure-aromatic controls, held-out 30%)

The f_aliph estimators are calibrated on the training split before the gate was read. PySR comes in Phase 4.

| Estimator | Behaviour on the 84 controls |
|---|---|
| Forward OLS (3.4/3.3, or multi-feature) | Biased +0.03 (noise-free) to +0.06 (S/N 30): regression toward the mean f_aliph |
| Inverse (3.4/3.3 = a + b·f, inverted) | Median ≈ 0 (−0.02…+0.01), but the spread fails |

Inverse-calibration controls, median / p95:

| | noise-free | S/N 30 | S/N 200 |
|---|---|---|---|
| single (R = 35) | −0.021 / 0.121 | +0.001 / 0.182 | −0.017 / 0.128 |
| nirspec | −0.024 / 0.109 | −0.024 / 0.111 | −0.022 / 0.111 |
| single, `noda` | −0.115 / 0.020 | | |

- The false positives track photon energy: f̂ is −0.08 at E < 6 eV and +0.08 at E > 9 eV; r(f̂, E) = 0.6–0.9. They do
  not depend on charge.
- Adding λ_3.3 as an excitation proxy barely helps.
- `hb343` and `mai33` add +0.01–0.03.
- **The cause is ΔA.** Without it the controls are clean, and the noda intercept shift (−0.12) shows that ΔA alone is
  worth f_aliph ≈ 0.1 on average.
- **ΔA is not the cause of the spread.** Calibrated on its own training split (`inv_self`), `noda` gives p95 − median
  0.13 (noise-free) and 0.18 (S/N 30), the same as tdep. ΔA's effect is an offset of ≈ 0.1 in f_aliph units, which any
  calibration absorbs.
- **For Phase 4:** an f_aliph formula needs an excitation term, e.g. 3.3/11.2, the 6–9 µm bands (MIRI, WISE W3) or the
  3.3 µm profile itself. With 3.4/3.3 alone the false-positive p95 stays near 0.1, whatever the S/N.
- **Caveat:** the neutral ΔA was fitted on aliphatic neutrals with the cation window shape φ, because there is no
  aromatic-only neutral MLMD. At 900 K the neutral ΔA per C is 2.3× the cation value. This moves the zero point of
  f_aliph, not the spread.

### Gate S3 (CH2 vs CH3 asymmetry, 1,050 grid populations × 2 noise draws)

**How it is scored.** One model per (variant, mode, S/N), trained across all seven f_aliph cells and scored per cell,
5-fold GroupKFold by population (both noise draws of a population stay in one fold).
- Features: A34, λ̄34, W351 and λ33, plus the measured Slin and Sfit 3.4/3.3 (observables; across cells they cannot
  stand in for η).
- RMSE(η) is from a linear regression on the uniform third. AUC compares the pure-CH2 and pure-CH3 thirds, by
  logistic regression.
- Two references:
  - shape only, without the 3.4/3.3 ratios;
  - "fixed-f", a per-cell model with the ratios. This is an upper bound: when f is known, 3.4/3.3 itself carries η
    through the carriers' different C–H intensities per H.
- A first version trained per cell with the ratios (the fixed-f case) and let noise draws cross folds; it overstated
  the R = 35 results and is superseded.
- Realised f_aliph per cell (CH3 / CH2 / uniform thirds): 0.02 … 0.15 on target. In the high cells the pure-CH2 third
  falls short: 0.184 at 0.20, 0.219 at 0.25, 0.246 at 0.30.

Variant tdep, pooled model, RMSE / AUC per realised f_aliph cell. Pass needs RMSE ≤ 0.20 and AUC ≥ 0.85.

| Mode | S/N | f 0.05 | f 0.10 | f 0.15 | f 0.20 | f 0.29 | Threshold |
|---|---|---|---|---|---|---|---|
| single | noise-free | 0.26/0.88 | 0.17/0.99 | 0.18/0.99 | 0.17/1.00 | 0.15/1.00 | 0.10 |
| single | 30 | 0.30/0.64 | 0.30/0.75 | 0.30/0.78 | 0.25/0.88 | 0.30/0.89 | none |
| single | 80 | 0.29/0.71 | 0.29/0.89 | 0.26/0.90 | 0.25/0.95 | 0.26/0.99 | none |
| single | 200 | 0.27/0.81 | 0.24/0.97 | 0.23/0.99 | 0.21/1.00 | 0.19/1.00 | 0.29 (marginal; bootstrap fails) |
| dither | 200 | 0.26/0.88 | 0.23/0.97 | 0.26/0.98 | 0.24/0.98 | 0.26/0.99 | none |
| nirspec | noise-free | 0.32/0.56 | 0.28/0.72 | 0.25/0.96 | 0.22/0.98 | 0.23/1.00 | none |
| nirspec | 80 | 0.30/0.57 | 0.30/0.73 | 0.26/0.95 | 0.23/0.98 | 0.23/0.99 | none |

- **Shape-only is no better.** Without the ratios the model is the same or worse: RMSE 0.20–0.30 everywhere; AUC ≥ 0.85
  from f ≈ 0.15 (NIRSpec) or 0.10–0.20 (R = 35, S/N ≥ 80).
- **Fixed-f upper bound:** NIRSpec reaches RMSE 0.12–0.19 from f = 0.10–0.15. So the information is there when f is
  known, but a model pooled across f does not recover it linearly.
- **Gradient boosting** (pooled, all features, scratch check, not in the tables), RMSE / AUC:
  - single noise-free: 0.15–0.20 / ≥ 0.98 from f 0.15;
  - single S/N 80: ≥ 0.27 / 0.91–0.98;
  - single S/N 200: 0.16 at f 0.29, 0.21–0.23 at f 0.15–0.25;
  - NIRSpec S/N 80: 0.17–0.19 / 1.00 from f 0.20.

  Nonlinear models help, but even then η regression passes only at f ≳ 0.2–0.3.
- **NIRSpec beats R = 35 only marginally in the pooled tests.** The Slin extractor and its fixed-shape wing template
  limit both resolutions alike. A better 3.3 µm wing model is the obvious lever for Phase 4.
- **Dithering:** under this noise model (4× the samples at 2× the per-sample noise), dithering adds nothing. That is a
  property of the assumed noise model, not a measured result.
- **Robustness** (the tdep pooled shape model applied to each variant; largest shift of mean η̂ − η over cells at
  S/N 80–200, measured against the same model on tdep in the same cell; `results/variant_shift_net.tsv`, written by
  `make_figures.py`; single / NIRSpec):

  | Variant | single | NIRSpec |
  |---|---|---|
  | `noda` (ΔA treatment; the largest systematic) | −0.10 | +0.14 |
  | `mai33` | +0.07 | −0.03 |
  | `ch2p15` / `ch2m15` | +0.02 / −0.02 | +0.03 / −0.04 |
  | `hb343` (3.43 µm hot band) | −0.02 | −0.02 |

  Only ΔA comes near the 0.20 RMSE target. Correction (2026-12-13): an earlier version of this table took
  `cross_bias` from `gate_s3.tsv` as it stands (0.21 / 0.18, 0.15 / 0.09, 0.12–0.13 / 0.07–0.09, 0.11 / 0.08). That
  column is the raw mean η̂ − η, which includes the model's own per-cell bias on tdep (regression toward the mean,
  −0.09 to +0.07); every variant shares it (`figures/fig_variants.png`).

### MLMD ground truth at R = 35 (guardrail 2.3)

Isothermal absorption, raw moments on 3.36–3.60 µm (no wing removal), for 104 q0 + 85 q1 S1 + 99 D1 spectra.
Rules − MLMD, median per (charge, carrier, T):
- **λ̄_3.4:** −8 to +4 nm. The CH2 cations at 900 K are the worst case: −5 nm at R = 35, −11 nm at R = 2700.
- **A_3.4:** −0.05 to +0.01.

CH2 − CH3 contrast at R = 35:

| | 300 K | 600 K | 900 K |
|---|---|---|---|
| q0 MLMD / rules | +20.4 / +12.8 nm | +9.2 / +11.7 nm | +10.0 / +10.3 nm |
| q1 MLMD / rules | +25.7 / +18.0 nm | +7.9 / +3.3 nm | −3.8 / −4.8 nm |

- The rules underpredict the cold contrast by about 30–40%, so the gates are conservative there.
- The contrast is a tenth to a quarter of the R = 35 FWHM, not the plan's ≈ 1 FWHM.

## 4. Open items

- **Gate S2** needs either a pure-aromatic neutral MLMD to pin the q0 ΔA, or Phase 4 formulas with an excitation proxy
  from outside the 3.3–3.6 µm window.
- **f_aliph box:** [0, 0.15] for the decorrelated set, limited by the pool. The plan's 0.35 is reachable only for small
  sizes or cations.
- **Not done here:**
  - MIRI 6.85/7.25 µm bend rules (none fitted; the 6–17 µm bands are on the Stage-0 tables);
  - h3 skewness;
  - gas-line masks (the synthetic spectra have no lines);
  - Phases 4–5 (z2mini).

## 5. Version 2b (2026-12-14): coordinator fixes to the extractors and scoring

The coordinator's review of `e8295af` (shared notes, `pah_coordinator` note, 2026-12-14 00:08 KST) asked for three
fixes before the tables go to z2mini for Phases 4–5. They are in `slice/measure_spherex.py` (v2b is the default;
`--v1` reproduces version 1 exactly, checked on 21,000 rows; `--voigt-r35` gives the first v2 run; `--no-ice`,
`--no-anchors`, `--no-voigt` switch the parts off) and `slice/spherex_gates.py` (third argument `_v2b`). Outputs:
`feat_*_v2b.csv`, `template_v2b.json` in `gh200:/var/tmp/jjlee-pah/spherex_s1/phase2/`, gate results in
`results_v2b/`, and the package `spherex_s1_phase23_v1-2026-12-14b.tgz` (manifest
`data/manifests/spherex_s1_phase23_v1.yaml`). The first v2 package (`-2026-12-14`, results in `results_v2/`) is
superseded.

**Fix 1: moments clipped, f_aliph = 0.02 cell dropped.** When Slin_34 ≈ 0, λ̄34 and A34 are 0/0: version 1 had λ̄34
from −162 to +115 µm and A34 from −1,296 to +660, which flattened the pooled linear and logistic fits. λ̄34 (and
`_raw`) is clipped to [3.30, 3.65] µm and A34 to [−0.5, 1.5] in the tables themselves, so Phase 4 sees the clipped
values; an undefined moment is set to the lower bound. Gate S3 drops the f_target < 0.03 cell (the plan's cut) from
training and scoring. On the version 1 tables this alone raises NIRSpec's AUC at f = 0.10 from 0.69–0.73 to
0.94–0.99, and gives NIRSpec η RMSE 0.19–0.24 at f ≥ 0.15 (the coordinator reported 0.17–0.20).

**Fix 2: ice, anchors, Sfit.** Sfit runs first; Slin then works on the samples divided by exp(−τ_fit φ) (the
3.08–3.15 µm anchor sits at φ = 0.88; the version 1 template had τ = 0). An anchor with fewer than nfac² samples
takes the nfac² nearest (dither: 4 samples at 2× noise, single's anchor noise). For NIRSpec, Sfit's 3.29 µm band is
a Voigt (Lorentzian FWHM free in 0.015–0.080 µm); centre free in 3.25–3.33 µm.

Ablation (300 / 1,050 populations, variant tdep; `--no-*` switches):

| Configuration | SPHEREx S/N 80: AUC at f 0.10 | SPHEREx S/N 200: RMSE f 0.15 / 0.20 | NIRSpec S/N 80: RMSE f 0.15 / 0.20 | S2 p95 + c33, w33: single noise-free / S/N 30 |
|---|---|---|---|---|
| version 1 + fix 1 | 0.89 | 0.21 / 0.21 | 0.22 / 0.19 | — |
| v2 (Voigt at every R) | 0.78 | 0.27 / 0.21 | 0.20 / 0.18 | 0.028 / 0.185 |
| v2 without ice division | 0.77 | 0.28 / 0.22 | 0.19 / 0.18 | 0.054 / 0.243 |
| v2 without Voigt | 0.89 | 0.22 / 0.21 | 0.24 / 0.20 | 0.029 / 0.188 |
| **v2b** (Voigt for NIRSpec only) | 0.89 | 0.22 / 0.21 | 0.20 / 0.18 | 0.029 / 0.189 |

- The Voigt is what hurt R = 35: its Lorentzian width is unconstrained there (10–17 % of fits at a bound) and it
  changes W351 (single-feature AUC at f 0.10, S/N 80: 0.77 → 0.67). At NIRSpec it helps.
- The ice division helps S2 and costs S3 nothing. It makes control 3.4/3.3 independent of the ice depth
  (r 0.73–0.81 → 0.10–0.17) at the price of ≈ 30 % more 3.4/3.3 noise at R = 35 (the τ_fit error is ≈ 0.10 at S/N 30).
- The anchor change only affects dither (whose 3.4/3.3 noise now equals single's).

**Fix 3: new observables.** c33, w33 (flux-weighted centroid and RMS width of the 3.20–3.36 µm residual) and mid-IR
band integrals I62, I77, I86, I112, I127 (Stage-0 windows, PCHIP local continuum) and IW3 (top-hat 7.6–16.4 µm). The
mid-IR columns are the PAH emission alone: no continuum, no noise, no instrument. On the sky W3 is
continuum-dominated, so Mode 2 here is an optimistic bound. All integrals are in eV per absorbed photon.

### Gate S2, v2b

Inverse calibrations rl = a + b f + c·z, inverted; z = (c33, w33) "c33", (c33, log Slin_33/IW3) "Mode 2",
(c33, log Slin_33/I112, log I77/I112) "Mode 3". 95th percentile of f̂_aliph on the held-out pure-aromatic controls,
variant tdep (all medians within ±0.015):

| Sampling | estimator | noise-free | S/N 30 | S/N 80 | S/N 200 |
|---|---|---|---|---|---|
| single | 3.4/3.3 only | 0.105 | 0.201 | 0.129 | 0.110 |
| single | + c33, w33 | 0.029 | 0.189 | 0.119 | 0.052 |
| single | Mode 2 (+ W3) | 0.052 | 0.168 | 0.112 | 0.074 |
| single | Mode 3 (+ MIRI) | 0.039 | 0.157 | 0.104 | 0.059 |
| NIRSpec | 3.4/3.3 only | 0.100 | 0.103 | 0.094 | 0.101 |
| NIRSpec | + c33, w33 | 0.041 | 0.056 | 0.045 | 0.042 |
| NIRSpec | Mode 2 | 0.060 | 0.070 | 0.060 | 0.062 |
| NIRSpec | Mode 3 | 0.056 | 0.067 | 0.057 | 0.059 |

r(f̂, E) without noise falls from +0.91 (3.4/3.3 only) to −0.03 (+ c33, w33) at R = 35. The 3.3 µm band shape removes
most of the excitation bias (p95 ÷ 2–4). Gate S2 (p95 < 0.02 at S/N 30) still fails everywhere; at R = 35 and
S/N ≤ 80 the noise dominates.

### Gate S3, v2b

Pooled linear model (shape + 3.4/3.3, as §3), RMSE(η_CH2) / AUC(CH2 vs CH3) per realised f_aliph cell, variant tdep:

| Sampling | S/N | f 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 |
|---|---|---|---|---|---|---|---|
| single | 30 | 0.29/0.64 | 0.30/0.73 | 0.31/0.80 | 0.26/0.85 | 0.28/0.86 | 0.29/0.87 |
| single | 80 | 0.30/0.69 | 0.29/0.89 | 0.27/0.91 | 0.25/0.96 | 0.26/0.99 | 0.27/0.99 |
| single | 200 | 0.28/0.80 | 0.25/0.97 | 0.22/0.99 | 0.21/1.00 | 0.23/1.00 | 0.21/1.00 |
| NIRSpec | 30 | 0.29/0.82 | 0.24/0.98 | 0.20/1.00 | 0.20/0.99 | 0.23/0.99 | 0.23/0.99 |
| NIRSpec | 80 | 0.28/0.90 | 0.25/1.00 | 0.19/1.00 | 0.18/1.00 | 0.22/0.99 | 0.22/1.00 |
| NIRSpec | 200 | 0.28/0.92 | 0.22/0.99 | 0.19/1.00 | 0.18/1.00 | 0.21/0.99 | 0.22/1.00 |

- **NIRSpec:** CH2 vs CH3 AUC ≥ 0.98 from f = 0.10 at every S/N ≥ 30. η RMSE ≤ 0.20 only in the f 0.15–0.20 cells;
  with the population bootstrap (84th percentile) it holds at f = 0.20 for S/N ≥ 80 (0.19) and is borderline at
  f = 0.15 (0.20–0.205); the f 0.25–0.30 cells fail (0.21–0.23). The gate's threshold (every higher cell passes) is
  not met. Version 1 had AUC 0.69–0.73 at f = 0.10 and RMSE ≥ 0.23.
- **SPHEREx R = 35:** AUC ≥ 0.85 from f = 0.10 at S/N 80 (0.89) and 200 (0.97), from f = 0.20 at S/N 30; η RMSE
  ≥ 0.21 everywhere.
- **Rule variants** (`cross_bias_net`, relative to the same model on tdep, S/N 80–200, single / NIRSpec): noda −0.13 /
  −0.17; mai33 +0.07 / −0.05; hb343 +0.02 / −0.05; ch2p15 +0.03 / +0.01; ch2m15 −0.02 / −0.01. Part of the noda shift
  comes from near-zero 3.4 µm signals: without ΔA the tdep wing template leaves little, and 9–11 % of noda rows sit at
  a moment clip bound against 3–4 % for tdep. The ΔA systematic (0.13–0.17) is close to the 0.20 target, larger than
  the −0.10 / +0.14 that motivated skipping the pure-aromatic neutral MLMD; that decision may need revisiting.

### Reframed results (coordinator decision 3)

1. f_aliph: 3.4/3.3 alone carries an excitation bias (p95 ≈ 0.10, r(f̂, E) ≈ +0.9); the 3.3 µm band shape (c33, w33)
   cuts it to p95 0.03–0.05 without noise and at NIRSpec. W3 or MIRI ratios help less than c33 on the PAH-only bands
   used here.
2. CH2 vs CH3, two tiers: classification at SPHEREx R = 35 for bright targets (AUC ≥ 0.85 from f ≈ 0.10 at S/N ≥ 80);
   η_CH2 regression only at NIRSpec, and only at f_aliph 0.15–0.20 (RMSE 0.18–0.20; robust at 0.20, S/N ≥ 80).
3. ΔA is the largest rule systematic for η (0.13–0.17).

## Figures

`make_figures.py` (container C: `python reports/spherex_s1_phase23/make_figures.py <phase2 dir> reports/spherex_s1_phase23/figures`)
writes, next to `results/gate_s3_map.png`:

- `figures/fig_spectra.png`: median spectra of pure-aromatic, pure-CH3 and pure-CH2 populations, native and at R = 35.
- `figures/fig_measure.png`: the Slin extractor on one population at S/N 30 (continuum, wing template, 3.4 µm signal).
- `figures/fig_s2.png`: Gate S2 control f̂ against S/N, against excitation energy, and its spread per variant.
- `figures/fig_root.png`: MLMD 3.3–3.6 µm centroids at R = 35 by carrier and T against the instrument FWHM.
- `figures/fig_s3_scatter.png`: Gate S3 predicted against true η_CH2 (single and NIRSpec at S/N 80, noise-free).
- `figures/fig_variants.png`: variant shifts in η̂ against the tdep model's own bias.

## 6. Version 2 rules (2026-12-14): rerun on `tdep_rules_aliph_v2.csv`

The coordinator (2026-12-14 11:18 KST) asked for three things:
- adopt the two-stage rules `d1/tdep_rules_aliph_v2.csv` (`d1/tdep_rules_aliph_v2.md`), in which q0 ΔA is pinned on
  28 aromatic-neutral MLMD runs (`reports/spherex_s1_arom_neutral/`);
- rerun Phases 2–3 with the v2b extractors;
- add ±25 % ΔA variants.

Everything below is new. Sections 2–5 describe the version 1 rules and are unchanged.

**Run.**
- Code is commit `0907c67`, the driver is `gh200:/var/tmp/jjlee-pah/spherex_s1/phase2_v2/run_v2.sh`, and the outputs
  are in the same directory.
- The commands are those of §2 and §5 with `--aliph-rules d1/tdep_rules_aliph_v2.csv`. The variants are
  `noda, hb343, mai33, ch2p15, ch2m15, da_p25, da_m25`.
- The wing template `template_v2b.json` was rebuilt from the v2 training controls (red wing 0.315 / 0.233 / 0.153 I33
  for single / dither / NIRSpec, against 0.318 / 0.234 / 0.177 on v1).
- Gates: `results_v2rules/`. Figures: `figures_v2rules/` (`make_figures.py <dir> <out> _v2b results_v2rules`).

**`emission.py` changes** (details in `d1/tdep_rules_aliph_v2.md`):
- `da_p25` / `da_m25` multiply all of ΔA, both mean and per-species scatter, by 1.25 / 0.75 for both charges.
- On a two-stage table, the q0 scatter is split across windows by the species' own window means, and DA_SIGMA(q0) is
  10.6 / 10.4 / 15.4 km/mol, from the v2 closure under the same definition as before.

**Checks.**
- The emitted q0 3.4_b closure includes the per-window clip and the seeded scatter (`emission.py` parameter code
  against the fit's closure table). It is 0.92–0.98 at 600–900 K for every q0 carrier. At 300 K it is 1.02 for CH3
  and 0.94 for CH2. Aromatic neutrals at 300 K come out at 1.06 with the clip alone and 1.30 median (mean 1.70) with
  the scatter: about +3 km/mol on an 11 km/mol band, against 2.52 on v1. σ(q0) = 10.6 km/mol is the CH3 definition;
  the aromatic neutrals' own residual s.d. is 1.8. A per-carrier σ is an open choice for the coordinator.
- With the v1 table, the new code reproduces `emission_spherex_v1.h5` bit for bit.
- In the v2 run, every q1 species and the `harm` set are bit-identical to v1 for all shared variants.
- The population design is unchanged: weights, f_aliph, η_CH2, E and N_C are identical. Only the emission-derived
  diagnostics `share112_tdep` (≤ 0.001) and `cation_emission_share_tdep` (≤ 0.003) moved.

### Gate S2, v2 rules

95th percentile of f̂_aliph on the held-out controls, variant tdep. Version 1 rules (§5) are in brackets.

| Sampling | estimator | noise-free | S/N 30 | S/N 80 | S/N 200 |
|---|---|---|---|---|---|
| single | 3.4/3.3 only | 0.112 (0.105) | 0.217 (0.201) | 0.130 (0.129) | 0.117 (0.110) |
| single | + c33, w33 | 0.031 (0.029) | 0.188 (0.188) | 0.112 (0.119) | 0.050 (0.052) |
| single | Mode 2 | 0.060 (0.052) | 0.173 (0.168) | 0.116 (0.112) | 0.075 (0.074) |
| single | Mode 3 | 0.041 (0.039) | 0.174 (0.157) | 0.104 (0.104) | 0.061 (0.059) |
| NIRSpec | 3.4/3.3 only | 0.098 (0.100) | 0.102 (0.103) | 0.096 (0.093) | 0.099 (0.101) |
| NIRSpec | + c33, w33 | 0.045 (0.041) | 0.055 (0.056) | 0.044 (0.045) | 0.046 (0.042) |
| NIRSpec | Mode 3 | 0.052 (0.056) | 0.067 (0.067) | 0.056 (0.057) | 0.053 (0.059) |

- S2 hardly moves (≤ 0.02 in p95). The inverse calibration is refitted on the v2 spectra, so the lower neutral
  aromatic ΔA mostly enters through the calibration offset, not the control spread.
- The excitation bias of 3.4/3.3 alone stays at r(f̂, E) = +0.92. With c33 and w33 it is +0.14 (was −0.03).
- Gate S2 (p95 < 0.02 at S/N 30) still fails.

### Gate S3, v2 rules

Pooled linear model (shape + 3.4/3.3), RMSE(η_CH2) / AUC per realised f_aliph cell (0.05, 0.10, 0.15, 0.20, 0.25,
0.29), variant tdep:

| Sampling | S/N | f 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.29 |
|---|---|---|---|---|---|---|---|
| single | 30 | 0.29/0.63 | 0.30/0.68 | 0.32/0.80 | 0.26/0.82 | 0.28/0.84 | 0.30/0.83 |
| single | 80 | 0.29/0.67 | 0.30/0.87 | 0.29/0.89 | 0.25/0.94 | 0.27/0.96 | 0.27/0.96 |
| single | 200 | 0.28/0.77 | 0.26/0.97 | 0.24/0.99 | 0.22/0.99 | 0.25/0.99 | 0.23/1.00 |
| NIRSpec | 30 | 0.31/0.79 | 0.27/0.95 | 0.21/1.00 | 0.18/1.00 | 0.20/0.98 | 0.20/1.00 |
| NIRSpec | 80 | 0.31/0.90 | 0.26/0.97 | 0.21/1.00 | **0.15/1.00** | **0.17/0.99** | **0.18/1.00** |
| NIRSpec | 200 | 0.31/0.90 | 0.26/0.97 | 0.21/1.00 | **0.15/1.00** | **0.17/0.99** | **0.18/1.00** |

- **A NIRSpec threshold contour now exists, from f_aliph = 0.20 at S/N ≥ 80.**
  - Gate S3 (plan) maps the contour (f_aliph_min, S/N_min) where RMSE ≤ 0.20 and AUC ≥ 0.85; it is not a pass/fail
    gate.
  - On tdep, every cell from f_aliph = 0.20 up has RMSE ≤ 0.20 and AUC ≥ 0.85. This also holds with the 84th-percentile
    population bootstrap (0.16 / 0.19 / 0.19).
  - **It is not robust to +25 % ΔA.** On `da_p25` the point RMSE still holds (0.17 / 0.18 / 0.20), but the bootstrap
    84th percentiles are 0.18 / 0.20 / 0.22, so the robust contour is lost at f 0.25–0.29. On `da_m25` it holds
    (0.15 / 0.19 / 0.19).
  - f = 0.20–0.29 lies above the main population box (f_aliph 0–0.15). These cells exist only in the S3 grid, at
    N_C 40–56.
  - At S/N 30 it holds from f = 0.29 (point estimate only).
  - On the v1 rules no NIRSpec threshold existed, because the f 0.25–0.30 cells were at 0.21–0.23.
  - Fixed-f RMSE at S/N ≥ 80 is 0.08–0.11 at f ≥ 0.20, against 0.10–0.12 on v1.
- **SPHEREx R = 35:** CH2 vs CH3 AUC ≥ 0.85 holds from f 0.10 at S/N 80 (0.87; was 0.89) and S/N 200 (0.97). η RMSE is
  ≥ 0.22 everywhere, so the two-tier reading of §5 stands.

### Rule variants, v2 rules

`cross_bias_net` per cell (f 0.05 … 0.29), S/N 80. S/N 200 is the same within 0.02 except where noted.

| Variant | single | NIRSpec |
|---|---|---|
| da_p25 (ΔA × 1.25) | −0.00 … +0.02 | +0.08, +0.04, +0.03, +0.04, +0.04, +0.04 |
| da_m25 (ΔA × 0.75) | −0.03 … +0.00 | −0.11, −0.07, −0.04, −0.05, −0.04, −0.04 |
| noda (ΔA × 0) | −0.04 … −0.01 (S/N 200: −0.09 at f 0.05) | −0.56, −0.37, −0.20, −0.21, −0.20, −0.20 |
| mai33 | −0.00 … +0.04 (S/N 200: up to +0.08) | −0.02 … +0.05 |
| hb343, ch2p15, ch2m15 | within ±0.03 | within ±0.02 |

- **±25 % ΔA, the 1σ now that both charges' zero points are MLMD-pinned, shifts η̂ by ≤ 0.05 at f ≥ 0.15** (≤ 0.08 /
  0.11 at f 0.05) at NIRSpec and by ≤ 0.03 at R = 35. ΔA is no longer the dominant rule systematic at its realistic
  size. The η RMSE target is 0.20.
- **`noda` is an extreme ablation, and on v2 it is larger at NIRSpec (−0.20 to −0.56, was −0.17 to +0.07).** A
  likely mechanism (not tested separately; `da_m25` × 4 ≈ `noda`, so the response is roughly linear in ΔA):
  - v2 puts 60–75 % of the neutral ΔA in P3 (2940–2990 cm⁻¹, 3.34–3.40 µm), at the CH3 asymmetric stretch, where
    NIRSpec resolves it.
  - Removing it shifts the median λ̄34 at NIRSpec by +0.031 µm (v1: +0.013 µm), and 17 % of `noda` rows sit at a
    moment clip bound (tdep: 4 %).
  - The tdep-trained NIRSpec model reads λ̄34 and has never seen spectra without ΔA.
  - At R = 35 the effect is ≤ 0.09.
- Per-cell values: `results_v2rules/gate_s3.tsv`, `variant_shift_net.tsv` (the largest net |shift| over cells).

### Reframed results, v2 rules

1. **f_aliph:** unchanged from §5. 3.4/3.3 alone has p95 ≈ 0.10–0.13 and r(f̂, E) ≈ +0.9. c33 and w33 bring it to
   0.03–0.05 without noise and at NIRSpec. Gate S2 fails.
2. **CH2 vs CH3:**
   - classification at SPHEREx R = 35, AUC ≥ 0.85 from f ≈ 0.10 at S/N ≥ 80;
   - η_CH2 regression at NIRSpec now has a Gate S3 contour from f_aliph = 0.20 at S/N ≥ 80 (RMSE 0.15–0.18 on tdep,
     bootstrap-robust). It holds at the point level under ±25 % ΔA but is not bootstrap-robust under +25 %.
3. **ΔA:** at its MLMD-pinned ±25 %, ΔA moves η̂ by ≤ 0.05 at f ≥ 0.15. Removing it entirely biases NIRSpec by −0.2,
   so the rules must keep ΔA.

Package for z2mini Phases 4–5: `spherex_s1_phase23_v2-2026-12-14.tgz` (manifest `data/manifests/spherex_s1_phase23_v2.yaml`).
