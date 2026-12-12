# Carrier-split C–H stretch temperature rules, version 1 (2026-12-12)

SPHEREx Stage 1 Phase 1, Step 3 (`SPHEREX_STAGE1_PLAN.md`). These are the coordinator's item 3 of 2026-12-12 16:37,
with the resolutions of 21:45 in the shared notes:
- (A) sub-band, in-window strengths, not s on all sp3-tagged sticks;
- (B) close the 3.3 µm window by fitting `3.3_arom` on the MACE v8 MLMD, with W and ΔA recomputed self-consistently.

| | |
|---|---|
| Fit script | `d1/aliph_rules_fit.py`, run on gh200 in container C with `--iter 6` |
| Tables | `d1/tdep_rules_aliph_v1.csv` and `d1/perline_widths_aliph_v1.csv` (L = 16 ps) |
| Sensitivity run | `reports/spherex_s1_phase1/results/tdep_rules_aliph_v1_L5.csv` (L = 5.1 ps) |
| Closure and per-species tables | `reports/spherex_s1_phase1/results/rules_aliph_*` |

## Samples

| Charge | Species | Spectra | Sticks |
|---|---|---|---|
| q0 | 100 of the 104 v8 neutrals: 47 CH3, 53 CH2 (incl. CH2+CH) | v8 + polar_v7 | v8 modes, polar_v7 intensities |
| q1 | 85 S1 cations: 39 CH3, 46 CH2 (incl. PAHdb CH2/CH) | hyb; v2 mirror rerun where present | B3LYP/6-31G* gap-fill |
| q1 | 99 D1 aromatic cations | polar_v7 | PAHdb v4.00 |

- Frequencies of the v8 and DFT sticks are scaled by 0.9578. PAHdb sticks are used as stored.
- Excluded:
  - the 3 neutral species carrying both CH2 and CH3;
  - C20H16_347 (4 conformers);
  - C94H26_v4u9427 (PAHdb CPHF pole).
- Perhydro C24H24_357 has no aromatic C–H, so it enters only the CH2 sub-band rules.

## Forward model

The forward model is `slice/emission.py`'s line treatment. Every 0 K stick is routed to a rule band by its frequency
and its species' carrier class. `emission.py` has no eigenvectors for PAHdb sticks, so there is no sp3 tagging.

| Carrier | 3.3_arom | hi | lo |
|---|---|---|---|
| arom | all C–H stretch sticks | – | – |
| CH3 | f ≥ 3025 | CH3_hi: 2940 ≤ f < 3025 | CH3_lo: f < 2940 |
| CH2 (CH2, CH2+CH, PAHdb cation CH2/CH) | f ≥ 3025 | CH2_hi: 2900 ≤ f < 3025 | CH2_lo: f < 2900 |

- **The FA = 3025 cm⁻¹ boundary** sits on the ×0.9578 scale. No aromatic stick of the 39 methyl species lies below it.
  Between 2995 and 3025 lie 6–52% of their sp3-tagged CH3 intensity, which the MLMD keeps in the 3.3 window.
  - With FA = 2995, those sticks took the 3.3_arom rule, and the methyl-cation window 2940–2990 closed at 1.25–1.44.
  - Another stick set (e.g. PAHdb scaling) needs its own FA.
- **Each line** is a Lorentzian, `I g_b(T) L(f + pos300_b + position_b·dTe, FWHM_b(T))`, with dTe = (T − 300)/100.
  It is an absorption profile, with no Planck factor.
- **Baseline:** MLMD and model are both baseline-subtracted with the line through the medians of 2620–2700 and
  3230–3310 cm⁻¹, as `aliph_band_integrals.py` does.
- **Residual background ΔA:** added as flat densities in P1 2750–2850, P2 2850–2940 and P3 2940–2990.
  - ΔA_P = (d0 + d1·N_C)·φ_P(T).
  - φ is the window shape measured on the D1 aromatic cations.
  - The neutrals use the same φ, since there is no aromatic-only neutral in the sample.

## Fit

Iterated six times; it converges by pass 4–5.

- **(a) 3.3_arom, per species:** Lorentzian shift and FWHM are fitted by least squares on 2995–3200, with the aliphatic
  part fixed. g is the factor that closes the 3.3_b integral exactly.
- **(b) Sub-band strengths, per charge and T:** one robust (Huber) fit over species and the windows P1–P3,
  `y_P − F_arom,P = (d0 + d1 N_C) φ_P + Σ_b g_b F_b,P`.
  - The fit gives the in-window sub-band strengths g_b and the ΔA terms d0, d1.
  - The D1 cations (F_b = 0) pin ΔA for q1.
- **(c) Sub-band shapes, per aliphatic species:** hi and lo shifts and one common aliphatic FWHM, by least squares on
  2750–2990 of MLMD − arom model − ΔA.

**From per-species values to rules:** the tdep_rules_v1 statistics.
- Per species, take the slope against the replica-mean T_nve.
- Then fit OLS in x = log10(Nc/50) over species, giving the value at Nc = 50, the per-decade term, the s.e. and the
  scatter.
- A size term is used only where it exceeds 2 s.e., as `emission.py` does.

## Tables

**`tdep_rules_aliph_v1.csv`** extends the `tdep_rules_v1_clean.csv` columns with:
- `charge` and `carrier`;
- `v300/v600/v900` and `T600/T900` (mean T_nve) for tabulated quantities.

Quantities per (charge, carrier, band):

| Quantity | Unit | Meaning |
|---|---|---|
| `position` | cm⁻¹ per 100 K | shift from the 300 K position |
| `pos300` | cm⁻¹ | MLMD − stick offset at 300 K. Applied in the closure. Stick-set specific: v8 sticks for q0, DFT for S1 q1, PAHdb for D1. `emission.py` currently puts sticks at their 0 K positions. |
| `width300`, `width` | cm⁻¹, cm⁻¹ per 100 K | per-line Lorentzian FWHM at 300 K and its growth; also in `perline_widths_aliph_v1.csv` |
| `scale300` | – | g at 300 K. MLMD over sticks; for the sub-bands, the in-window s_win. |
| `strength` | fraction of 300 K per 100 K | Slope. For the sub-bands, g/g(300) is also tabulated in v600/v900, and those values should be used because g is not linear in T. |
| `dA_3.4` d0, d1 | km/mol, km/mol per C | at 300/600/900 K |
| `dA_P1..3` d0, d1 | as above | `dA_3.4` split by φ |

**Main values (L = 16 ps, at Nc = 50):**

| q | carrier | band | position /100 K | width300 → +/100 K | scale300 | g(T)/g(300): 600 / 900 K |
|---|---|---|---|---|---|---|
| 0 | CH3 | 3.3_arom | −6.07 | 14.4 → +4.8 | 0.98 | slope −0.001/100 K |
| 0 | CH2 | 3.3_arom | −5.65 | 13.8 → +4.1 | 1.01 | slope −0.036/100 K |
| 1 | arom | 3.3_arom | −6.46 | 19.3 → +3.7 | 1.18 | slope −0.022/100 K |
| 1 | CH3 | 3.3_arom | −6.60 | 16.7 → +4.7 | 1.10 | slope +0.013/100 K |
| 1 | CH2 | 3.3_arom | −6.21 | 15.1 → +4.9 | 1.08 | slope −0.014/100 K |
| 0 | CH3 | CH3_hi / CH3_lo | −0.1 / −6.8 | 55.2 → +1.3 | 1.06 / 1.06 | 1.44, 0.72 / 0.84, 0.79 |
| 0 | CH2 | CH2_hi / CH2_lo | −6.3 / −3.6 | 18.5 → +8.7 / 19.2 → +8.6 | 1.10 / 0.88 | 1.19, 1.18 / 1.20, 1.22 |
| 1 | CH3 | CH3_hi / CH3_lo | −3.5 / −11.4 | 51.8 → +3.6 | 0.79 / 0.90 | 0.65, 0.23 / 1.33, 1.06 |
| 1 | CH2 | CH2_hi / CH2_lo | −2.9 / −4.7 | 24.0 → +9.9 / 27.0 → +8.3 | 1.06 / 0.82 | 0.99, 1.41 / 0.95, 0.92 |

**ΔA, d0 + d1·N_C in km/mol over 2750–2990, at 300 / 600 / 900 K:**
- q0: 7.6 + 0.19 N_C, 8.8 + 0.76 N_C, −10.5 + 2.32 N_C
- q1: −2.8 + 0.32 N_C, −6.8 + 0.53 N_C, −16.0 + 1.02 N_C

**φ (D1, P1/P2/P3):** 300 K 0.58/0.38/0.04; 600 K 0.51/0.23/0.26; 900 K 0.25/0.24/0.51.

**3.3_arom compared with the older tables:**
- Position is −5.6 to −6.6 cm⁻¹ per 100 K, against −9.15 for Mai's model in `tdep_rules_v1_clean.csv` and −6.80 in
  `tdep_rules_cation_v1.csv`.
- Strength loss is small: −3.6 to +1.3 % per 100 K, against −4.3 % for Mai's model.

## Closure

The rules (size terms where > 2 s.e.) plus ΔA are forward-evaluated on every species' sticks and compared with the
MLMD. Numbers are median forward/MLMD ratios.

| q | carrier | T (K) | 3.3_b | 3.4_b | 3.4/3.3 |
|---|---|---|---|---|---|
| 0 | CH2 | 300/600/900 | 1.01/0.99/1.01 | 0.96/1.00/1.00 | 0.93/0.99/0.97 |
| 0 | CH3 | 300/600/900 | 0.98/1.01/1.03 | 1.08/1.09/1.09 | 1.10/1.06/1.03 |
| 1 | CH2 | 300/600/900 | 1.01/0.95/1.01 | 0.91/0.88/0.94 | 0.90/0.89/0.92 |
| 1 | CH3 | 300/600/900 | 0.99/1.00/1.01 | 1.00/1.08/1.03 | 1.02/1.08/0.99 |
| 1 | arom | 300/600/900 | 1.02/1.01/1.03 | 1.07/1.02/1.06 | 1.03/1.02/1.06 |

- **Against the old tables at 900 K,** 3.3_b was 0.46 (neutral) and 0.97 (cation) with `tdep_rules_v1_clean` and
  `tdep_rules_cation_v1`. It is now 0.95–1.03 in every cell.
- **3.4_b closes within ±12%.** The remaining offsets are systematic by carrier: neutral CH3 +8–9%, CH2 cations −6 to
  −12%. With per-species parameters instead of rules, 3.4_b closes at 0.91–1.09, so rule averaging is not the main
  cause. The shared ΔA (one per charge) and the one-Lorentzian-per-sub-band shapes are the likely limits.
- **Sub-band windows scatter more** (P1 0.70–1.58).
  - The red P1 window of CH2 cations at 900 K is 0.70.
  - The 300 K P1 of neutral CH3 is 1.58, on a small absolute flux.
  - This matters for the Phase 3 red-wing asymmetry. Check it there against the MLMD spectra directly.
- **L5 against L16:** the same closure within 0.04 in 3.3_b, 3.4_b and 3.4/3.3. The rules agree, except the CH3_hi
  strength at 900 K, which is poorly constrained either way: q1 g/g(300) 0.23 against 0.02, se 0.25.

## Caveats and what Phase 2 must do

- **`emission.py` does not read these tables yet.** Phase 2 Step 1 needs:
  - routing by carrier (species-table column) and FA;
  - tabulated sub-band strengths;
  - pos300;
  - ΔA as flat densities scaled by the Planck factor like the pedestal.
- **Neutral rules are in polar_v7 space on v8 sticks** (coordinator decision 3: polar_v7-space s × DFT sticks).
  - The neutral `pos300` and `scale300` are relative to the v8 sticks.
  - Applied to DFT sticks, they inherit the v8 − DFT frequency and intensity differences.
  - The ±15% CH2/CH3 scale variant (Phase 2/3) covers the intensity part. The position part is not checked yet.
- **Variants for Phase 2/3, not made here:**
  - `--alt-33-mai`, the Mai 3.3 µm rule;
  - the ±15% neutral CH2/CH3 scale.
- **Pedestal:** `emission.py --ped-ext R` (item 5) extends the pedestal linearly between the anchor centres. The local
  baseline removes it, so these ΔA values stay valid with it on.
