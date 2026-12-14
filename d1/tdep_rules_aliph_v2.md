# Carrier-split C–H stretch temperature rules, version 2 (2026-12-14)

Version 2 differs from version 1 (`d1/tdep_rules_aliph_v1.md`) only in the neutral (q0) rows. It follows the
coordinator's prescription of 2026-12-14 11:18 KST (shared notes, `pah_coordinator` note: "two-stage aromatic
pinning"). Version 1 is unchanged and stays as provenance.

| | |
|---|---|
| Fit script | `d1/aliph_rules_fit.py <out> --iter 6 --arom-neutral <neutral_arom_mlmd_v1> --two-stage`, gh200, container C |
| Tables | `d1/tdep_rules_aliph_v2.csv`, `d1/perline_widths_aliph_v2.csv` (L = 16 ps) |
| L = 5.1 ps run | `reports/spherex_s1_arom_neutral/results/tdep_rules_aliph_v2_L5.csv` |
| Closure, log | `reports/spherex_s1_arom_neutral/results/rules_v2_closure_L16.tsv`, `rules_v2_summary_{L16,L5}.txt` |
| New input | 28 pure-aromatic neutrals, MACE v8 + polar_v7 (`arom_neutral_mlmd_v1-2026-12-14.tgz`) |

## Why

Version 1 had no aromatic neutral, so its q0 ΔA intercept was unconstrained (±28–52 km/mol). The q0 window shape φ
was also borrowed from the D1 aromatic cations. Measured against the 28 aromatic neutrals, version 1:
- overpredicts the aromatic 3.4_b window by ×2.52 / 1.27 / 1.10 at 300 / 600 / 900 K;
- puts 26–51 % of ΔA in P3 (2940–2990 cm⁻¹), where the neutrals carry 60–75 %.

(`reports/spherex_s1_arom_neutral/README.md`)

## What changed (q0 only)

- **Step B1:** dA_P(0, T) = d0_P + d1_P·N_C for each window P1, P2, P3. It is a Huber fit on the 28 aromatic neutrals
  alone, of the MLMD window integral minus each species' fitted 3.3_arom model.
  - `dA_3.4` is the sum of the three windows.
  - There is no φ, so no 0/0 at 300 K, where the aromatic residual is about 0.
- **Step B2:** dA_P is held fixed while (g_CH3_hi, g_CH3_lo) and (g_CH2_hi, g_CH2_lo) are fitted over the q0
  aliphatic species. It is a Huber fit on the rows 3.4, P1, P2 and P3, weighted 2.0, 0.5, 1.0 and 1.0.
  - The sub-band shapes (step c) are then refitted with the new dA, iterated as in version 1.
- **q1 rows are byte-identical to version 1.** The fit without `--two-stage` still reproduces
  `tdep_rules_aliph_v1.csv` byte for byte.
- **No q0 aromatic 3.3_arom row.** `slice/emission.py` gives neutral aromatic species the mean of the q0 CH3 and CH2
  3.3_arom rules, and the closure does the same. The fitted aromatic values (−5.75 cm⁻¹/100 K; scale300 1.02;
  strength −0.019 per 100 K) are in the summary log as a diagnostic and are close to that mean.

q0 ΔA (km/mol, N_C in carbon atoms):

| T | dA_3.4 | P1 / P2 / P3 at N_C = 50 | version 1 dA_3.4 |
|---|---|---|---|
| 300 K | +1.8 − 0.033·N_C | 1.1 / 0.2 / −1.0 | 7.6 + 0.193·N_C |
| 600 K | −5.1 + 0.587·N_C | 2.0 / 4.0 / 18.2 | 8.8 + 0.758·N_C |
| 900 K | +8.6 + 1.477·N_C | 6.5 / 25.8 / 50.1 | −10.5 + 2.316·N_C |

The B1 coefficients equal the coordinator's test values. L = 5.1 ps gives +2.3 − 0.040·N_C, −4.7 + 0.583·N_C and
+9.1 + 1.488·N_C.

q0 class strengths g at 300 / 600 / 900 K (± s.e.):

| Sub-band | Version 2 | Version 1 |
|---|---|---|
| CH3_hi | 1.24±0.51 / 1.11±0.80 / 0.20±0.89 | 1.06 / 1.52 / 0.77 |
| CH3_lo | 1.20±0.26 / 1.36±0.47 / 1.45±0.51 | 1.06 / 0.90 / 0.84 |
| CH2_hi | 1.17±0.08 / 1.33±0.17 / 1.58±0.18 | 1.10 / 1.31 / 1.30 |
| CH2_lo | 0.91±0.02 / 1.18±0.05 / 1.06±0.06 | 0.88 / 1.05 / 1.07 |

- Moving the 600–900 K P3 excess out of ΔA increases the CH3 lines' share of that window. The q0 CH3 per-line FWHM at
  300 K grows from 55 to 74 cm⁻¹ (`perline_widths_aliph_v2.csv`).
- CH3_hi stays poorly determined (s.e. 0.5–0.9). Quote 3.4_b window totals, not the individual sub-band g values.

## Closure

Rules forward-evaluated on every species' sticks plus ΔA, divided by the MLMD. Medians over species, L = 16 ps:

| q0 carrier | 3.4_b, 300 / 600 / 900 K | 3.3_b | version 1 3.4_b |
|---|---|---|---|
| aromatic (28) | 0.97 / 0.89 / 0.98 | 0.97 / 0.96 / 0.99 | 2.52 / 1.27 / 1.10 |
| CH3 (47) | 0.97 / 0.95 / 0.97 | 0.98 / 1.01 / 1.04 | 1.08 / 1.09 / 1.09 |
| CH2 (53) | 0.92 / 0.97 / 0.98 | 1.00 / 0.98 / 1.01 | 0.96 / 1.00 / 1.00 |

The coordinator's figures were 1.03 / 0.91 / 0.98 (aromatic), 0.97 / 0.96 / 1.03 (CH3) and 0.92 / 0.98 / 0.98
(CH2). The aromatic 300 K value differs (0.97 against 1.03) because this closure gives the aromatic neutrals the
CH3/CH2-mean 3.3_arom rule that `emission.py` uses. The 300 K aromatic 3.4_b is only about 11 km/mol, so these ratios
are of small numbers. CH3 at 900 K (0.97 here, 1.03 there) and CH2 at 600 K (0.97 / 0.98) also differ; the cause is
not known (iteration count or closure details of the coordinator's test). Nothing was tuned to match.

Sub-windows that remain off:
- CH3 P1: 0.70 / 0.75 at 600 / 900 K;
- CH3 P3: 1.09–1.11 at 600–900 K.

## Use in `slice/emission.py`

`emission.py` detects a two-stage table from its `dA_3.4` note.
- **Scatter split.** On such a table, the q0 per-species ΔA scatter is split across windows by the species' own
  clipped window means, max(dA_P, 0) / Σ. Where that sum is under 0.5 km/mol, the split follows window widths. The
  reason is that d1_P / d1_3.4 is not a shape here: d1_3.4 = −0.033 at 300 K.
- **Scatter size.** σ is the robust s.d. of the 3.4_b residual in this table's closure, with the same definition as
  version 1 (q0: CH3 neutrals): 10.6 / 10.4 / 15.4 km/mol, against version 1's 9.9 / 11.7 / 25.1. q1 is unchanged.
  On the aromatic neutrals the v2 residual s.d. is 1.8 / 6.5 / 10.9 km/mol.
- **Clipping.** The q0 300 K P3 mean is negative for N_C > 31 and is clipped at 0, as every window is. This adds
  up to 5 km/mol at 300 K (N_C = 120), where the 3.4 band is at its weakest.
- **As emitted** (clip and scatter included): q0 3.4_b closure 0.92–0.98 at 600–900 K for every carrier. At 300 K:
  CH3 1.02, CH2 0.94, aromatic 1.06 with the clip and 1.30 median (mean 1.70) with the scatter, about +3 km/mol on an
  11 km/mol band. σ(q0) uses the CH3 definition (10.6), while the aromatic neutrals' own residual s.d. is 1.8; a
  per-carrier σ is an open choice.
- **Unchanged.** q1 species and version 1 tables are emitted exactly as before (checked bit for bit on 12 species
  against `emission_spherex_v1.h5`).
