# SPHEREx Stage 1 Phase 1: hyb cation MLMD of the 86 gap-fill cations, neutral MLMD of 104 species, and the 3.4 µm decomposition

Branch `feat-spherex-aliph`, gh200, 2026-12-07..10 (cations, §1–5) and 2026-12-10..12 (neutrals, §6–8). This follows `reports/spherex_s1_polar_topup/README.md` §6–7, which
set up the hyb dipole and the DFT polar tensors. It also answers the coordinator review of 2026-12-07 21:27 in the
shared notes, item 2: separate the aromatic-core background in the 3.4 µm window from the per-aliphatic-H term.

## Code and data

| Step | Code | Output (gh200 `/var/tmp/jjlee-pah/spherex_s1/`) |
|---|---|---|
| MLMD + hyb dipole | `d1/cation_hyb_mlmd.sh`, `d1/apt_hyb_post.py`, `d1/apt_dipole.py` | `cation_mlmd_v1/hyb/` (86 cations), `cation_mlmd_v2/hyb/` (27 chiral cations, `--mirror`) |
| Per-replica QA | `d1/cation_hyb_qa.py` | `results/qa_v1.tsv`, `results/qa_v2.tsv` |
| Spectra (Rule B1) | `d1/cation_hyb_spec.py` → `d1/cation_spec_export.py` | `cation_mlmd_v{1,2}/spec/{hyb,polar}_{L16,L5}/` |
| Band integrals | `d1/aliph_band_integrals.py` | `results/bands_v{1,2}_s1_*.tsv`, `results/d1_polar_*.tsv` |
| 3.4 µm decomposition | `d1/aliph_3p4_decomp.py` | `results/{a_arom,ladder_*,per_species_*,summary}_*` |
| Neutral species, MLMD | `d1/neutral_aliph_inputs.py`, `d1/neutral_aliph_mlmd.sh` + `d1/neutral_aliph_worker.sh` (gh200), `d1/runpod/` (RunPod) | `neutral_mlmd_v1/` → `results/neutral_species.tsv` |
| Neutral QA, spectra, bands | `d1/cation_hyb_qa.py`, `d1/cation_hyb_spec.py`, `d1/aliph_band_integrals.py` | `results/qa_neutral_v1.tsv`, `results/bands_neutral_polar_{L16,L5}.tsv` |
| Neutral 3.4 µm decomposition | `d1/aliph_3p4_decomp_neutral.py` | `results/neutral_{sticks,ladder_*,a_model_*,per_species_*,summary_*}` |
| Example figure | `d1/plot_neutral_decomp_example.py` | `figures/neutral_decomp_example.png` |

The polar tensors are archived as `aliph_cation_apt_v1-2026-12-10b.tgz` (`data/manifests/aliph_cation_apt_v1.yaml`).
The MLMD runs and spectra are working copies on gh200 NVMe and are not archived yet. `cation_mlmd_v2/raw/` holds the
raw 2 fs runs of the 27-cation rerun and is kept by user decision (2026-12-10).

## 1. MLMD

- **Setup:** MACE v8 forces and polar_v7 dipoles. Each cation starts from its B3LYP minimum and runs at 300, 600 and
  900 K, 8 replicas each, with 2 ps NVT followed by 64 ps NVE. The dipole is written every 2 fs. After the hyb
  correction is applied, the frames are thinned to every 10 fs.
- **hyb dipole:** µ = µ_polar_v7 + (APT_DFT − APT_polar)·u. Here u is the displacement from the minimum, taken after
  a mass-weighted Kabsch fit and relabelling of the methyl H.
- **v1** (2026-12-07..09): all 86 cations, 2,064 runs.
- **v2** (2026-12-09..10): the 27 chiral superhydrogenated cations were rerun with `--mirror` (648 runs; see §2). The
  rows for these 27 cations come from v2 and replace v1.

**QA:**
- **Intact replicas:** 2,060 of 2,064 in v1 and 646 of 648 in v2. Every broken replica ran at 900 K. Following Rule
  B1, they are dropped.
- **Energy drift:** NVE drift is at most 0.07 meV/atom.
- **C96H28_189_cat:** rms(hyb − polar) is 0.74 e·Å. This comes from flexing of the flake, not from a conformer flip.

## 2. The CH2 pucker flip and the mirror-aware correction

The 27 cations are 13 H2 cores, 13 H2t cores and C20H16_347_cat. In each of them the dihydro ring has a pucker, and
the minimum is chiral.

**What happens during the MLMD:**
- The pucker flips to the mirror-image minimum.
- H2 cations spend 16, 47 and 49% of their frames flipped at 300, 600 and 900 K.
- H2t cations spend at most 1% of their frames flipped.
- In a flipped frame, u measured from the one minimum is about 2 Å on the CH2 H atoms, so the hyb correction is
  wrong there.
- The S1a DFT runs (8 ps) never flipped, so the S1a validation did not test this case.

**Fix (`apt_dipole.apt_dmu_mirror`):**
- Each frame is also fitted to the mirror minimum, whose APT is M·APT·M, with the CH2 H atoms swapped.
- The two linear predictions are blended smoothly according to the fit residuals.
- A hard switch would add a ~0.3 e·Å step at every barrier crossing. A train of such steps becomes a flat pedestal
  under the 3.4 µm window.

**Checks:**
- **Unflipped frames:** the result equals the old correction to 1e-14.
- **Reflected trajectory:** the dipole correction is reflected exactly.
- **H2t, which barely flips:** v1 and v2 (independent trajectories, 5.1 ps window) agree. The ratio is 1.00 in the
  background-only window, 0.99 at 3.4_b, 1.01 at 3.3_b and 1.01 at CH2_lo_b. The z rms is 0.6–1.1.
- **H2, where the fix matters:** the background-only window and 3.3_b are unchanged. 3.4_b rises by 5, 18 and 14% at
  300, 600 and 900 K (v1 under-predicted it).
- **Blending without a flip:** in large flakes at 600/900 K, 5–35% of frames have a blend weight between 0.1 and 0.9
  without flipping. The blend width is set relative to a residual dominated by flake flexing. The H2t comparison
  shows this does not affect the bands.

**C20H16_347_cat** has two dihydro rings and four conformers, so it stays out of the CH2 rules. It could come back if
a DFT APT of its diastereomer is computed.

## 3. Spectra and the hyb vs polar_v7 comparison

- **Spectra:** Rule B1 `ir_sigma` (qm = 3, per-replica T_nve). L = 16 ps is primary; 5.1 ps is shown alongside.
- **Band integrals:** a local linear continuum is subtracted first. It is anchored on the medians of 2620–2700 and
  3230–3310 cm⁻¹ on the scaled axis.

**Reproduction of the coordinator's numbers:**
- C90H24_6503_M4 at 900 K agrees to a uniform 4.2%. That equals mean(900/T_nve): the coordinator used the nominal
  temperature, and Rule B1 uses each replica's T_nve.
- Raw D1 integrals agree to better than 1%.

**hyb against polar_v7 on the same trajectories (v1, 59 cations):**
- The background-only window (2000–2600 cm⁻¹) has a ratio of 1.03–1.05, so the non-fundamental continuum transfers.
- 3.3_b has a ratio of 0.93–0.98.

## 4. The 3.4 µm window: I_3.4,b = A_arom + s · I_harm,3.4 (+ B · N_H,aliph)

`d1/aliph_3p4_decomp.py`:
- **I_harm,3.4** is the 0 K stick sum in 2750–2990 cm⁻¹. For the S1 cations it comes from the Gate S0 B3LYP results,
  with frequencies × 0.9578. For D1 it comes from PAHdb v4.00 as stored.
- **A_arom** is fitted on the 100 D1 aromatic cations (polar_v7) with a robust Huber fit.
- **Methyl series:** M1, M2 and M4 of each core are fitted with one intercept per core and a common slope.

Numbers below are hyb at L = 16 ps. The 5.1 ps results are within a few percent (`results/summary_L5.txt`).

**(a) A_arom(N_C, T) on D1:**
- Fit a + b·N_C:
  - 300 K: −8.0 + 0.50·N_C
  - 600 K: −24.1 + 1.09·N_C
  - 900 K: −51.1 + 2.11·N_C km/mol
- **Scatter between species:** the robust σ is 11, 14 and 23 km/mol at 300, 600 and 900 K, with 5–7 outliers above
  3σ. This is far above the replica standard errors (2–6 km/mol), so A_arom is not a function of N_C alone.
- Adding the 0 K 3.3 µm stick sum does not reduce the scatter.
- **Cause of the negative values:** the most negative species (C34H20_v4u821, C26H16_v4u815, C36H18_v4u3995,
  C30H18_v4u4007) have negative 3.4_b at 300–900 K. In the one inspected (C34H20_v4u821), a band at ~2657 cm⁻¹ sits
  inside the low anchor window and lifts the baseline.
- **Consequence:** A_arom should enter Phase 2 as a + b·N_C with this σ as a per-species random term, not as a
  deterministic value.

**(b) The methyl series: the per-H term is the harmonic fundamental:**
- Above the harmonic sticks, the slope per methyl H is B_CH3 = 0.0 ± 0.5, 0.3 ± 0.5 and −1.1 ± 0.7 km/mol at 300,
  600 and 900 K.
- The total increment per methyl H is about 7–8 km/mol at every temperature. The DFT harmonic fundamental alone gives
  6.5 per H (median).
- As a multiplicative factor on the fundamentals: s_CH3 = 0.99, 1.06 and 0.85 (median).
- So within these windows and baseline, the methyl cations carry **no per-aliphatic-H non-fundamental term**. The
  non-fundamental 3.4 µm intensity is the aromatic-core background.

**(c) Transfer of A from D1 to S1 at 3.4 µm itself:**
- The methyl-series intercepts A_core (hyb) minus the D1 model at the same N_C have medians +2.1, +0.2 and +6.7 km/mol
  at 300, 600 and 900 K.
- The ranges, −23..+9, −29..+16 and −37..+36, are within the D1 scatter.
- polar_v7 on the same S1 trajectories gives −6.6, +3.3 and +17.8. At 900 K, polar_v7 also gives B_CH3 = −3.2: its
  known cation errors.
- **D1's polar_v7 spectra therefore calibrate A_arom for hyb cations within the D1 scatter.**

**(d) Other carriers:** A is taken from the core's methyl-series intercept, or from the D1 model for the PAHdb `cat`
cations.

| Carrier | s at 300 / 600 / 900 K | B per H at 300 / 600 / 900 K |
|---|---|---|
| H2 (2 CH2) | 0.91 / 0.83 / 0.85 | −1.4 / −3.6 / −3.4 km/mol |
| H2t (CH2 + CH) | 0.65 / 0.67 / 0.81, wide spread | — |
| Planar CH2 in a five-membered ring (`cat_CH2`, 17 rows per T) | not meaningful | median +5.6 / +4.9 / +8.6 km/mol, p10–p90 −8..+73 |

- **H2:** the CH2 fundamentals carry slightly less than their harmonic strength inside the window. No positive
  non-fundamental term appears.
- **cat_CH2:** these have near-zero DFT sticks (median 2.6 km/mol per H), so s is meaningless here, as §6 of the
  polar-topup report warned. The per-H value is limited by the A scatter (σ/2 H ≈ 6–12 km/mol).
- **cat_CH** (3 species) is not determined.

**Not done, and why:**
- The aromatic parents of the 13 cores are not among the D1 or S1 cations. The coordinator's "H2 against aromatic
  parent" difference therefore cannot be formed from existing runs. Running the 13 parent cations (13 × 24 MLMD runs,
  about 12 h on gh200) would give A_core directly.
- H2 − H2t is not a per-H difference: the two differ in carrier type and in aromatic H count.

## 5. Consequences for the Phase 1 rules and Phase 2

1. Model the cation 3.4 µm window as the DFT fundamentals times a near-unit factor s(T, carrier), plus A_arom(N_C, T).
   A_arom goes on every cation, including those with f_aliph = 0 (coordinator item 3).
2. An additive per-aliphatic-H non-fundamental term is not supported for methyl and dihydro cations. §6 of the
   polar-topup report proposed one; this is a change from that proposal.
3. Give A_arom's species scatter (σ ≈ 11–23 km/mol) to Phase 2 as a random term. It is comparable to the fundamentals
   of 2–3 methyl H or one CH2, so it sets the floor of the f_aliph false positives that Gate S2 should test.
4. The rule tables (`tdep_rules_aliph_v1.csv`: CH3_hi/lo and CH2_hi/lo shifts, strengths, widths) wait for the neutral
   Phase 1 MLMD.

## 6. Neutral MLMD (2026-12-10..11)

- **Species** (`results/neutral_species.tsv`): the 104 spin-ok neutrals of Gate S0. 65 are gap-fill species
  (39 methyl; 26 superhydrogenated, 13 H2 and 13 H2t) and 39 come from PAHdb (8 methyl, 31 superhydrogenated).
- **Setup:** as the cations (§1), but with the plain polar_v7 dipole (Gate S1a), MACE v8 head q0, 300/600/900 K ×
  8 replicas, 2 ps NVT + 64 ps NVE. Dipole, positions and velocities are kept every 2 fs, so a hyb correction stays
  possible if neutral DFT polar tensors are computed later. Each species also has its v8 harmonic reference (`ref/`).
- **Where:** gh200 (both GPUs) and 6 RunPod L40S pods (`d1/runpod/`, about $115–120). Pod outputs were copied back
  with sha256 checks (`neutral_mlmd_v1/pod_sums/`).
- **Incidents:**
  - A controller bug (now fixed in `d1/runpod/runpod_ctl.sh`) deleted pods while species ran; 13 species were lost
    and rerun on gh200.
  - Pod p4 had uncorrectable GPU ECC errors from about 2026-12-10 13:24 UTC. Its 4 failed and 2 suspect species
    were rerun on gh200 (the suspect outputs are kept in `neutral_mlmd_v1/quarantine_ecc_p4/`). Its 3 earlier species
    are kept: their refs recomputed on gh200 are identical (`neutral_mlmd_v1/ecc_check/`).
- **QA** (`results/qa_neutral_v1.tsv`): 2,493 of 2,496 replicas intact. The 3 broken ones are all at 900 K
  (C24H16_379 r6, C59H20_95 r3, C78H22_6581_H2t r7) and are dropped (Rule B1). |NVE drift| ≤ 0.11 meV/atom;
  mean T_nve 294 / 591 / 887 K.
- **Bands** (`results/bands_neutral_polar_{L16,L5}.tsv`, same windows and baseline as §3–4). Median baseline-subtracted
  integrals, km/mol, L16:

| Class | 3.4_b at 300 / 600 / 900 K | 3.3_b at 300 / 600 / 900 K |
|---|---|---|
| methyl | 130 / 199 / 298 | 458 / 409 / 300 |
| superhydrogenated | 197 / 271 / 370 | 487 / 410 / 289 |

  3.4_b rises about 2.3× from 300 to 900 K while 3.3_b falls. L5 medians are within about 1% of L16.

## 7. Neutral 3.4 µm decomposition (2026-12-12)

**Why not the cation model:** the D1 neutral libraries were made with Mai et al.'s model and dipole, not polar_v7, so
they cannot calibrate the aromatic term for these runs. The fit therefore uses the 39 gap-fill methyl species.

**Fundamentals** (`results/neutral_sticks.tsv`): the sticks the MLMD itself carries, i.e. the v8 modes with polar_v7
intensities from `ref/` (frequencies × 0.9578). A C–H stretch is aliphatic when the sp3-H share of its mass-weighted
mode is above 0.5, regardless of where it lies (coordinator guardrail 1: 15% of the DFT CH3 intensity is above
2990 cm⁻¹). A DFT-stick column is computed for the gap-fill species from their B3LYP/6-31G* Hessians and IR
intensities (`aliph_gapfill_dft_v1`); modes are matched above 2000 cm⁻¹ only, since methyl torsions can be imaginary.

**A must scale with the species' own aromatic C–H, not be a constant per core.** Each CH3 replaces an aromatic H, so
the cation-style per-core constant (`neutral_ladder_*`) is biased: it gives s_CH3 = 0.54 at 900 K. The model used is

  3.4_b = A + s · I_aliph,  A = a0 + a1 · I_arom,3.3

(`results/neutral_a_model_{L16,L5}.tsv`, polar sticks, fitted jointly with s_CH3 on the 39 methyl species):

| T | a1 | a0 (km/mol) | s_CH3 | rms (km/mol) |
|---|---|---|---|---|
| 300 K | 0.026 ± 0.007 | −9.5 ± 4.7 | 0.825 ± 0.013 | 9.6 |
| 600 K | 0.148 ± 0.008 | −17.6 ± 5.1 | 0.826 ± 0.014 | 10.4 |
| 900 K | 0.348 ± 0.009 | −16.3 ± 5.8 | 0.721 ± 0.016 | 11.7 |

A fit with a per-core constant plus a1 · I_arom,3.3 agrees (a1 = 0.10 / 0.10 / 0.33). The A term is the red wing of the
3.3 µm band: 3.3_b / I_arom,3.3 = 0.99 / 0.87 / 0.64, while the sum of both windows over all C–H sticks stays at
0.97 / 0.96 / 0.92. Fits on the DFT sticks are about four times worse (rms 36–43 km/mol), which is expected since the
spectra were made with polar_v7.

**Per species** (`results/neutral_per_species_{L16,L5}.tsv`): s = (3.4_b − A) / I_aliph. Medians (p10–p90 in the
summary files). C20H16_347 is left out of the class summaries.

| Class | n | s at 300 / 600 / 900 K | factor on DFT sticks at 300 / 600 / 900 K |
|---|---|---|---|
| CH3, gap-fill | 39 | 0.83 / 0.83 / 0.72 | 0.71 / 0.67 / 0.59 |
| CH3, PAHdb (out of sample) | 8 | 0.94 / 0.90 / 0.78 | — |
| CH2, gap-fill (H2) | 13 | 1.04 / 1.16 / 1.12 | 1.54 / 1.61 / 1.56 |
| CH2, PAHdb | 27 | 1.12 / 1.08 / 0.95 | — |
| CH2 + CH, gap-fill (H2t) | 13 | 0.97 / 0.87 / 0.62 (wide at 900 K) | 1.80 / 1.63 / 1.22 |
| mixed, PAHdb | 3 | 1.01 / 0.95 / 0.60 | — |

- No positive per-aliphatic-H non-fundamental term: B per H is negative for CH3 and +3 to +8 km/mol for CH2, inside
  the spread. This matches the cations (§4–5).
- The "factor on DFT sticks" column is what reproduces these polar_v7 spectra from DFT intensities. It folds in
  polar_v7's harmonic error (polar_v7 / DFT I_aliph = 0.89 CH3, 1.45 CH2, 2.12 CH2 + CH).
- L5 gives the same numbers to within the quoted precision.

**Example** (`d1/plot_neutral_decomp_example.py`): two species whose s is near their class median, C40H16_7069_M4
(4 CH3) and C62H20_6673_H2 (2 CH2). Each panel shows the 8-replica mean L16 spectrum minus the linear baseline, the 0 K
sticks below the axis (aromatic blue, aliphatic orange), and the split of the 3.4 µm window. As T rises the 3.3 µm
band broadens and red-shifts into the window, so A grows (methyl −4 → 63, dihydro 4 → 168 km/mol) while s · I_aliph
stays roughly flat (s = 0.82 / 0.83 / 0.72 and 1.04 / 1.14 / 1.03).

![Neutral 3.4 µm decomposition example](figures/neutral_decomp_example.png)

## 8. Open items before the rule tables

1. The cation fit (§4) used a per-core constant A. The same bias may lower the cation methyl s (0.85 at 900 K): refit
   the cations with A ∝ I_arom,3.3.
2. Coordinator guardrail 2: check the residual ΔA left after rule-broadened 0 K 3.3 µm sticks.
3. Decide the rule form: s (polar_v7 space) × DFT sticks, which assumes polar_v7's anharmonic factor transfers while
   its harmonic CH2 error does not, or DFT polar tensors for the neutrals (hyb correction, as for the cations).
4. Archive `neutral_mlmd_v1/` (run/ 133 GB) to the data store; it is a working copy on gh200 NVMe.
