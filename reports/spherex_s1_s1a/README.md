# SPHEREx Stage 1, Phase 1: Gate S1a (MACE v8 + polar_v7 against B3LYP DFT-AIMD), 2026-12-02..05, gh200

**Verdict.**
- **No force top-up is needed.**
  - MACE v8 forces pass on every condition, the superH cation included.
  - v8's harmonic aliphatic C-H frequencies are within 12 cm^-1 of DFT.
- **The weak point is the dipole model.** polar_v7 gets the aliphatic C-H stretch intensities of cations wrong, for both methyl and -CH2- (superH).
  - Harmonic aliphatic C-H intensity is 3-4x too low.
  - Aromatic C-H intensity in cations is 1.4-2x too high.
  - On identical DFT dynamics, the superH-cation 3.4/3.3 strength ratio at 300 K is 0.30 against DFT's 0.92.
  - Neutrals are fine (aliphatic intensity 17-32 % high, aromatic within a few %).
- **Consequence for the 140-species run.** v8 + polar_v7 is usable as-is for **neutral** species. For **cations**, the aliphatic band strengths and the CH2-CH3 differential need a targeted polar_v7 (dipole) top-up on aliphatic cations first; a v8 (force) top-up is not needed.
- The plan's spectral gate on the full MLMD gives 13 pass, 11 not resolved and 0 fail. With one DFT trajectory per condition it cannot resolve most cation items (see section 4). The decision therefore rests on the noise-free paired checks (sections 2, 3 and 5).

## 1. Set-up

- **Molecules.** One methyl / -CH2- pair on the blind ring core C18H12 uid 2355 (benzo[c]phenanthrene, non-planar, fjord H-H 1.77 A):
  - M1 = 5-methyl, C19H14, 33 atoms;
  - H2 = 5,6-dihydro, C18H14, 32 atoms.
  - Every small core (12-20 C) appears somewhere in dataset_v8. Core 2355 appears only as a train **aromatic**, with no aliphatic derivative in any split. That matches the production species, whose aromatic parents are in train too. This test is therefore blind to the aliphatic chemistry, not to the ring core.
  - Fluoranthene (387) gave no valid M1/H2.
  - Built with `d1/aliph_build.py`, xTB minfix, then B3LYP/6-31G* minima (`d1/aliph_dft.py`; all n_imag = 0).
- **DFT-AIMD.** `d1/aimd_pyscf.py --gpu --df` (GPU4PySCF, B3LYP(VWN3)/6-31G* 6D, default grid, **density fitting**).
  - Density fitting gives forces within 0.7 meV/A of exact integrals and runs 3.6x faster.
  - Protocol: q = 0 (RKS) and +1 (UKS doublet) at 300 and 900 K; 1 ps Langevin NVT, then 8 ps NVE at 0.5 fs; one trajectory per condition (8 runs).
  - Frames every 2 fs; dipole every 1 fs. Launcher: `run_aimd.sh` (4 runs per GPU on the dual GH200, about 9-13 s per step, 2026-12-02 23:05 to 2026-12-05 06:45).
- **Run QA (NVE).**
  - Energy drift is 0.1-3.4 meV/ps in seven runs. M1 q+1 900 K drifts -17.7 meV/ps, about 0.14 eV over 8 ps against about 3.8 eV of kinetic energy, with up to 27 SCF cycles.
  - <S^2> is at most 0.784.
  - Mean NVE temperatures are 222-297 K and 833-952 K for the nominal 300 and 900 K runs. Every estimator uses the run's own mean T.
- **DFT harmonic references.** `d1/aliph_s1a_ref.py`: modes from the analytic Hessian at the (99,590) grid; IR from finite-difference dipoles at the AIMD level. Totals agree with the analytic IR to within 1 %.
- **MLMD.** `d1/mlmd_polar.py` (v8 head q<c>, polar_v7 forward dipoles) from the DFT minima, via `run_mlmd.sh`: 32 replicas each at 300 and 900 K, 1 ps NVT and 25 ps NVE, 4 units of about 25 min each.
- **Comparison.** `d1/aliph_s1a_compare.py`:
  - Estimator: `mlmd_spectra.ir_sigma` (qm = 3, scaled axis x0.9578), with every series cut to 8 ps at 2 fs and a 2 ps autocorrelation window.
  - Mode-energy normalisation uses Kabsch alignment, methyl relabelling and the kinetic mode energy.
  - The 3.3/3.4 edge is set per molecule from the DFT modes. The plan's fixed 2990/2995 cm^-1 edge would put the B3LYP CH3 asymmetric stretch, at 2998 cm^-1 scaled, into 3.3.

## 2. Forces: v8 against DFT on the AIMD frames (`aliph_s1a_forces.py`; 40 frames per run)

Force MAE in meV/A; G2's threshold is 60. Phase 0 saw 68-83 meV/A for held-out superH cations at 300-900 K.

| run | all | C | H aromatic | H sp3 | RMSE | rel. E (meV/atom) |
|---|---|---|---|---|---|---|
| H2 q0 300 K | 23.3 | 34.0 | 7.3 | 15.0 | 34.7 | 0.20 |
| H2 q0 900 K | 26.2 | 35.3 | 10.5 | 24.5 | 38.0 | 0.36 |
| **H2 q+1 300 K** | **32.6** | 48.5 | 9.1 | 19.5 | 48.5 | 0.30 |
| **H2 q+1 900 K** | **37.4** | 53.5 | 13.0 | 25.9 | 55.2 | 0.51 |
| M1 q0 300 K | 11.9 | 15.3 | 6.8 | 8.7 | 16.4 | 0.13 |
| M1 q0 900 K | 19.1 | 24.4 | 10.8 | 15.8 | 26.2 | 0.31 |
| M1 q+1 300 K | 35.2 | 52.8 | 10.4 | 14.6 | 52.6 | 0.31 |
| M1 q+1 900 K | 45.6 | 67.3 | 14.4 | 21.9 | 76.8 | 0.57 |

- **Sampling bias.** The same check on frames from v8's own trajectories (`results/forces_mlframes.json`) gives the same numbers to within 4 meV/A. Sampling bias is therefore ruled out.
- **Where the error is.** Cation error sits on the carbon atoms (charge delocalisation), not on the sp3 hydrogens that carry the 3.4 um stretches; H sp3 is 15-26 meV/A at both charges.
- **M1 q+1 900 K outliers.** Its four outlier frames (64-154 meV/A) are frames where the C-CH3 bond is stretched to 1.57-1.59 A. Their <S^2> is normal, and the error correlates only weakly with SCF cycles (r = 0.37). These are v8 errors on large-amplitude excursions, not bad references; the median frame is 39 meV/A.

## 3. Harmonic C-H stretch modes, DFT against v8 + polar_v7 (no sampling noise; `d1/aliph_s1a_harm.py`)

Scaled cm^-1. Intensities are summed over modes whose H motion is mostly sp3 H (aliphatic) or mostly aromatic H.

| molecule | v8 freq. error, aliphatic C-H modes | aliphatic I: DFT / polar_v7 (km/mol) | aromatic I: DFT / polar_v7 (km/mol) |
|---|---|---|---|
| M1 q0 | +2.6, +1.0, -8.5 | 75.1 / 87.9 | 190.2 / 190.1 |
| M1 q+1 | +0.6, +0.3, -4.0 | **14.4 / 5.1** | **24.2 / 46.5** |
| H2 q0 | -1.3, +0.8, +4.1, +10.0 | 127.3 / 168.2 | 178.7 / 184.0 |
| H2 q+1 | -6.3, -8.1, -9.7, -11.6 | **26.4 / 6.1** | **21.2 / 29.7** |

- **Frequencies.** v8's aromatic C-H frequencies are within 0-10 cm^-1 of DFT. The superH-cation aliphatic modes are systematically 6-12 cm^-1 low; that is real but smaller than the 22-26 cm^-1 cation differential gap in section 4.
- **Intensities.** polar_v7 makes the aliphatic share of the cation C-H intensity 0.10 (methyl) and 0.17 (superH), against DFT's 0.37 and 0.55.

## 4. Spectral gate on the full MLMD (v8 + polar_v7, 32 replicas) against DFT-AIMD (`results/s1a_final.txt`)

| item | tolerance | result |
|---|---|---|
| 3.3 slopes, 3.3 shifts (all 4 molecule-charge pairs) | 3.0 %/100 K, 2.5 cm^-1/100 K | 8/8 pass |
| 3.4 slopes and shifts, neutrals | as above | 4/4 pass |
| 3.4 slopes and shifts, cations | as above | 4/4 not resolved (MLMD - DFT: H2 slope +20, M1 slope -24 %/100 K; shifts +2.5, +3.4 cm^-1/100 K) |
| differential dcen, dred, q0 900 K | 20 % | 2/2 pass |
| differential dcen, dred, q0 300 K | 20 % | 2/2 not resolved (dcen -23.0 against -4.0 cm^-1) |
| differential dcen, dred, q+1 300 and 900 K | 20 % | 4/4 not resolved (dcen +12.4 against +34.4 and +2.9 against +28.6 cm^-1; dred -0.14 against -0.31 and -0.04 against -0.15) |

- **Power.** sigma_1, the scatter of one trajectory measured over the MLMD replicas, is 2-5 %/100 K for 3.3 slopes, 4-21 %/100 K for 3.4 slopes and about 16-19 cm^-1 for dcen.
  - The 20 % tolerances on dcen and dred are 0.8-7 cm^-1 and 0.02-0.06.
  - A MACE-against-MACE rehearsal (`results/reh3.json`: one replica as fake DFT) passed only 9 of 24 items, because most items came out not resolved even though the model was compared with itself.
  - Resolving the cation items would take about 20 or more DFT trajectories per condition.
- **Cation dcen.** The cation differential is 22-26 cm^-1 below DFT at both temperatures, each about 1.3 sigma_1, both with the same sign.
- **Cation 3.4 normalisation.** The cation 3.4 window holds 3-10x more intensity than its harmonic C-H fundamentals (DFT norm 3.1 and 10.2 for M1 q+1). Combination bands of the strong cation C-C modes therefore fill much of it, and normalised cation 3.4 slopes are fragile metrics.

## 5. Dipole-only check: polar_v7 on the DFT-AIMD frames (identical dynamics; `results/s1a_dipole_only.txt`)

Method: `mlmd_polar.py relabel` scores polar_v7 on the 4000 NVE frames of each AIMD run, every 2 fs, against the DFT dipoles at the same frames. Any difference is pure dipole-model error. Raw band strengths in km/mol:

| run | 3.3 DFT / polar_v7 | 3.4 DFT / polar_v7 | 3.4/3.3 DFT / polar_v7 |
|---|---|---|---|
| H2 q0 300 K | 176 / 191 | 108 / 139 | 0.61 / 0.73 |
| H2 q0 900 K | 140 / 134 | 247 / 282 | 1.76 / 2.11 |
| **H2 q+1 300 K** | 38 / 58 | **35 / 17** | **0.92 / 0.30** |
| **H2 q+1 900 K** | 21 / 37 | 63 / 55 | **3.0 / 1.5** |
| M1 q0 300 K | 209 / 202 | 75 / 78 | 0.36 / 0.39 |
| M1 q0 900 K | 80 / 86 | 200 / 211 | 2.50 / 2.46 |
| M1 q+1 300 K | 37 / 71 | 63 / 79 | 1.72 / 1.12 |
| M1 q+1 900 K | 32 / 36 | 128 / 151 | 3.97 / 4.24 |

- **Gate items on identical dynamics.** Neutrals pass everything except q0 900 K dred (0.027 against a 0.026 tolerance).
  - Cations: superH 3.3 slope +4.1 and **3.4 slope +32 %/100 K** (DFT +14, polar_v7 +46).
  - Methyl cation: 3.3 and 3.4 slopes 3.1 and 3.6 against a 3.0 tolerance.
  - The cation dcen is reproduced (39.5 against 34.4 and 32.4 against 28.6 cm^-1). The full-MLMD dcen gap in section 4 therefore comes from v8 dynamics, through the 6-12 cm^-1 low superH-cation C-H frequencies, plus single-trajectory scatter, not from polar_v7.
- Mean |mu_model - mu_DFT| is 0.07-0.16 D for neutrals and 0.18-0.32 D for cations.

## 6. What follows

- **Neutral species.** v8 + polar_v7 is fit for the 140-species MLMD as-is.
- **Cations.** Before cation aliphatic rules are taken from MLMD, give polar_v7 a targeted top-up on aliphatic cations, methyl and -CH2-, under the held-out rule of CLAUDE.md.
  - **Training data:** DFT dipoles on thermal frames of non-held-out aliphatic cations. The `aliph_gapfill_dft_v1` minima (gh200 store) are the seed geometries.
  - **Test target:** the analytic harmonic IR of the gap-fill cations, about 70 species. This is a ready-made, noise-free test of polar_v7's aliphatic intensities, before and after the top-up.
- **Force top-up.** Not required by this gate. The superH-cation aliphatic C-H frequencies (6-12 cm^-1 low) are worth adding to a future v9, if one is made for other reasons.
- **Caveats.**
  - One molecule pair, with the aromatic parent of core 2355 in train.
  - Density-fitted DFT.
  - One DFT trajectory per condition; DFT "300 K" runs at 222-297 K.
  - M1 q+1 900 K drift.
  - Cation 3.4 windows dominated by non-fundamental intensity.

## Files

- **Code (branch `feat-spherex-aliph`):**
  - `d1/aimd_pyscf.py` (`--df`)
  - `d1/mlmd_polar.py` (`--start`, `--start-frame`, `--perturb`)
  - `d1/aliph_s1a_ref.py`
  - `d1/aliph_s1a_forces.py`
  - `d1/aliph_s1a_compare.py`
  - `d1/aliph_s1a_harm.py`
  - `run_aimd.sh` and `run_mlmd.sh` (here)
- **Results:** `results/` holds the JSON and text outputs.
- **Raw data (not archived yet):** `gh200:/var/tmp/jjlee-pah/spherex_s1/s1a/`:
  - `aimd/`: 8 runs plus references, about 10 MB;
  - `mlmd_final/`: 256 runs plus references;
  - `forces_aimd/`, `relabel/`, `dft/`, `xyz_min/`.
