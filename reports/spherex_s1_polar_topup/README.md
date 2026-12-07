# SPHEREx Stage 1: polar_v7 aliphatic-cation top-up pilot (negative result)

2026-12-05..06, gh200. Follows Gate S1a (`reports/spherex_s1_s1a/README.md`), where polar_v7 under-predicts the
aliphatic C–H IR intensity of cations 3–4x. Question: can a targeted fine-tune of polar_v7 on DFT dipoles of
normal-mode-displaced aliphatic cations fix the harmonic intensities without harming the rest?
**Answer: no. The fine-tune cannot fit its own training pairs. Decision (with the user): fall back to DFT harmonic
intensities for absolute aliphatic band strengths (workaround design, next section of Phase 1).**

## 1. Diagnosis (before any training)

- polar_v7's training set already holds 920 −CH2− cation frames (32 species) and 911 methyl-cation frames (25 species),
  9–27 C. This is not a coverage gap.
- In-sample test, `d1/polar_harm_ir.py`, on 6 *training* aliphatic cations (DFT minima, polar_v7 dipole derivatives
  along the DFT normal modes):
  - aliphatic C–H intensity, model/DFT: 0.34–1.20, median about 0.5;
  - 6.2 µm also off, e.g. C18H16_x13 296 vs 61 km/mol.
- Interpretation: thermal frames constrain total dipoles (cation MAE 0.1–0.4 D), not C–H stretch dipole derivatives.
  A 0.05 Å H displacement moves the DFT dipole by only 0.01–0.04 D.
- Scope, on the 151 gap-fill minima (`aliph_gapfill_dft_v1`), cation aliphatic C–H median model/DFT ratio:
  - −CH2− (H2): 0.53;
  - methyl: 0.88, with a 10th–90th percentile range of 0.2–1.2.

## 2. Frames and labels

`d1/polar_topup_frames.py`. Each frame set starts from a minimum with its Hessian:
- in-sample set: DFT Hessian (`dft` mode);
- second set: v8, BFGS-relaxed, finite-difference Hessian (`v8` mode).

From each minimum it makes:

- `nm_ch`: every C–H stretch mode at ±0.07/0.14/0.21 Å largest H displacement;
- `nm_skel`: every 1100–1700 cm⁻¹ mode at ±0.1 eV harmonic energy;
- `nm_rand`: 20 random multi-mode frames at 600 K, over modes at or above 300 cm⁻¹. Linearised soft torsions broke
  bonds by up to 3.6 Å, so they are excluded, and any frame stretching a bond by more than 0.15 Å is redrawn.
- `nm_ref`: the minimum itself.

Labels come from `d1/dft_seed_run.py`, with the same settings as dataset_v7, then `mlff_qa.py`.
- In-sample: 908 frames, 6 species (1 dipole outlier dropped).
- Second set: 2,208 frames, 14 more train-split cations. C27H14_73 was left out: it shares a carbon skeleton with
  gap-fill C27H14_70/71/72.

All species are in the `train` split. `d1/polar_topup_build.py` refuses any species that is not.

Pipeline check (`d1/polar_pair_check.py`): finite-difference intensities from the ± label pairs reproduce the analytic
DFT intensities to within 1–2% at 0.07 Å.

## 3. Fine-tunes

All fine-tunes start from `polar.model` (`POLAR_INIT`; no training checkpoint of polar_v7 was archived). The start
reproduces polar_v7's epoch-192 validation exactly.

| Run | Data | Schedule | Validation µ (mD/atom) |
|---|---|---|---|
| C (control) | dataset_v7 only | 20 epochs, lr 1e-3 | 1.38 |
| A | + in-sample frames ×3, forces weight 0.1 | 20 epochs, lr 1e-3 | 1.44 |
| B1 | + in-sample frames ×1, E and F weight 0, dipole weight 10 (`DIPOLE_FRAME_WEIGHT=1`) | 25 epochs, lr 1e-3, 2 GPUs | 1.36 |
| B2 | as B1 | 8 epochs, lr 1e-4, from B1 epoch 24 | 1.38 |

**Noise floor.** Scoring epochs 13–19 of the control C on the gap-fill set moves the median ratios by up to ±40%. For
example, methyl q+1 aliphatic C–H ranges over 0.68–1.39. Harmonic intensities of a polar model are only loosely fixed
by its training, so a single run or epoch is not evidence.

## 4. Results

Fit to the model's own training pairs, sum of intensities at 0.07 Å, km/mol (`results/pairs_B2.json`). B2 epochs 5–7
agree with each other to about 5%:

| Species, group | DFT label | B1 epoch 24 | B2 epochs 5–7 |
|---|---|---|---|
| C11H10_322 aliphatic C–H | 19.0 | 14.6 | 13.7–14.3 |
| C15H12_326 aliphatic C–H | 11.8 | 8.4 | 7.7–8.0 |
| C15H14_354 aliphatic C–H | 26.1 | 15.3 | 15.9–16.4 |
| C19H14_349 aliphatic C–H | 75.2 | 59.2 | 54.8–56.5 |
| C18H16_x13 aliphatic C–H | 148.4 | 143.3 | 140.0–144.6 |
| C18H16_x13 skeletal (1100–1700 cm⁻¹) | 1926 | 1166 | 1214–1236 |

Aromatic C–H and the other skeletal sums are within about 15%. A lower learning rate makes the epochs agree with each
other without moving them toward the labels. Even at 10x weight, this architecture and data mix does not represent
these dipole derivatives.

Blind gap-fill test, median model/DFT ratio for aliphatic C–H (`results/gapfill_summary.txt`):

| Group | polar_v7 | Control C, epochs 13–19 | B2 epochs 5–7 |
|---|---|---|---|
| −CH2− (H2) q+1 | 0.53 | 0.37–0.63 | 1.12–1.15 (10th–90th percentile 0.65–2.24) |
| −CH2− (H2) q0 | 1.41 | 1.20–1.43 | 1.89–1.95 |
| methyl q+1 | 0.88 | 0.68–1.39 | 1.16–1.22 |
| cations 50–100 C | 1.03–1.21 | | 1.30–1.41 |

The cation −CH2− median moves beyond the noise floor. The scatter between molecules is still a factor of two, and the
neutrals get worse.

## 5. Consequence

PolarMACE intensities, both absolute and their temperature slopes, are not reliable for aliphatic C–H in cations. Even
on identical DFT dynamics (S1a §5), polar_v7 gives a superH-cation 3.4 slope of +46 against DFT's +14 %/100 K. Phase 1
therefore needs a dipole source whose harmonic part is DFT by construction (see the workaround design).

## Files

- Code (`d1/`):
  - `polar_topup_frames.py`, `polar_topup_build.py`, `polar_ckpt_export.py`, `polar_pair_check.py`, `polar_harm_ir.py`;
  - `polar_fastgraph.py`: `POLAR_INIT` and `DIPOLE_FRAME_WEIGHT`.
- `gapfill_summ.py`: summary of the `polar_harm_ir.py` gap-fill JSONs.
- `results/`:
  - `pairs_A.json`: polar_v7, C and A against the labels;
  - `pairs_B2.json`;
  - `gapfill_summary.txt`.
- Scratch, not archived: `gh200:/var/tmp/jjlee-pah/spherex_s1/polar_topup/pilot/`. It holds frames, DFT labels, datasets,
  the runs `ft_{A,B1,B2,C}` and scored models. The labels (about 3,100 frames) are worth archiving with the Stage 1
  data if a later polar model is trained.

## 6. Workaround design: a dipole whose harmonic part is DFT (tested on the S1a DFT-AIMD frames)

**The agreed fallback cannot take slopes from polar_v7 for cations.** The fallback was: DFT harmonic data for absolute
intensities, MLMD for temperature slopes. But polar_v7's cation slopes are wrong even on identical DFT dynamics
(S1a §5): superH-cation 3.4 slope +46 against DFT +14 %/100 K. The slope source for cations therefore has to change.

Three candidates were scored on the eight S1a DFT-AIMD runs (4,000 frames each, DFT dipoles at every frame). Any
difference from DFT is then pure dipole-model error. Tools:
- `d1/dft_apt.py`: DFT atomic polar tensors at the minima, CPHF (`d1/uks_ir.atomic_polar_tensor_uks`). They reproduce
  the stored DFT intensities to within 1%, about 2 min per 32-atom molecule.
- `d1/apt_dipole.py`: polar_v7 tensors by finite differences, and the dipole series along each trajectory: COM removal,
  Kabsch fit, methyl-H relabelling.

1. **Constant additive deficit** (no compute): add the harmonic shortfall to polar_v7's window. Rejected:
   - polar_v7 already over-predicts the methyl-cation 3.4 window (79 vs 62 km/mol), so adding to it goes the wrong way;
   - the cation 3.3 window would go negative-biased at 900 K.
2. **`lin`**, µ = µ0 + APT_DFT · u (harmonic DFT dipole surface only). **Rejected.** It loses the non-fundamental
   intensity that fills the cation 3.4 window: M1 q+1 gives 22 / 29 km/mol against DFT 62 / 127 at 300 / 900 K. The
   cation differential centroid fails by 18–26 cm⁻¹.
3. **`hyb`**, µ = µ_polar + (APT_DFT − APT_polar) · u: polar_v7 with its linear term replaced by DFT's. Its harmonic
   intensities are DFT's by construction, and it keeps polar_v7's nonlinear part.

Raw band strengths on the DFT frames, km/mol, given as DFT / polar_v7 / hyb (`results/s1a_relabel_strengths.txt`):

| Run | 3.3 | 3.4 | 3.4/3.3 |
|---|---|---|---|
| H2 q0 300 K | 172 / 186 / 172 | 109 / 139 / 107 | 0.64 / 0.75 / 0.62 |
| H2 q0 900 K | 141 / 133 / 139 | 246 / 282 / 236 | 1.75 / 2.13 / 1.70 |
| **H2 q+1 300 K** | 42 / 60 / 41 | 32 / 16 / 33 | **0.77 / 0.27 / 0.79** |
| **H2 q+1 900 K** | 17 / 35 / 21 | 66 / 58 / 75 | **3.85 / 1.66 / 3.51** |
| M1 q0 300 K | 204 / 197 / 198 | 80 / 83 / 80 | 0.39 / 0.42 / 0.41 |
| M1 q0 900 K | 64 / 70 / 65 | 216 / 226 / 217 | 3.39 / 3.23 / 3.36 |
| **M1 q+1 300 K** | 35 / 68 / 39 | 62 / 79 / 93 | **1.78 / 1.15 / 2.38** |
| **M1 q+1 900 K** | 32 / 31 / 29 | 127 / 154 / 150 | **4.01 / 4.98 / 5.23** |

Gate items on identical dynamics (`results/s1a_relabel_{model,apt_hyb}.txt`; this run's spectral grid is 25.1 ps, so the
numbers differ slightly from S1a §5):

| Item | polar_v7 | hyb |
|---|---|---|
| Failed items | 4 of 24 | 5 of 24 |
| superH-cation 3.4 slope (DFT +18.3 %/100 K) | +52.2 | +22.3 |
| superH-cation 3.3 slope (DFT −8.3) | −2.7 | −6.0 |
| methyl-cation 3.3 slope (DFT −3.9) | −7.9 | −5.7 |
| methyl-cation 3.4 slope (DFT +33.1) | +30.7 | +23.4 |
| cation differential centroid, 300 K (DFT +32.9 cm⁻¹) | +38.1 | +32.1 |
| cation differential centroid, 900 K (DFT +24.5 cm⁻¹) | +22.5 | +18.3 |

Neutrals: hyb is as good as or better than polar_v7 on every item; q0 900 K red-wing share is marginal for both.

**What hyb fixes:**
- the superH-cation failure (3.4/3.3 of 0.79 vs DFT 0.77, against polar_v7's 0.27);
- the cation 3.3 strengths (polar_v7 is 1.4–2x high).

**What it leaves:** the methyl-cation 3.4 window is 34% high at 300 K and 18% high at 900 K, so its slope is too low.
That window is mostly non-fundamental intensity (DFT window / harmonic fundamentals = 3–10x), which comes from
polar_v7's nonlinear part. No linear correction can fix that part.

**Proposed Phase 1 path for cations (needs the user's go-ahead before production compute):**
1. MLMD dynamics from v8, unchanged. Its forces pass S1a.
2. Dipole = hyb, per cation species, at its DFT minimum. That needs the DFT tensor (`dft_apt.py`) and polar_v7's
   tensor (`apt_dipole.py polar-apt`), and the MLMD atom order must match the minimum.
3. Neutrals stay on polar_v7 (they pass S1a), so the original Phase 1 path is unchanged for them.
4. Rule form for the cation aliphatic windows: an additive per-aliphatic-H non-fundamental term plus multiplicative
   slopes on the DFT fundamentals. A multiplicative %/100 K rule on a near-zero DFT stick blows up (PAHdb superH
   cations, 0.7–35x).
5. The methyl-cation 3.4 residual (+18–34%) is carried as a systematic error. In Phase 2 a variant scales the
   methyl-cation non-fundamental term by 0.75, and Gates S2/S3 report the sensitivity.

**Cost.** Species: the 86 gap-fill cations (39 methyl, 47 superH), which already have DFT minima and Hessians.
- Their Hessian+IR took 112 GPU-h in total on mixed A100/H100/GH200.
- The tensor alone is about 50–80% of that: about 60–90 GPU-h, roughly 1.5–2 days on gh200's two GPUs.
- The largest (124 atoms) dominates.
- Choosing the plan's 35 + 35 cations, with fewer at the top size, roughly halves it.
- PAHdb cations would need their own minima, so they are left out.

## 7. Production DFT polar tensors for the 86 gap-fill cations (2026-12-06..07)

- `d1/dft_apt.py` at the stored Gate S0 minima of all 86 gap-fill cations (39 methyl, 47 superH; 34–130 atoms).
  84 ran on VESSL A100-80GB (`d1/apt_vessl_worker.sh`, same pinned x86 stack as the gap-fill worker), 2 on gh200.
  The x86 A100 stack reproduces the container-D GH200 tensor of C18H12_2355_M1_q1 to 2×10⁻¹¹ e.
- Cost: 56.5 A100-h on VESSL, $100.80 (13 h wall over two batches); the polar tensor costs about half the
  stored Hessian time.
- Check (`results/cation_apt_summary.tsv`): every tensor, contracted with the stored Hessian modes, reproduces
  the stored intensities. The worst mode is 6% off (C96H28_189_cat_q1, one member of a near-degenerate 1628 cm⁻¹
  pair whose sum agrees to 0.2%). C–H stretch sums agree to within 0.2%. The translational sum rule holds to
  ≤ 3×10⁻³ e, except 0.07 (yy) for C96H28_189_cat_q1: a grid translation error, harmless because the
  displacement u has no centre-of-mass motion.
- On gh200, the 130-atom C94H24_3211_M4_q1 failed twice with "GPU memory insufficient" while another user's job
  held 70 GB per GPU. With that co-tenant, the CPHF cap leaves fewer than 16 atoms per block. It ran (4.3 h) once
  the GPU was free.
- Data: `/var/tmp/jjlee-pah/spherex_s1/apt/cation_dft/` (DFT, `<job>.apt.npy`), `apt/cation_polar/`
  (polar_v7 finite-difference tensors, `d1/apt_dipole.py polar-apt`).
- polar_v7 tensors for all 86 cations (`apt/cation_polar/<job>.polar_apt.npy`, sum rule 0 by construction since
  `model_dipoles` centres on the COM). Contracted with the DFT modes, `results/cation_apt_harmonic_ch.tsv`, they give
  polar/DFT aliphatic C–H intensity 0.88 [0.42–1.21] for methyl cations. That is identical to the gap-fill score
  (`results/gapfill_summary.txt`), so these finite-difference tensors are consistent with the earlier polar_v7
  harmonic check. Aliphatic C–H modes are classified by mode weight on H bonded to sp3 C (> 50%), because
  unscaled B3LYP puts them at about 3000–3100 cm⁻¹. superH cations: median 1.24, p10–p90 0.23–18 (near-zero DFT
  intensities in some PAHdb superH cations, as in section 6).
