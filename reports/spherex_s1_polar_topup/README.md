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
