# SPHEREx Stage 1, Phase 0: aliphatic carrier inventory and Gate S0 gap-fill plan

2026-11-29, gh200, branch `feat-spherex-aliph`. Plan: `~/projects/pah-shared-notes/SPHEREX_STAGE1_PLAN.md` Phase 0.
No DFT has been run yet. This report gives the inventory, the CPU-built gap-fill molecules, and the job list for
approval.

## Code and files

- `d1/profile_xyz.py`: new columns `CH3`, `CH2sp3`, `tertCH` (4-coordinate C with 3/2/1 H), `vinylCH2` (3-coordinate
  `=CH2`, not aliphatic), `nH_CH3`, `nH_CH2`, `nH_tert`, `nH_arom`, `nH_aliph`, `nH_other`, `f_aliph_mol`,
  `eta_CH2_mol` (empty when there is no aliphatic H). They are appended after the old columns, which are unchanged.
  `nH_other == 0` for every inventory row.
- `d1/aliph_audit.py` (22 s, CPU) does the following:
  - filters PAHdb v4.00 (spin verdict `ok`, B3LYP/6-31G*, q = 0/+1, 20-140 C, C/H/N/O);
  - assigns the carrier class: `methyl` (CH3 only), `superH` (CH2 and/or tertiary CH only), or `mixed`;
  - assigns the size bin and the neutral/cation partner (bond-graph hash);
  - sets the **ring-core** leakage flag (section 2).

  ```
  python3 d1/aliph_audit.py --xml /var/tmp/jjlee-pah/data/pahdb-complete-theoretical-v4.00.xml \
    --screen d1/pahdb_v4_screen_spin_v1.csv --dataset /var/tmp/jjlee-pah/d1/dataset_v8 \
    --own /var/tmp/jjlee-pah/d1/al3/own/xyz,/var/tmp/jjlee-pah/d1/al4t/xyz --out /var/tmp/jjlee-pah/spherex_s1/phase0
  ```
- `d1/aliph_build.py` (26 s, 32 CPU; env `/var/tmp/jjlee-pah/mamba/xtb`) builds the gap-fill molecules from PAHdb
  parent geometries and relaxes them with GFN2-xTB. Each build is then checked: graph kept, class pure, Kekulé, core
  not held out, new against PAHdb, unique. Output: `d1/aliph_gapfill_v1/{build_v1.csv, xyz/}`.
- Here: `summary.md` (all count tables), `aliph_pahdb_v1.csv`, `aliph_own_v1.csv`, `heldout_aliph_v1.csv`,
  `heldout_err_by_species.csv`, `gapfill_proposal_v1.csv` (the job list).

## 1. Inventory (PAHdb, C/H only, verdict ok, 20-140 C)

| charge | class | 20-35 | 36-50 | 51-75 | 76-140 | total | distinct ring cores | on held-out cores | in MLFF spin domain* |
|---|---|---|---|---|---|---|---|---|---|
| 0 | methyl | 1 | 0 | 4 | 4 | 9 | 3 | 5 | 9 |
| 0 | superH | 14 | 5 | 7 | 14 | 40 | 11 | 6 | **31** (9 are doublet radicals) |
| 0 | mixed | 0 | 0 | 0 | 0 | 0 | | | |
| +1 | methyl | 1 | 0 | 4 | 4 | 9 | 3 | 5 | 9 |
| +1 | superH | 10 | 0 | 7 | 16 | 33 | 8 | 13 | **5** (28 are closed-shell singlet cations) |
| +1 | mixed | 0 | 0 | 0 | 0 | 0 | | | |

\* dataset_v8, and so MACE v8 and polar_v7, holds only singlet neutrals and doublet cations; every frame in all eight
extxyz files is `charge=0 mult=1` or `charge=1 mult=2`.
- The 28 odd-H superH cations (C24H13+, C32H15+, C54H19/21/35+, C96H25/29/33/47+, C112H27+) are protonated or H-added
  closed-shell cations.
- The 9 C96H25 neutrals are doublet radicals.

Both groups remain usable as 0 K PAHdb sticks for Phase 2 emission. They are outside the domain of Phase 1 MLMD and
rules.

- Basis is not a constraint: 10,689 PAHdb records are B3LYP/6-31G*, 12 are 4-31G. Only 11 aliphatic records fail the
  spin screen (all superH neutrals). 4 more superH neutrals contain N (not counted).
- Every PAHdb methyl species is a **mono-methyl** (f_aliph 0.10-0.21) on one of three cores: coronene,
  circumcoronene, or the C96H24 core. One pair (C101H30) is above 100 C. superH is clustered too: 9 C96H25 isomers,
  6 C59H20, 5 C47H18, 4 C27H14.
- Own AL3 + al4t pairs: 49 of 50 have nC < 20; C20H20_y04 (mixed) is the exception. They add nothing to Gate S0.
- **The plan's premise is reversed:** PAHdb is short of methyl species at every size, not only of large methylated
  cations. In the MLFF domain it also has almost no superH cations (5).

## 2. Leakage finding (pre-existing, in dataset_v8)

`mlff_splits.skeleton` hashes **all** carbons, so a methylated derivative of a held-out skeleton gets a new hash and
passed the AL3/al4t check (`mlff_species_own.py`). With a ring-core hash (the carbon graph after repeatedly pruning
carbons with <= 1 carbon neighbour), dataset_v8 `train` holds methyl or ethyl derivatives (some also hydrogenated) of
five held-out PAHs. Checked by name against `species_own_ok.csv`:

| held-out (split) | train species on the same ring core |
|---|---|
| naphthalene C10H8_330 (final_test) | 2,6-dimethylnaphthalene x17; 2-methyl-4a,8a-, 2-methyl-1,4-, 6-methyl-1,4-dihydronaphthalene y05/y07/y08; 2,3-dimethyl-1,4-dihydronaphthalene y09 |
| anthracene C14H10_265 (final_test) | 9-ethylanthracene x23; 2-methyl- and 9-methyl-9,10-dihydroanthracene y16/y19; 2-methyl-1,4-dihydroanthracene y17 |
| phenanthrene C14H10_273 (final_test) | 1-, 9-methylphenanthrene x20/x21; 2-methyl-4a,10a-, 3-methyl-1,4-dihydrophenanthrene y15/y18 |
| pyrene C16H10_334 (final_test) | 1-methylpyrene x22; 2-/4-methyl-, 2,7-dimethyl-, 2-tert-butyl-trans-15,16-dihydropyrene y01/y03/y02/y04 |
| coronene C24H12_18 (final_test) | methylcoronene C25H14_314 (PAHdb, AL3 track 1) |

The methylnaphthalenes C11H10_320 (validation) / C11H10_322 (train) and the C15H12 methyl isomers (324 validation;
326 and 328 train) were split by the original seed design, not by the AL3 check.

Consequences:
- v8's held-out errors on these five small skeletons are not blind for methyl and superH carriers.
- The frozen models are left as they are.
- **All four cores the plan names for the gap-fill are `final_test` cores:** pyrene, coronene, ovalene C32H14_4 and
  circumcoronene C54H18_37. New DFT on them could serve for spectra and MLMD evaluation, never for MLFF training.

The gap-fill below uses none of them, so its DFT frames stay eligible for training. The audit and the builder now use
the ring-core check.

## 3. MACE v8 + polar_v7 on held-out aliphatic frames

Sources are the existing per-frame evaluations: `eval/v8_on_v8.json` and `polar_v7/.../polar_v7.json`. polar_v7 was
evaluated on dataset_v7, whose held-out splits are the same as v8's.

Held-out aliphatic species:
- 2 methyl (validation): C11H10_320, C15H12_324;
- 6 superH (final_test): C10H10_331, C10H12_332, C14H12_340, C16H12_335/337, C16H16_336.

All are 10-16 C. There are none in transfer_test and none at or above 20 C. Each cell is about 24 frames (superH,
aromatic) or 8 frames (methyl), so these are small-subset numbers. G2 itself is pooled over all held-out species.

Force MAE (meV/A); the reference is the held-out aromatics at <= 16 C (C10H8_330, C12H10_202, C12H8_385, anthracene,
phenanthrene, pyrene):

| q | carrier | min | md_300K | md_600K | md_900K | md_1200K | md_1500K | dipole: mean abs per-component error / mean vector-norm error (D) |
|---|---|---|---|---|---|---|---|---|
| 0 | methyl (2) | 9 | 14 | 18 | 19 | 26 | 35 | 0.044 / 0.090 |
| 0 | superH (6) | 18 | 26 | 32 | 39 | 42 | 57 | 0.077 / 0.156 |
| 0 | aromatic <= 16 C (6) | 6 | 10 | 12 | 15 | 19 | 26 | 0.033 / 0.067 |
| +1 | methyl (2) | 17 | 24 | 25 | 38 | 34 | 44 | 0.060 / 0.122 |
| +1 | **superH (6)** | 48 | **68** | **69** | **83** | **85** | **92** | 0.195 / 0.414 |
| +1 | aromatic <= 16 C (6) | 25 | 34 | 39 | 51 | 60 | 59 | 0.105 / 0.219 |

Per species, over all frames: C10H12_332 106 and C16H12_335 105 meV/A (cations).

- **superH cations are above the 60 meV/A G2 threshold on this subset at 300-900 K.** That is about 2x the
  size-matched aromatic cations, and their dipole error is also about 2x. This holds even though hydrogenated relatives
  of these skeletons are in train. It threatens Phase 1 (CH2 rules from v8 MLMD) more than the methyl rotor does.
- Methyl is close to aromatic on both charges, but on only two species, and not blind (section 2). dataset_v8 has no
  methyl-torsion scans; rotor sampling is incidental in the MD frames.
- Gate S1a (DFT-AIMD 1-methylpyrene vs 9,10-dihydrophenanthrene) is the decisive test. If it fails for CH2, the
  gap-fill DFT minima (non-held-out cores, up to 98 C) are the seed for a v9 with superH-cation frames.

## 4. Gap-fill: built molecules and job list (`gapfill_proposal_v1.csv`, 151 opt + analytic IR jobs)

Level: B3LYP/6-31G* (6D), (99,590) grid, as PAHdb; RKS singlet neutrals and UKS doublet cations. Container **D**
(GPU4PySCF). The driver will follow `d1/triplet_freq.py` + `d1/uks_ir.py` (Newton fallback,
`CUPY_ACCELERATORS=cub`). The plan names `d1/dft_gpu_batch.py`, but that script does single points only, and
container A has no GPU4PySCF.

**A. 13 parent cores x 5 variants x {q0, q1} = 130 jobs; start geometries built and checked**
(`d1/aliph_gapfill_v1/`, 65 of 65 pass all checks). The parents are compact, planar, Kekulé PAHdb neutrals with a
spin-ok cation. None is on a held-out core:

| bin | parent cores (PAHdb neutral uid / cation uid, dataset split of the core) |
|---|---|
| 20-35 | C22H12 2347/3156 (train), C28H14 2231/7318 (train), C30H14 7277/7324 (unused), C34H16 3161/3162 (unused) |
| 36-50 | C38H16 7130/7112 (train), C40H16 7069/10755 (unused), C50H18 6804/6853 (train) |
| 51-75 | C52H18 3173/3174, C62H20 6673/6700, C74H22 9884/9881 (unused) |
| 76-100 | C78H22 6581/6579, C90H24 6503/6493, C94H24 3211/3212 (unused) |

Variants. Site indices (PAHdb atom numbering) are in `build_v1.csv` and in each xyz comment line.

| variant | what is added | class (η) |
|---|---|---|
| M1 | 1 CH3 on a solo site (bay and fjord H excluded) | methyl (0) |
| M2 | 2 CH3, farthest-apart allowed sites | methyl (0) |
| M4 | 4 CH3 (chosen H atoms >= 3.5 A apart; f_aliph 0.38-0.60) | methyl (0) |
| H2 | +2 H on a duo pair (-CH2-CH2-) | superH (1) |
| H2t | +2 H on an edge junction C (tertiary CH) and on its CH neighbour (CH2) | superH (1) |

H2 and H2t keep a Kekulé sp2 remainder. Together the variants give matched methyl vs CH2 vs tertiary CH on identical
cores. xTB is only the start geometry; DFT optimises each charge state.

**B. 21 cation-only jobs (UKS doublet)** on PAHdb singlet superH neutrals that have no spin-ok cation and are not on a
held-out core: C20H14_358, C20H16_347, C27H14 67/70/71/72, C47H18 80/81/82/85/86, C59H20 90/91/95/96/97/98,
C87H24_650, C96H26 691/692, C96H28_189.

**Gate S0 after the gap-fill, counting only the MLFF spin domain (singlet q0, doublet q1), 20-100 C:**

| charge | class | source | 20-35 | 36-50 | 51-75 | 76-100 | total |
|---|---|---|---|---|---|---|---|
| 0 | methyl | PAHdb + new | 1 + 10 | 0 + 8 | 4 + 10 | 3 + 11 | **47** |
| 0 | superH | PAHdb + new | 14 + 8 | 5 + 6 | 7 + 6 | 5 + 6 | **57** |
| +1 | methyl | PAHdb + new | 1 + 10 | 0 + 8 | 4 + 10 | 3 + 11 | **47** |
| +1 | superH | PAHdb + new | 4 + 14 | 0 + 11 | 0 + 12 | 1 + 10 | **52** |

All four cells reach >= 45. The methyl cells have a margin of only 2, so any failed methyl job must be rerun. Option:
a sixth variant (M1d, one CH3 on a duo site; +26 jobs, ~27 GPU-h) brings methyl to 60 per charge.

**Cost:** ~157 H100 GPU-h, scaled from the Hangang UKS opt+Hessian medians (triplet_v1: 0.65 / 1.1 / 1.65 / 2.1 h at
21-40 / 41-60 / 61-80 / 81-100 C; RKS taken as 0.6x). Methyl rotors may add BFGS steps. On gh200's two GPUs that is
**~3-3.5 days**, not the plan's 4-5 h. The 76-100 C block is ~65 GPU-h; run on Hangang in parallel, it would bring
gh200 down to ~2 days. Packing 2-3 small jobs per GPU (144 GB each) may help further.

## Open decisions (before GPU work)

1. Approve the 151-job list, with or without M1d (+26 jobs).
2. Run on gh200 only (~3.5 days) or gh200 + Hangang (76-100 C block).
3. The dataset_v8 methyl leak: record it only (frozen models), or also re-score v8 held-out errors without the five
   leaked skeletons for Paper I.
4. Add superH-cation frames (v9) before Phase 1, given section 3, or wait for Gate S1a.
5. Commit this Phase 0 work on `feat-spherex-aliph` (nothing is committed yet).
