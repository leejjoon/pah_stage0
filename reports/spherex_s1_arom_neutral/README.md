# SPHEREx Stage 1: the 3.4 µm background of pure-aromatic neutrals

Branch `feat-spherex-aliph`, gh200 + RunPod, 2026-12-13..14 (user decision of 2026-12-14; the coordinator has not been
asked yet whether it is needed). Phase 1 fitted the neutral residual background ΔA (d0 + d1·N_C) on methyl and CH2
neutrals only, because no aromatic-only neutral had polar_v7 spectra (`reports/spherex_s1_phase1/README.md` §9.2, §10).
`slice/emission.py --aliph-rules` gives neutral aromatic species that ΔA and the mean of the q0 CH3 and CH2 3.3_arom
rules. These 28 species test both.

## Code and data

| Step | Code | Output |
|---|---|---|
| Species | `d1/neutral_arom_select.py` | `results/arom_neutral_species.csv` |
| MLMD | `d1/mlmd_polar.py` (now with checkpoints), `d1/neutral_aliph_mlmd.sh` + `d1/neutral_aliph_worker.sh` (gh200), `d1/runpod/runpod_ctl_arom{,_h100}.sh` (RunPod) | store `arom_neutral_mlmd_v1-2026-12-14.tgz` |
| QA, spectra, bands | `d1/cation_hyb_qa.py`, `d1/cation_hyb_spec.py`, `d1/cation_spec_export.py`, `d1/aliph_band_integrals.py` | `results/qa_neutral_arom_v1.tsv`, `results/neutral_arom_polar_{L16,L5}.tsv` |
| ΔA tests | `d1/neutral_arom_dA.py` | `results/arom_dA_{L16,L5}.tsv`, `results/arom_dA_summary_{L16,L5}.txt` |
| Rules refit (v2 candidate) | `d1/aliph_rules_fit.py --arom-neutral` | `results/tdep_rules_aliph_v2cand_{L16,L5}.csv`, `results/rules_v2cand_*` |
| Figure | `make_figure.py` | `figures/arom_dA_vs_NC.png` |

Manifest: `data/manifests/arom_neutral_mlmd_v1.yaml`.

## 1. Species and MLMD

- **Species:** 28 PAHdb v4.00 neutrals. All are spin-ok singlets with C/H only, no sp3 carbon and a Kekulé skeleton.
  - 13 are the aromatic parent cores of the gap-fill methyl and CH2 neutrals, so each core pairs with its derivatives.
  - 15 come from a stratified fill to 7 per N_C bin (20–35, 36–55, 56–80, 81–100). N_C ranges from 22 to 100.
- **Setup:** as `neutral_mlmd_v1`.
  - MACE v8 q0 forces and the polar_v7 dipole.
  - 300/600/900 K × 8 replicas, 2 ps NVT + 64 ps NVE.
  - Dipole every 2 fs; positions and velocities every 10 fs.
  - Each run starts from the PAHdb B3LYP geometry. The harmonic v8 reference is in `ref/`.
- **Where it ran:**
  - gh200 took the 8 largest species.
  - 8 RunPod L40S pods took 20 species.
  - 4 RunPod H100 pods took 4 species: C100H26_7494, C94H24_3211, C84H24_6508 and C78H22_6581.
- **Why the H100 pods:** those four species shared their gh200 GPU with another job and ran at half speed. On the H100s
  they ran from step 0 in 1.4–1.7 h each. The four gh200 runs were stopped after the H100 copies passed the checks below.
- **Pod copies:** the controllers took sha256 sums on the pod, copied the files back and ran `sha256sum -c` on gh200.
  A pod was deleted only after that check passed. All 12 pods were deleted.
- **Checkpoints:** `mlmd_polar.py` now saves the full integrator state every `--ckpt-s` (default 3600 s), and a rerun
  resumes from it.
  - Test: a run stopped and resumed twice matches an unbroken run to 2e-6 Å in positions after 1,000 steps, which is
    float32 GPU noise.
  - No production run needed a resume.
- **QA:**
  - 672 of 672 replicas are intact (Rule B1).
  - |NVE drift| ≤ 0.06 meV/atom.
  - Mean T_nve is 294 / 592 / 887 K.
  - The only bond-graph flags are transient C–H stretches past the 1.2× covalent cutoff at 900 K (up to 1.41 Å).
    There are no H hops, no H₂ and no ring changes, and the methyl neutrals show the same rate.
- **Bands** (L16 medians, km/mol):

  | | 300 K | 600 K | 900 K |
  |---|---|---|---|
  | 3.3_b | 496 | 438 | 334 |
  | 3.4_b | 11 | 57 | 148 |

  L5 agrees within 1–2 %.

## 2. Results

![dA of the aromatic neutrals against N_C](figures/arom_dA_vs_NC.png)

The two ways of writing ΔA give different verdicts. Both are correct, and the second is the one that matters for
Phases 2–3.

### 2.1 §9.2 space: the methyl-derived neutral ΔA holds

In §9.2 space, ΔA = 3.4_b − W, where W is the v5-table 3.3 µm wing. The sticks are ref sticks (the v8 modes with polar_v7
intensities, × 0.9578), the same stick set as the 39-methyl fit.

| T | aromatic-neutral fit (Huber) | robust σ | 39-methyl fit (§9.2) | aromatic − methyl fit, median | cation fit (§9.2) |
|---|---|---|---|---|---|
| 300 K | +0.3 + 0.082·N_C | 1.6 | −7.2 + 0.08·N_C | +7.7 | −5.3 + 0.40·N_C |
| 600 K | −9.0 + 0.784·N_C | 3.7 | −8.6 + 0.70·N_C | +3.4 | −14.4 + 0.84·N_C |
| 900 K | +1.1 + 1.188·N_C | 5.1 | −0.8 + 1.22·N_C | −0.1 | −29.3 + 1.56·N_C |

- **Slopes:** they match the methyl-derived ones. The offsets are within the methyl fit's robust σ of 6.7–9.0 km/mol.
- **s_CH3:** pinning ΔA on the aromatic fit instead gives 0.79 / 0.77 / 0.67 for the 39 gap-fill methyl neutrals (LSQ
  through 0), against 0.82 / 0.78 / 0.67. The Phase 1 §9.2 conclusion stands.
- **Against the cations (at N_C = 50):** the neutral background is a little smaller at 300 and 600 K (4 / 30 against
  15 / 28 km/mol). It is the same at 900 K (60 against 49) with a smaller intercept.
- **L5** gives the same numbers to within 0.5 km/mol.

### 2.2 Rules space: the shipped table's neutral ΔA is about 15 km/mol too high

The rules space is `d1/tdep_rules_aliph_v1.csv`, which `emission.py` uses. The forward model routes every C–H stick to
3.3_arom, with the mean q0 CH3/CH2 rule (exactly as `emission.aliph_params`), g = scale300 × the strength rule, a
Lorentzian and the MLMD baseline. "Needed" means the MLMD integral minus these forward lines.

| T | ΔA needed, median | table d0 + d1·N_C, median | needed − table | Huber fit of needed | table d0, d1 |
|---|---|---|---|---|---|
| 300 K | +0.4 | +18.0 | −17.3 (σ 5.8) | +0.6 − 0.005·N_C | +7.6, 0.193 |
| 600 K | +33.9 | +50.7 | −15.2 (σ 5.5) | −8.4 + 0.784·N_C | +8.8, 0.758 |
| 900 K | +89.0 | +109.0 | −14.7 (σ 15.2) | +2.8 + 1.647·N_C | −10.5, 2.316 |

- **3.4_b closure with the table's ΔA:** the forward model gives 2.52 / 1.27 / 1.10 × the MLMD (median). Without ΔA it
  gives 0.97 / 0.51 / 0.46.
- **Cause:** the table's q0 d0 carried ±28–52 km/mol. It came from a joint fit in which d0 and the CH3/CH2 sub-band
  strengths trade off, and nothing pinned it. The offset is nearly constant at about −15 km/mol, so it is mostly d0.
- **Window shape is also off at 600–900 K:**
  - Needed ΔA sits 60–75 % in P3 (2940–2990 cm⁻¹). The table splits it by the D1 cation shape φ, which puts 26–51 % in P3:

    | T | needed P1 / P2 / P3 | φ (D1 cations) |
    |---|---|---|
    | 600 K | 0.08 / 0.18 / 0.75 | 0.51 / 0.23 / 0.26 |
    | 900 K | 0.08 / 0.32 / 0.60 | 0.25 / 0.24 / 0.51 |

  - At 300 K the needed total is about 0, so it has no meaningful shape.
- **The 3.3 µm rule is fine.** 3.3_b closes at 0.98 / 0.96 / 1.02 (median), so the mean CH3/CH2 3.3_arom rule is right
  for aromatic neutrals. A rule fitted on the aromatic neutrals themselves (§3) is close to that mean:

  | | aromatic-neutral fit | CH3/CH2 mean |
  |---|---|---|
  | position | −5.75 cm⁻¹/100 K | −5.86 |
  | scale300 | 1.02 | 0.99 |
  | strength | −1.9 %/100 K | −1.9 % |

- **PAHdb sticks** (as `emission.py` sees them, moved to the 0.9578 axis) agree:
  - needed − table is −16 / −12 / −9 km/mol, and the needed shape is the same.
  - 3.3_b closes at 0.89–0.92. That is the intensity scale: the polar_v7 C–H stretch sum is 1.08 × PAHdb's (median,
    p16–p84 0.98–1.22). It is not a rule failure.
  - In §9.2 space with unshifted PAHdb sticks, W is smaller (PAHdb's C–H sticks sit about 6 cm⁻¹ higher). The
    aromatic − methyl-fit difference becomes +9 / +11 / +23 km/mol. The ref-stick row of §2.1 is the like-for-like
    comparison.

## 3. Rules refit with the aromatic neutrals (v2 candidate, not adopted)

`d1/aliph_rules_fit.py --arom-neutral <dir>` adds the 28 species as q0 carrier `arom`, which pins the q0 ΔA as the D1
cations pin q1. It also makes φ per charge: q0 takes the aromatic-neutral shape where the aromatic residual is at least
5 km/mol per species, and the D1 shape otherwise (300 K).

- **Without the option** the output is byte-identical to the committed `d1/tdep_rules_aliph_v1.csv`.
- **The committed table is unchanged.** The candidate is in `results/tdep_rules_aliph_v2cand_{L16,L5}.csv`.

**Window totals (L16):** the closure is forward/MLMD median. The L5 ΔA agrees within about 1–2 km/mol + 0.05·N_C.

| | 300 K | 600 K | 900 K |
|---|---|---|---|
| q0 ΔA, v1 | 7.6 + 0.19·N_C | 8.8 + 0.76·N_C | −10.5 + 2.32·N_C |
| q0 ΔA, candidate | 3.0 + 0.13·N_C | −0.7 + 0.59·N_C | −3.3 + 1.80·N_C |
| aromatic neutrals, 3.4_b, v1 → candidate | 2.52 → 1.86 | 1.27 → 0.99 | 1.10 → 0.99 |
| neutral CH3, 3.4_b, v1 → candidate | 1.08 → 1.00 | 1.09 → 0.95 | 1.09 → 1.03 |
| neutral CH2, 3.4_b, v1 → candidate | 0.96 → 0.94 | 1.00 → 0.95 | 1.00 → 0.99 |
| 3.3_b, all q0 carriers | 0.99–1.01 | 0.99–1.01 | 1.01–1.04 |

- **What improves:**
  - the aromatic neutrals close at 600 and 900 K;
  - the v1 "neutral CH3 +8–9 %" offset (`tdep_rules_aliph_v1.md`) goes away;
  - q1 is unchanged.
- **What does not:**
  - **Aromatic neutrals at 300 K** are still 1.86×, about +10 km/mol on 11. The joint fit with the aliphatic species and
    the D1 shape does not reach zero there.
  - **CH3 sub-windows** get worse: P1 goes from 1.11 to 0.60 at 600 K, and P3 is 1.16–1.20.
  - **Sub-band strengths** are not robust. CH3_hi g is 1.46 at 600 K and 0.49 at 900 K, it still moves between
    iterations 4 and 5, and L5 gives 1.61 at 600 K. Once φ puts most of ΔA in P3, dA_P3 and CH3_hi are nearly
    degenerate. Only the window totals of the candidate should be quoted.
- **Candidate q0 `arom` rows:** the candidate table has new q0 `arom` rows (the aromatic-neutral 3.3_arom rule).
  `emission.py` does not read them; it uses the CH3/CH2 mean for q0 aromatic species, which §2.2 shows is adequate.

## 4. Open items (for the coordinator)

1. **Fix the neutral ΔA in the table.** Options:
   - adopt the candidate's window totals;
   - keep v1 and set q0 d0 from the aromatic neutrals;
   - accept the bias. It is +15 km/mol in 3.4_b, 5–12 % of a methyl neutral's 3.4_b (130 / 199 / 298 km/mol) and more than
     the whole 3.4_b of an aromatic neutral at 300 K.
2. **Choose the window shape for neutral ΔA.** The D1 cation φ is wrong for neutrals at 600–900 K, where the need is
   mostly P3. Putting the aromatic-neutral shape into the joint fit makes CH3_hi and dA_P3 degenerate.
3. **Re-run Phase 2/3 only after a decision.** The v2b gates used the v1 table, so the neutral rows of S2/S3 carry this
   bias in their aromatic and methyl populations.

## 5. Decision (coordinator 2026-12-14 11:18): `tdep_rules_aliph_v2.csv`

The coordinator chose a two-stage fit that pins q0 on the aromatic neutrals:
- step B1 fits dA_P1..P3 on the 28 aromatic neutrals alone;
- step B2 fits the CH3 and CH2 g with dA fixed;
- q1 is unchanged.

This answers open items 1 and 2. The table, its derivation and its closure are in `d1/tdep_rules_aliph_v2.md`. The
inputs are `results/rules_v2_*` and `results/tdep_rules_aliph_v2_L5.csv`, and the code is commit `0907c67`.

q0 3.4_b closure at 300 / 600 / 900 K:

| q0 carrier | v2 | v1 |
|---|---|---|
| aromatic | 0.97 / 0.89 / 0.98 | 2.52 / 1.27 / 1.10 |
| CH3 | 0.97 / 0.95 / 0.97 | 1.08 / 1.09 / 1.09 |
| CH2 | 0.92 / 0.97 / 0.98 | 0.96 / 1.00 / 1.00 |

Item 3, the Phase 2–3 rerun on v2, is in `reports/spherex_s1_phase23/README.md` §6.
