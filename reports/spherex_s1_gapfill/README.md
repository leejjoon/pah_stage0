# SPHEREx Stage 1: Gate S0 gap-fill DFT (151 jobs) — run record

Job list and selection: `reports/spherex_s1_phase0/README.md` §4 and `gapfill_proposal_v1.csv`. Data:
`data/manifests/aliph_gapfill_dft_v1.yaml` (tarball `aliph_gapfill_dft_v1-2026-12-01.tgz`, README.txt inside).

## Result

- **151/151 jobs complete** (B3LYP/6-31G* opt + analytic IR, unscaled frequencies). 109 have no imaginary mode,
  25 only |f| < 50 cm⁻¹, and 17 methyl variants a CH3 torsion at −50i to −82i cm⁻¹. These are near-free rotors:
  the finite-difference curvature along the mode is negative, but |ΔE| < 4×10⁻⁶ Ha, and following the mode raised
  the energy. The driver records them and does not follow them. Every other imaginary mode below −50 cm⁻¹ was
  followed to a minimum. UKS ⟨S²⟩ ≤ 0.85.
- **Gate S0 is met as planned** (MLFF spin domain, 20–100 C, PAHdb + new):

  | charge | methyl | superH |
  |---|---|---|
  | 0 | **47** | **57** |
  | +1 | **47** | **52** |

  Methyl has only 2 to spare per charge. All methyl jobs finished.
- **Cost:** VESSL $387.61 (user cap $450): 79 jobs on A100, 15 on H100. 57 jobs ran on gh200 GPU 0 at no cost.

## Validation and findings (code: `d1/aliph_dft.py`)

1. **x86 VESSL stack reproduces Hangang.** The C32H18 uid 1741 triplet matches triplet_v1: E to 2×10⁻⁹ Ha,
   frequencies to 0.02 cm⁻¹, intensities to 0.08 km/mol, geometry to 10⁻⁵ Å. The VESSL stack is
   `nvidia/cuda:12.6.3-devel` with pip pins of container D.
2. **Symmetric starts stop at saddles.** The planar-built starts are mirror-symmetric, and BFGS keeps the symmetry.
   C22H12_2347_H2_q0 stopped with an eclipsed –CH2–CH2– at a 191i saddle; the twisted minimum is 4.6 kcal/mol lower.
   - Fix: an xTB Hessian check plus mode-following on all 65 starts (`d1/aliph_xtb_minfix.py`). 12 of 13 H2
     variants and 3 methyl rotors were xTB saddles.
   - The DFT driver also follows any non-methyl mode below −50 cm⁻¹.
3. **Coarse CPHF grid ruled out.** GPU4PySCF 1.9.2 solves the Hessian CPHF on a secondary (50,194) SG-1 grid.
   Using the full (99,590) grid gave identical frequencies and made the Hessian 55% slower
   (`d1/aliph_hess_gridtest.py`), so the default stays.
4. **Out of memory on large cations.** C90H24⁺ (114 atoms) ran out of memory on 80 GB in `uhf.solve_mo1 → krylov`.
   GPU4PySCF's atom-block sizing does not count the Krylov subspace. For ≥105 atoms the driver now shows the
   solver 30% of free memory. The jobs then fit, with the Hessian about 1.5× slower.
5. **Speed.** A100 runs 1.1–1.3× slower than H100 at half the price on VESSL, so it is cheaper per job.
   Measured on H100:
   - UKS C78 cation: 1.5–2.2 h.
   - UKS C90 cation: ~3 h, with the smaller CPHF blocks.

   The Hessian time scales about as nC^2.3, and the job count of the original estimate was right. The H100-hour
   estimate was low at first, but the run came in under the cap on A100 plus gh200.

## Operations notes (for the next campaign)

- The VESSL Cloud CLI is `vesslctl`; the old `vessl` Python CLI rejects VESSL Cloud keys. The login token renews
  for 24 h on use (`vesslctl auth status`).
- `d1/vessl_budget_guard.sh` stops all `pah-aliph-*` jobs at a spend limit.
- Workers resume from `<job>.json.cur.xyz`. Use `aliph_vessl_worker2.sh` on the volume: the first worker looked for
  the wrong restart file name.
- `d1/aliph_local_tail.sh` runs the cheap tail of the shard lists on a local GPU and claims each job on the volume
  first. Its first version checked only running VESSL workers, so three jobs ran on both sides. Now fixed.

## Archive and cleanup (2026-12-01)

- The tarball is in the store, `gh200:~/projects/pah-data/aliph_gapfill_dft_v1-2026-12-01.tgz`, with its sidecar and
  a `SHA256SUMS` line; `sha256sum -c` passes and it is byte-identical to the `/var/tmp` working copy. The z2mini
  mirror copy is still to be pulled from z2mini.
- The VESSL volume `pah-spherex-s1` is deleted, and no VESSL jobs are running.
