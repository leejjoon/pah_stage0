# DFT atomic polar tensors (APTs, d mu / d R) at stored minima, B3LYP/6-31G* as d1/aliph_dft.py (6D, (99,590) grid,
# b3lypg), always run as UKS (d1/uks_ir.py: a closed-shell molecule run as UKS gives the RKS result). The APT is the
# harmonic dipole surface that d1/aliph_dft.py contracts to IR intensities and throws away; keeping it gives a dipole
# model whose harmonic intensities are DFT by construction (SPHEREx Stage 1 workaround for polar_v7's aliphatic-cation
# intensities, reports/spherex_s1_polar_topup/README.md).
# Output <out>/<job>.apt.npy, shape (natm, 3 [displacement y], 3 [dipole x]) in e (= D/A / 4.80320). Check: the APT
# contracted with the stored Hessian's normal modes must reproduce the stored intensities (printed, and in <job>.apt.json).
#   python dft_apt.py <aliph_dft json> [...] --out DIR [--cphf-mem-frac F]          (container D, one GPU)
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
D_PER_EA, KM = 4.80320471, 42.2561


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("json", nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--cphf-mem-frac", type=float, default=None)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    import cupy
    from pyscf import gto
    from gpu4pyscf import dft
    from uks_ir import atomic_polar_tensor_uks
    from aliph_dft import limit_cphf_memory
    from polar_topup_frames import normal_modes, HA_EV, BOHR_A
    for p in a.json:
        d = json.load(open(p)); job = os.path.basename(p)[:-5]; out = f"{a.out}/{job}.apt.npy"
        if os.path.exists(out):
            print(f"{job}: exists, skipped"); continue
        n = len(d["sym"]); frac = a.cphf_mem_frac or (0.3 if n >= 105 else None)
        if frac:
            limit_cphf_memory(frac)
        t = time.time()
        mol = gto.M(atom=list(zip(d["sym"], d["pos"])), basis="6-31g*", charge=d["charge"], spin=d["mult"] - 1,
                    unit="Angstrom", cart=True, verbose=3)
        mf = dft.UKS(mol); mf.xc = "b3lypg"; mf.conv_tol = 1e-10; mf.max_cycle = 200; mf.grids.atom_grid = (99, 590)
        mf.kernel()
        if not mf.converged:
            mf = mf.newton(); mf.kernel(mf.mo_coeff, mf.mo_occ)
        assert mf.converged, job
        apt = cupy.asnumpy(atomic_polar_tensor_uks(mf, mf.Hessian())).transpose(2, 1, 0)   # (natm, y, x)
        rep = dict(job=job, t=round(time.time() - t, 1), mu_D=(cupy.asnumpy(mf.dip_moment(unit="Debye", verbose=0))).tolist(),
                   mu_D_stored=d.get("dipole_D"), sum_rule=float(np.abs(apt.sum(0) - d["charge"] * np.eye(3)).max()))
        np.save(out, apt)
        hp = p[:-5] + ".hess.npy"
        if os.path.exists(hp):
            H = np.load(hp).transpose(0, 2, 1, 3).reshape(3 * n, 3 * n) * HA_EV / BOHR_A ** 2
            pos0, sm, wn, w2, L = normal_modes(d["sym"], np.array(d["pos"]), H)
            dmu = np.einsum("iyx,iyk->kx", apt.reshape(n, 3, 3) * D_PER_EA, (L / sm[:, None]).reshape(n, 3, -1))
            I = KM * (dmu ** 2).sum(1); Ist = np.array(d["I"])[np.argsort(d["freq"])]
            big = Ist > 1.0
            rep.update(I_sum=float(I.sum()), I_sum_stored=float(Ist.sum()),
                       I_maxrel=float(np.max(np.abs(I[big] - Ist[big]) / Ist[big])) if big.any() else None)
        json.dump(rep, open(out[:-4] + ".json", "w"), indent=1)
        print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
