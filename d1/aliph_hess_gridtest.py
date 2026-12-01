"""Is the methyl-torsion imaginary frequency of C22H12_2347_M2_q1 (VESSL smoke test 2026-11-29, -82i/-76i) a CPHF-grid
artefact? At the final geometry of a finished aliph_dft.py job: (1) Hessian with GPU4PySCF's default CPHF grid
((50,194) SG-1), (2) Hessian with the CPHF grid = primary grid (99,590), (3) energy curvature along the lowest mode of
(1) by central finite differences (max atom step 0.05 A, conv_tol 1e-11). Prints the lowest frequencies of (1), (2)
and the FD frequency, with timings.
  python aliph_hess_gridtest.py RESULT.json"""
import json, sys, time
import numpy as np
from pyscf import gto
from gpu4pyscf import dft

d = json.load(open(sys.argv[1])); sym, pos = d["sym"], np.array(d["pos"]); q, m = d["charge"], d["mult"]
CONV = 5140.484  # sqrt(Ha / bohr^2 / amu) -> cm^-1


def scf(p, full):
    mol = gto.M(atom=list(zip(sym, p)), basis="6-31g*", charge=q, spin=m - 1, unit="Angstrom", cart=True, verbose=0)
    mf = (dft.RKS if m == 1 else dft.UKS)(mol); mf.xc = "b3lypg"; mf.conv_tol = 1e-11; mf.max_cycle = 200; mf.grids.atom_grid = (99, 590)
    if full:
        mf.cphf_grids.atom_grid = mf.grids.atom_grid; mf.cphf_grids.prune = mf.grids.prune
    mf.kernel()
    if not mf.converged:
        mf = mf.newton(); mf.kernel(mf.mo_coeff, mf.mo_occ)
    assert mf.converged
    return mf


def modes(H, mass):
    n = len(mass); M = np.repeat(mass, 3)
    Hm = H.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n) / np.sqrt(np.outer(M, M))
    w, v = np.linalg.eigh(Hm)
    return np.sign(w) * np.sqrt(np.abs(w)) * CONV, v, w, M


out = {}
for full in (False, True):
    mf = scf(pos, full); t = time.time()
    H = mf.Hessian().kernel(); H = H.get() if hasattr(H, "get") else H
    mass = np.asarray(mf.mol.atom_mass_list())
    f, v, w, M = modes(H, mass)
    key = "full_cphf" if full else "default_cphf"
    out[key] = dict(lowest=f[:9].round(1).tolist(), t_hess=round(time.time() - t, 1))
    print(key, out[key], flush=True)
    if not full:
        v0, w0, M0, E0 = v[:, 0], w[0], M, mf.e_tot
# finite-difference curvature along the lowest mode of the default Hessian
x = (v0 / np.sqrt(M0)).reshape(-1, 3); s = 0.05 / np.abs(x).max()          # s in sqrt(amu)*A
Ep = scf(pos + s * x, False).e_tot; Em = scf(pos - s * x, False).e_tot
s_bohr = s / 0.529177210903
k = (Ep + Em - 2 * E0) / s_bohr ** 2                                      # Ha / (bohr^2 amu)
out["fd"] = dict(freq=round(float(np.sign(k) * np.sqrt(abs(k)) * CONV), 1), dE_plus=Ep - E0, dE_minus=Em - E0,
                 hessian_default_freq=round(float(np.sign(w0) * np.sqrt(abs(w0)) * CONV), 1))
print("fd", out["fd"], flush=True)
json.dump(out, open(sys.argv[1].replace(".json", "") + ".gridtest.json", "w"), indent=1)
