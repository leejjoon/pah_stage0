# SPHEREx Stage 1 gap-fill DFT (SPHEREX_STAGE1_PLAN Phase 0/1): B3LYP/6-31G* (6D, (99,590) grid, b3lypg = VWN3 as
# PAHdb and d1/triplet_freq.py) geometry optimisation (ASE BFGS) and analytic harmonic frequencies + IR intensities for
# one molecule given as xyz. RKS for mult 1 (gpu4pyscf.properties.ir), UKS otherwise (d1/uks_ir.py).
#   python aliph_dft.py START.xyz OUT.json --charge Q --mult M [--fmax 0.02] [--max-steps 200]
# SCF: conv_tol 1e-9 during the optimisation (forces are good to ~1e-5 Ha/bohr, far below fmax), 1e-11 at the final
# geometry before the Hessian (as triplet_freq.py). Each SCF starts from the previous density and falls back to
# second-order (Newton) SCF when DIIS fails; still unconverged -> hard stop.
# Minimum check: the start is displaced at random (--jitter, sigma 0.005 A, fixed seed; 0.03 A gave 5-10 eV/A start
# forces and ~10-60 % more BFGS steps, and the xTB-checked starts are already off the symmetric saddles) to break the mirror symmetry
# of the planar-built geometries; if the final frequencies still contain one below -50 cm^-1 (--imag-cut) that is not
# a methyl torsion, the geometry is moved 0.15 A along that mode and re-optimised, at most twice (--max-follow), and
# the following stops if a round did not lower the energy (imag_suspect); `passes` records each round. Methyl
# torsions (>= 75 % of the mass-weighted mode on CH3 atoms) are not followed: on the VESSL smoke test
# C22H12_2347_M2_q1 they came out at -82i/-77i, the finite-difference curvature was also negative but the energy
# moved by < 4e-6 Ha (near-free rotors, flat to the convergence noise), and following them twice raised the energy;
# they are listed in passes[].methyl_torsion_imag. The coarse default CPHF grid of GPU4PySCF ((50,194) SG-1) was ruled
# out as the cause: the full (99,590) CPHF grid gave identical frequencies (d1/aliph_hess_gridtest.py).
# Restart: the current geometry is written to OUT.cur.xyz at every optimisation step; a rerun starts from it (BFGS
# Hessian is rebuilt, so a restart costs a few extra steps, not the whole optimisation).
# Run with CUPY_ACCELERATORS=cub (cuTENSOR elementwise routes fail in the UHF CPHF for C84+, Hangang job 1294335).
# OUT.json: inputs, energies, <S^2> (UKS), SCF fallbacks, steps, timings, final geometry (Angstrom), dipole (Debye),
# Mulliken charges, frequencies (cm^-1, unscaled), intensities (km/mol). OUT.hess.npy: the Cartesian Hessian
# (Ha/bohr^2, shape natm,natm,3,3).
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HARTREE_EV, BOHR_A = 27.211386245988, 0.529177210903


def read_xyz(path):
    with open(path) as f:
        n = int(f.readline()); f.readline()
        rows = [f.readline().split() for _ in range(n)]
    return [r[0] for r in rows], np.array([[float(x) for x in r[1:4]] for r in rows])


def write_xyz(path, sym, pos, comment=""):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(f"{len(sym)}\n{comment}\n")
        for s, p in zip(sym, pos):
            f.write(f"{s} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}\n")
    os.replace(tmp, path)


class SCF:
    def __init__(self, sym, charge, mult):
        self.sym, self.q, self.m = sym, charge, mult; self.dm = None; self.fallbacks = 0; self.n = 0

    def run(self, pos, conv_tol):
        from pyscf import gto
        from gpu4pyscf import dft
        mol = gto.M(atom=list(zip(self.sym, pos)), basis="6-31g*", charge=self.q, spin=self.m - 1, unit="Angstrom",
                    cart=True, verbose=3)
        mf = (dft.RKS if self.m == 1 else dft.UKS)(mol)
        mf.xc = "b3lypg"; mf.conv_tol = conv_tol; mf.max_cycle = 200; mf.grids.atom_grid = (99, 590)
        mf.kernel(dm0=self.dm); self.n += 1
        if not mf.converged:
            self.fallbacks += 1
            mf = mf.newton(); mf.kernel(mf.mo_coeff, mf.mo_occ)
            if not mf.converged:
                raise RuntimeError(f"SCF not converged even with Newton (SCF call {self.n})")
        self.dm = mf.make_rdm1()
        return mf


def limit_cphf_memory(frac):
    """GPU4PySCF 1.9.2 sizes the Hessian CPHF atom blocks from 30-50 % of the free GPU memory (hessian/uhf.py,
    rhf.py solve_mo1) but does not count the Krylov subspace it then builds: C90H24_6503_M1_q1 (114 atoms, nao 1398,
    80-atom block) ran out of memory on an 80 GB H100 in uhf.solve_mo1 -> krylov (VESSL 2026-11-30). Show the solver
    only `frac` of the free memory, so it uses smaller atom blocks (more Krylov solves, same result)."""
    import gpu4pyscf.hessian.uhf as U, gpu4pyscf.hessian.rhf as R
    for mod in (U, R):
        orig = mod.get_avail_mem
        mod.get_avail_mem = lambda orig=orig: int(orig() * frac)


def methyl_atoms(sym, pos):
    """Indices of the atoms of CH3 groups (C with three H within 1.2 A, plus those H)."""
    P = np.asarray(pos); D = np.linalg.norm(P[:, None] - P[None], axis=2); out = []
    for i, s in enumerate(sym):
        if s == "C":
            hs = [j for j in range(len(sym)) if sym[j] == "H" and D[i, j] < 1.2]
            if len(hs) == 3:
                out += [i] + hs
    return out


def optimise(scf, pos, fmax, max_steps, logfile, curxyz):
    from ase import Atoms
    from ase.optimize import BFGS
    from ase.calculators.calculator import Calculator, all_changes

    class Calc(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            Calculator.calculate(self, atoms, properties, system_changes)
            mf = scf.run(self.atoms.positions, 1e-9)
            g = mf.nuc_grad_method().kernel()
            g = g.get() if hasattr(g, "get") else g
            self.results = {"energy": float(mf.e_tot) * HARTREE_EV, "forces": -np.asarray(g) * HARTREE_EV / BOHR_A}
            write_xyz(curxyz, scf.sym, self.atoms.positions, f"E={mf.e_tot:.10f} Ha")
    at = Atoms(scf.sym, positions=pos); at.calc = Calc()
    opt = BFGS(at, logfile=logfile)
    conv = opt.run(fmax=fmax, steps=max_steps)
    return bool(conv), at.positions.copy(), opt.nsteps


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("xyz"); ap.add_argument("out")
    ap.add_argument("--charge", type=int, required=True); ap.add_argument("--mult", type=int, required=True)
    ap.add_argument("--fmax", type=float, default=0.02); ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--jitter", type=float, default=0.005, help="Gaussian sigma (A) added to the start geometry")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--imag-cut", type=float, default=50.0, help="follow imaginary modes below -this (cm^-1)")
    ap.add_argument("--max-follow", type=int, default=2); ap.add_argument("--follow-step", type=float, default=0.15)
    ap.add_argument("--cphf-mem-frac", type=float, default=None,
                    help="fraction of free GPU memory the Hessian CPHF block sizing sees (default 0.3 for >= 105 atoms)")
    a = ap.parse_args()
    sym, pos0 = read_xyz(a.xyz)
    cur = a.out + ".cur.xyz"
    restarted = os.path.exists(cur)
    pos = read_xyz(cur)[1] if restarted else pos0
    res = dict(job=os.path.basename(a.out).replace(".json", ""), start_xyz=a.xyz, charge=a.charge, mult=a.mult,
               natom=len(sym), method="RKS" if a.mult == 1 else "UKS", xc="b3lypg", basis="6-31G* cart",
               grid=[99, 590], fmax=a.fmax, restarted=restarted, cupy_accelerators=os.environ.get("CUPY_ACCELERATORS"))
    import gpu4pyscf, pyscf, cupy
    res.update(versions=dict(gpu4pyscf=gpu4pyscf.__version__, pyscf=pyscf.__version__, cupy=cupy.__version__),
               gpu=cupy.cuda.runtime.getDeviceProperties(0)["name"].decode())
    if not restarted and a.jitter > 0:
        # break mirror symmetry of the (planar-built) start: BFGS keeps a symmetric start symmetric, which left the
        # -CH2-CH2- of C22H12_2347_H2_q0 eclipsed at a saddle point (VESSL smoke test 2026-11-29, 191i cm^-1)
        pos = pos + np.random.default_rng(a.seed).normal(0.0, a.jitter, pos.shape)
    res.update(jitter=a.jitter, seed=a.seed)
    T0 = time.time(); scf = SCF(sym, a.charge, a.mult)
    host = lambda x: x.get() if hasattr(x, "get") else np.asarray(x)
    passes = []
    frac = a.cphf_mem_frac if a.cphf_mem_frac is not None else (0.3 if len(sym) >= 105 else 1.0)
    if frac < 1.0:
        limit_cphf_memory(frac)
    res["cphf_mem_frac"] = frac
    for ipass in range(a.max_follow + 1):
        t = time.time()
        conv, pos, nsteps = optimise(scf, pos, a.fmax, a.max_steps, a.out + ".opt.log", cur)
        if not conv:
            raise RuntimeError(f"optimisation not converged in {nsteps} steps (pass {ipass})")
        t_opt = time.time() - t
        t = time.time(); mf = scf.run(pos, 1e-11); E = float(mf.e_tot)
        if a.mult == 1:
            from gpu4pyscf.properties.ir import eval_ir_freq_intensity
            hobj = mf.Hessian()
            freq, inten = eval_ir_freq_intensity(mf, hobj)      # returns no Hessian; kernel() leaves it in hobj.de
            hess = hobj.de
        else:
            from uks_ir import eval_ir_freq_intensity_uks
            freq, inten, hess = eval_ir_freq_intensity_uks(mf, mf.Hessian())
        hess = host(hess); f = host(freq).ravel(); I = host(inten).ravel()
        # imaginary modes of the mass-weighted Hessian, split into methyl torsions and the rest
        n = len(sym); m = np.asarray(mf.mol.atom_mass_list())
        M = np.repeat(m, 3); Hm = hess.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n) / np.sqrt(np.outer(M, M))
        w, v = np.linalg.eigh(Hm); fw = np.sign(w) * np.sqrt(np.abs(w)) * 5140.484      # cm^-1
        grp = methyl_atoms(sym, pos)
        imag = [k for k in range(len(w)) if fw[k] < -a.imag_cut]
        me_frac = {k: float((v[:, k].reshape(n, 3)[grp] ** 2).sum()) for k in imag}
        torsions = [k for k in imag if me_frac[k] >= 0.75]
        others = [k for k in imag if me_frac[k] < 0.75]
        passes.append(dict(opt_steps=int(nsteps), t_opt=round(t_opt, 1), t_hess_ir=round(time.time() - t, 1), E=E,
                           lowest=round(float(f.min()), 1), n_imag_big=len(imag),
                           methyl_torsion_imag=[round(float(fw[k]), 1) for k in torsions]))
        if not others or ipass == a.max_follow:
            break
        if ipass > 0 and E > passes[-2]["E"] - 2e-6:
            # following the mode did not lower the energy: not a real saddle; stop paying for further Hessians
            res["imag_suspect"] = True
            break
        # saddle point (not a methyl torsion): step along that mass-weighted eigenvector (Cartesian, max 0.15 A)
        k = others[0]; q = (v[:, k] / np.sqrt(M)).reshape(n, 3)
        pos = pos + a.follow_step * q / np.abs(q).max()
        print(f"pass {ipass}: {fw[k]:.1f} cm-1 (methyl share {me_frac[k]:.2f}) -> displaced along this mode", flush=True)
    np.save(a.out.replace(".json", "") + ".hess.npy", hess)
    res.update(passes=passes, opt_steps=sum(p["opt_steps"] for p in passes), t_opt=sum(p["t_opt"] for p in passes),
               t_hess_ir=sum(p["t_hess_ir"] for p in passes), E_opt=E)
    dip = mf.dip_moment(unit="Debye", verbose=0); dip = dip.get() if hasattr(dip, "get") else dip
    chg = mf.mulliken_pop(verbose=0)[1]; chg = chg.get() if hasattr(chg, "get") else chg
    res.update(n_imag=int((f < 0).sum()), lowest=round(float(f.min()), 1), total=round(float(I.sum()), 1),
               ch_share=round(float(I[f > 2700].sum() / I.sum()), 3), freq=f.tolist(), I=I.tolist(),
               dipole_D=np.asarray(dip).tolist(), mulliken=np.asarray(chg).tolist())
    if a.mult != 1:
        res["S2"] = float(mf.spin_square()[0])
    res.update(scf_calls=scf.n, scf_newton_fallbacks=scf.fallbacks, nao=int(mf.mol.nao),
               t_total=round(time.time() - T0, 1), sym=sym, pos=np.asarray(pos).tolist())
    tmp = a.out + ".tmp"; json.dump(res, open(tmp, "w")); os.replace(tmp, a.out)
    print(json.dumps({k: v for k, v in res.items() if k not in ("sym", "pos", "freq", "I", "mulliken")}, indent=1),
          flush=True)


if __name__ == "__main__":
    main()
