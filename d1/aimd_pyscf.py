# Born-Oppenheimer DFT MD reference for the charged-state MLFF work (committee review B3, part one; docs/plan/
# charged_mlff_plan.md): B3LYP (Gaussian's VWN3, "b3lypg")/6-31G* with PySCF on CPU, the level of the training data.
# It measures the ML approximation error at that level of theory along real DFT dynamics (forces, dipoles, spectra
# and their temperature trends); it does not test classical nuclear dynamics itself.
# Protocol as the MLMD and xTB runs: Maxwell-Boltzmann start at T, Langevin NVT (friction 0.02 per ASE time unit,
# centre of mass fixed), then velocity-Verlet NVE, 0.5 fs; dipole about the centre of mass every 2 steps (1 fs);
# total energy, temperature and <S^2> every 20 steps. Each SCF starts from the previous step's density matrix.
# Basis functions: Cartesian (6D) d functions by default, as Gaussian uses for 6-31G* (and so the training data and
# PAHdb v4); PySCF's own default is spherical (5D). --spherical switches back.
#   python aimd_pyscf.py <xyz> <out.npz> --charge 1 --mult 2 --T 900 --seed 0 [--nvt-ps 2] [--nve-ps 20] [--threads 8]
#   python aimd_pyscf.py <xyz> - --charge 1 --mult 2 --time-steps 10        (seconds per step, then exit)
# --gpu runs the same calculation with GPU4PySCF (container D): same grid (PySCF default, level 3, NWChem pruning)
# and settings; at a 900 K checkpoint geometry GPU and CPU agree to 3e-10 Ha and 8e-6 Ha/bohr, so a trajectory can
# continue on the other engine (the npz records which engine ran which steps, field `engines`). For naphthalene a
# step takes 5.7 s (neutral) / 7.5 s (cation) on an H100 (dipole and <S^2> included), one trajectory per GPU
# (launch-bound: two per GPU gain nothing), against 8.8 / 13 s on 8 Grace threads with the conda-forge PySCF.
# --df uses density fitting (GPU4PySCF/PySCF default JK auxiliary basis). Gate S1a (2026-12-02, SPHEREx Stage 1) on a
# 32-atom cation on one GH200: 3.25 s instead of 11.6 s per step, forces within 0.7 meV/A of the exact-integral ones
# (MACE errors there are 30-90 meV/A); four runs on one GPU at 6.4 s per step each (two: 3.9 s).
# --frames-fs F keeps NVE positions and velocities every F fs (for a normal-mode energy check), off by default.
# --hours H stops cleanly (checkpoint written) after H hours, for Slurm time limits; rerun to continue. SIGTERM
# (a Spot/preemptible VM shutting down, systemd stop, scancel) does the same after the current step, so nothing is lost.
# The npz is rewritten every --ckpt-fs (default 100 fs) with positions, velocities and the step; rerunning the same
# command resumes from it (the NVT thermostat restarts with a fresh random stream). Needs the micromamba env
# /var/tmp/$USER-pah/mamba/dft (pyscf) and ase.
import argparse, os, signal, time
import numpy as np


class PySCFCalc:
    """Minimal ASE calculator: energy, forces and centre-of-mass dipole from PySCF RKS/UKS, density reused."""
    implemented_properties = ["energy", "forces"]

    def __init__(self, charge, mult, basis="6-31g*", xc="b3lypg", conv_tol=1e-9, cart=True, gpu=False, df=False):
        self.q, self.m, self.basis, self.xc, self.tol, self.cart, self.gpu = charge, mult, basis, xc, conv_tol, cart, gpu
        self.df = df
        self.dm = None; self.cycles = 0; self.last = None

    def compute(self, atoms):
        from pyscf import gto
        if self.gpu:
            from gpu4pyscf import dft
        else:
            from pyscf import dft
        from ase.units import Hartree, Bohr
        pos = atoms.positions
        if self.last is not None and np.array_equal(pos, self.last[0]):
            return self.last[1]
        mol = gto.M(atom=list(zip(atoms.get_chemical_symbols(), pos)), basis=self.basis, charge=self.q,
                    spin=self.m - 1, unit="Angstrom", cart=self.cart, verbose=0)
        mf = (dft.RKS if self.m == 1 else dft.UKS)(mol); mf.xc = self.xc; mf.conv_tol = self.tol; mf.max_cycle = 200
        if self.df:
            mf = mf.density_fit()            # PySCF default auxiliary basis for 6-31G* (def2-universal-jkfit)
        n = [0]; mf.callback = lambda env: n.__setitem__(0, n[0] + 1)
        e = mf.kernel(dm0=self.dm)
        if not mf.converged:
            mf = mf.newton(); e = mf.kernel(mf.mo_coeff, mf.mo_occ)   # newton().kernel takes MOs first, not a density
        self.dm = mf.make_rdm1(); self.cycles = n[0] or int(getattr(mf, "cycles", 0))   # GPU4PySCF: no callback
        g = mf.nuc_grad_method().kernel(); g = np.asarray(g.get() if hasattr(g, "get") else g)
        mass = atoms.get_masses(); com = (mass[:, None] * pos).sum(0) / mass.sum()
        mu = mf.dip_moment(unit="Debye", verbose=0); mu = np.asarray(mu.get() if hasattr(mu, "get") else mu)
        mu = mu / 4.80320471 - self.q * com     # e*A about the COM
        s2 = float(mf.spin_square()[0]) if self.m > 1 else 0.0
        res = dict(energy=float(e) * Hartree, forces=-g * Hartree / Bohr, dipole=mu, s2=s2)
        self.last = (pos.copy(), res)
        return res


def make_atoms(xyz, calc):
    from ase.io import read
    from ase.calculators.calculator import Calculator, all_changes

    class Wrap(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            Calculator.calculate(self, atoms, properties, system_changes)
            r = calc.compute(self.atoms); self.results = {"energy": r["energy"], "forces": r["forces"]}

    at = read(xyz); at.calc = Wrap()
    return at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xyz"); ap.add_argument("out")
    ap.add_argument("--charge", type=int, default=0); ap.add_argument("--mult", type=int, default=1)
    ap.add_argument("--T", type=float, default=300.0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nvt-ps", type=float, default=2.0); ap.add_argument("--nve-ps", type=float, default=20.0)
    ap.add_argument("--threads", type=int, default=8); ap.add_argument("--ckpt-fs", type=float, default=100.0)
    ap.add_argument("--time-steps", type=int, default=0, help="time this many MD steps and exit")
    ap.add_argument("--spherical", action="store_true", help="5D d functions (PySCF default) instead of Gaussian's 6D")
    ap.add_argument("--gpu", action="store_true", help="GPU4PySCF instead of PySCF (container D)")
    ap.add_argument("--df", action="store_true", help="density fitting (J and K); see the header")
    ap.add_argument("--hours", type=float, default=0, help="checkpoint and stop after this many hours (0: no limit)")
    ap.add_argument("--tag", default="", help="appended to the engine name in `engines` (e.g. cloud-aarch64)")
    ap.add_argument("--frames-fs", type=float, default=0,
                    help="also keep NVE positions and velocities every this many fs (npz frames_pos/frames_vel; 0: off)")
    a = ap.parse_args()
    from pyscf import lib
    from ase import units
    from ase.constraints import FixCom
    from ase.md.langevin import Langevin
    from ase.md.verlet import VelocityVerlet
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    lib.num_threads(a.threads)
    calc = PySCFCalc(a.charge, a.mult, cart=not a.spherical, gpu=a.gpu, df=a.df); at = make_atoms(a.xyz, calc); at.set_constraint(FixCom())
    dt = 0.5 * units.fs
    n_nvt, n_nve = int(round(a.nvt_ps * 2000)), int(round(a.nve_ps * 2000)); n_tot = n_nvt + n_nve
    ck = int(round(a.ckpt_fs * 2))
    if a.time_steps:
        MaxwellBoltzmannDistribution(at, temperature_K=a.T, rng=np.random.default_rng(a.seed))
        md = VelocityVerlet(at, dt); md.run(1)
        t0 = time.time(); md.run(a.time_steps); s = (time.time() - t0) / a.time_steps
        print(f"{a.xyz} q={a.charge}: {s:.2f} s per step at {a.threads} threads, SCF cycles at the last step "
              f"{calc.cycles}; {s * 2000 / 3600:.2f} h per ps; {s * n_tot / 3600:.0f} h for {n_tot} steps; peak RSS "
              f"{__import__('resource').getrusage(0).ru_maxrss / 2**20:.1f} GB")
        return
    step = 0; mu = np.full((n_nve // 2, 3), np.nan); qa = []; engines = ""
    fr = int(round(a.frames_fs * 2)); nfr = n_nve // fr if fr else 0          # frame k: NVE step (k + 1) * fr
    fpos = np.full((nfr, len(at), 3), np.nan); fvel = np.full((nfr, len(at), 3), np.nan)
    if os.path.exists(a.out):
        z = np.load(a.out); step = int(z["step"]); at.positions = z["positions"]; at.set_velocities(z["velocities"])
        mu[:len(z["dipole"])] = z["dipole"]; qa = [tuple(r) for r in z["qa"]]
        if fr:
            assert "frames_pos" in z.files and int(z["frames_every"]) == fr, "--frames-fs differs from the checkpoint"
            fpos[:len(z["frames_pos"])] = z["frames_pos"]; fvel[:len(z["frames_vel"])] = z["frames_vel"]
        engines = str(z["engines"]) if "engines" in z.files else ("0:PySCF-CPU;" if step else "")
        print(f"resuming {a.out} at step {step} of {n_tot}", flush=True)
    else:
        MaxwellBoltzmannDistribution(at, temperature_K=a.T, rng=np.random.default_rng(a.seed))
    eng = ("GPU4PySCF" if a.gpu else "PySCF-CPU") + (f"@{a.tag}" if a.tag else "")
    if step < n_tot and not engines.endswith(f":{eng};"):
        engines += f"{step}:{eng};"                      # step from which each engine ran
    t0 = time.time(); paused = False; term = []
    signal.signal(signal.SIGTERM, lambda *_: term.append(1))   # finish the step, save, exit

    def save():
        k = max(0, (step - n_nvt) // 2)
        extra = {}
        if fr:
            kf = max(0, (step - n_nvt) // fr)
            extra = dict(frames_pos=fpos[:kf], frames_vel=fvel[:kf], frames_every=fr)   # A, ASE velocity units
        np.savez(a.out + ".tmp.npz", **extra, step=step, positions=at.positions, velocities=at.get_velocities(), dipole=mu[:k],
                 qa=np.array(qa), xyz=a.xyz, charge=a.charge, mult=a.mult, T=a.T, seed=a.seed, nvt_ps=a.nvt_ps,
                 nve_ps=a.nve_ps, dt_fs=1.0, method="B3LYP(VWN3)/6-31G* PySCF " + ("5D" if not calc.cart else "6D") + (" DF" if calc.df else ""),
                 engines=engines, seconds=time.time() - t0)
        os.replace(a.out + ".tmp.npz", a.out)

    while step < n_tot:
        nvt = step < n_nvt
        stop = min(n_nvt if nvt else n_tot, step + ck)
        md = (Langevin(at, dt, temperature_K=a.T, friction=0.02, fixcm=False,
                       rng=np.random.default_rng(a.seed * 1000 + step)) if nvt else VelocityVerlet(at, dt))
        while step < stop:
            if term or (a.hours and time.time() - t0 > a.hours * 3600):
                paused = True; break
            md.run(1); step += 1
            if not nvt and (step - n_nvt) % 2 == 0:
                mu[(step - n_nvt) // 2 - 1] = calc.last[1]["dipole"]
            if fr and not nvt and (step - n_nvt) % fr == 0:
                fpos[(step - n_nvt) // fr - 1] = at.positions; fvel[(step - n_nvt) // fr - 1] = at.get_velocities()
            if step % 20 == 0:
                qa.append((step, at.get_temperature(), at.get_potential_energy() + at.get_kinetic_energy(),
                           calc.last[1]["s2"], calc.cycles))
        save()
        if paused:
            why = "on SIGTERM" if term else f"after {a.hours} h"
            print(f"{a.out}: paused at step {step} of {n_tot} {why}; rerun to continue", flush=True)
            return
    print(f"{a.out}: done, {n_tot} steps in {time.time() - t0:.0f} s this session", flush=True)


if __name__ == "__main__":
    main()
