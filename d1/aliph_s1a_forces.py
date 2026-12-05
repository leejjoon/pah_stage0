# Gate S1a (SPHEREX_STAGE1_PLAN Phase 1): force-model error of MACE v8 on the thermal geometries of the DFT-AIMD runs,
# paired frame by frame (no sampling noise). Complements the spectral comparison (d1/aliph_s1a_compare.py), whose
# single-trajectory scatter is larger than several of the plan's tolerances.
#   python aliph_s1a_forces.py dft <run.npz ...> --out DIR [--n 60] [--df]        (container D)
#       K evenly spaced saved NVE frames per run (frames_pos of aimd_pyscf.py --frames-fs); B3LYP/6-31G* 6D forces and
#       energies with the AIMD engine (GPU4PySCF, default grid, density fitting with --df); DIR/<run>.frames.npz
#   python aliph_s1a_forces.py score DIR --force v8.model [--json out]          (container B)
#       MACE v8 (head q<charge>) on the same frames: force MAE and RMSE (meV/A) over all atoms and by atom class
#       (aromatic H, sp3 H = H on a 4-coordinate C, C), relative energy error (frame energy minus the run mean, meV/atom).
#       G2's threshold (60 meV/A force MAE on held-out frames) is the yardstick; Phase 0 saw 68-85 meV/A for held-out
#       superH cations at 300-900 K.
import argparse, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HA_EV, BOHR_A = 27.211386245988, 0.529177210903


def classes(sym, P):
    d = np.linalg.norm(P[:, None] - P[None], axis=-1); n = len(sym)
    nb = [sum(1 for j in range(n) if j != i and d[i, j] < (1.2 if "H" in (sym[i], sym[j]) else 1.75)) for i in range(n)]
    cls = []
    for i, s in enumerate(sym):
        if s == "C":
            cls.append("C")
        else:
            c = min((j for j in range(n) if sym[j] == "C"), key=lambda j: d[i, j])
            cls.append("H_sp3" if nb[c] == 4 else "H_arom")
    return np.array(cls)


def dft(a):
    from ase import Atoms
    from aimd_pyscf import PySCFCalc
    os.makedirs(a.out, exist_ok=True)
    for p in a.runs:
        z = np.load(p); out = f"{a.out}/{os.path.basename(p)[:-4]}.frames.npz"
        if os.path.exists(out):
            continue
        P = np.asarray(z["frames_pos"], float); k = np.unique(np.linspace(0, len(P) - 1, a.n).astype(int))
        from ase.io import read
        at = read(str(z["xyz"])); sym = at.get_chemical_symbols()
        calc = PySCFCalc(int(z["charge"]), int(z["mult"]), cart=True, gpu=True, df=a.df)
        F, E, S2 = [], [], []
        for i in k:
            at.positions = P[i]; r = calc.compute(at); F.append(r["forces"]); E.append(r["energy"]); S2.append(r["s2"])
        np.savez(out, sym=np.array(sym), pos=P[k], frame=k, forces=np.array(F), energy=np.array(E), s2=np.array(S2),
                 charge=int(z["charge"]), mult=int(z["mult"]), T=float(z["T"]), run=os.path.basename(p),
                 method="B3LYP(VWN3)/6-31G* 6D GPU4PySCF default grid" + (" DF" if a.df else ""))
        print(f"{out}: {len(k)} frames, max <S^2> {max(S2):.3f}", flush=True)


def score(a):
    from ase import Atoms
    from mace.calculators import MACECalculator
    res = {}; calcs = {}
    for f in sorted(glob.glob(f"{a.dir}/*.frames.npz")):
        z = np.load(f); q = int(z["charge"]); sym = [str(s) for s in z["sym"]]
        if q not in calcs:
            calcs[q] = MACECalculator(model_paths=a.force, device="cuda", default_dtype="float64", head=f"q{q}")
        c = calcs[q]; cls = classes(sym, z["pos"][0])
        Fm, Em = [], []
        for P in z["pos"]:
            at = Atoms(symbols=sym, positions=P); at.info["charge"] = q; at.info["spin"] = int(z["mult"]); at.calc = c
            Fm.append(at.get_forces()); Em.append(at.get_potential_energy())
        Fm, Em = np.array(Fm), np.array(Em); Fd, Ed = z["forces"], z["energy"]
        dF = np.abs(Fm - Fd) * 1000                                            # meV/A, per component
        r = dict(T=float(z["T"]), charge=q, n_frames=len(Fd),
                 mae_all=float(dF.mean()), rmse_all=float(np.sqrt((dF ** 2).mean())),
                 dE_rel_meV_atom=float(np.abs((Em - Em.mean()) - (Ed - Ed.mean())).mean() / len(sym) * 1000))
        for k in ("C", "H_arom", "H_sp3"):
            s = cls == k
            if s.any():
                r[f"mae_{k}"] = float(dF[:, s].mean()); r[f"n_{k}"] = int(s.sum())
        res[str(z["run"])] = r
        print(f"{str(z['run']):34s} T {r['T']:4.0f} q{q}: force MAE all {r['mae_all']:5.1f} (C {r.get('mae_C', 0):5.1f}, "
              f"H_arom {r.get('mae_H_arom', 0):5.1f}, H_sp3 {r.get('mae_H_sp3', 0):5.1f}) meV/A, RMSE {r['rmse_all']:5.1f}; "
              f"rel. energy {r['dE_rel_meV_atom']:.2f} meV/atom", flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("dft"); d.add_argument("runs", nargs="+"); d.add_argument("--out", required=True)
    d.add_argument("--n", type=int, default=60); d.add_argument("--df", action="store_true")
    s = sp.add_parser("score"); s.add_argument("dir"); s.add_argument("--force", required=True); s.add_argument("--json")
    a = ap.parse_args()
    dft(a) if a.cmd == "dft" else score(a)


if __name__ == "__main__":
    main()
