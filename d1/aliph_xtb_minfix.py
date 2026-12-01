"""Move the gap-fill start geometries (d1/aliph_gapfill_v1/xyz/*_q0.xyz) off symmetric saddle points before DFT.
The v1 builds are planar-symmetric; B3LYP BFGS keeps that symmetry and stopped at a saddle point (-CH2-CH2- eclipsed,
191i cm^-1, VESSL smoke test 2026-11-29), and a second DFT optimisation + Hessian round tripled the job cost.
For each molecule: GFN2-xTB (tblite, neutral singlet, as aliph_build.py) seeded random displacement (sigma 0.03 A),
BFGS fmax 0.01 eV/A, finite-difference Hessian (ase Vibrations, delta 0.01 A); while the lowest frequency is below
-CUT cm^-1 (default 20), step 0.15 A along that mode and re-optimise (at most 4 rounds). The carbon/hydrogen bond graph
must stay that of the v1 start. Writes OUTDIR/<name>_q0.xyz and _q1.xyz (same geometry) and OUTDIR/minfix_v1.csv.
Env: /var/tmp/jjlee-pah/mamba/xtb/bin/python (tblite, ase).
  OMP_NUM_THREADS=1 python d1/aliph_xtb_minfix.py d1/aliph_gapfill_v1/xyz OUTDIR [--procs 48]"""
import argparse, csv, glob, os, sys, tempfile
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from profile_xyz import bonds  # noqa: E402

CUT = 20.0


def read_xyz(p):
    with open(p) as f:
        n = int(f.readline()); c = f.readline().rstrip("\n")
        r = [f.readline().split() for _ in range(n)]
    return [x[0] for x in r], np.array([[float(v) for v in x[1:4]] for x in r]), c


def graph(sym, pos):
    nb = bonds([(s, *p) for s, p in zip(sym, pos)])
    return sorted((i, j) for i in range(len(sym)) for j in nb[i] if i < j)


def lowest_mode(at):
    from ase.vibrations import Vibrations
    with tempfile.TemporaryDirectory() as d:
        v = Vibrations(at, name=os.path.join(d, "vib"), delta=0.01); v.run()
        e = v.get_energies(); f = np.where(np.iscomplex(e), -np.abs(e), e.real) * 8065.544
        k = int(np.argmin(f)); mode = v.get_mode(k)
    return float(f[k]), mode, sorted(f)[:8]


def fix(path):
    from ase import Atoms
    from ase.optimize import BFGS
    from tblite.ase import TBLite
    name = os.path.basename(path).replace("_q0.xyz", "")
    sym, pos0, comment = read_xyz(path)
    g0 = graph(sym, pos0)
    at = Atoms(sym, positions=pos0 + np.random.default_rng(0).normal(0, 0.03, pos0.shape))
    at.calc = TBLite(method="GFN2-xTB", verbosity=0, charge=0, multiplicity=1)
    hist = []
    for rnd in range(5):
        ok = BFGS(at, logfile=None).run(fmax=0.01, steps=1000)
        f0, mode, low = lowest_mode(at)
        hist.append(round(f0, 1))
        if f0 >= -CUT or rnd == 4:
            break
        at.positions = at.positions + 0.15 * mode / np.abs(mode).max()
    E = at.get_potential_energy()
    at0 = Atoms(sym, positions=pos0); at0.calc = TBLite(method="GFN2-xTB", verbosity=0, charge=0, multiplicity=1)
    BFGS(at0, logfile=None).run(fmax=0.01, steps=1000); E0 = at0.get_potential_energy()
    same = graph(sym, at.positions) == g0
    return dict(name=name, opt_ok=bool(ok), rounds=len(hist), lowest_hist=" ".join(map(str, hist)), final_lowest=hist[-1],
                minimum=hist[-1] >= -CUT, graph_kept=same, dE_vs_v1_kcal=round((E - E0) * 23.0605, 3),
                planarity_z_ptp=round(float(np.ptp(at.positions[:, 2] - at.positions[:, 2].mean())), 3),
                comment=comment, pos=at.positions.tolist(), sym=sym)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("indir"); ap.add_argument("outdir")
    ap.add_argument("--procs", type=int, default=48); a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.indir, "*_q0.xyz")))
    with Pool(a.procs) as p:
        rows = p.map(fix, files, chunksize=1)
    for r in rows:
        for q in (0, 1):
            with open(os.path.join(a.outdir, f"{r['name']}_q{q}.xyz"), "w") as f:
                c = r["comment"].replace("q=0", f"q={q}").replace("mult=1", f"mult={1 if q == 0 else 2}")
                f.write(f"{len(r['sym'])}\n{c}; xTB minimum check (aliph_xtb_minfix.py) lowest {r['final_lowest']} cm-1\n")
                for s, x in zip(r["sym"], r["pos"]):
                    f.write(f"{s} {x[0]:.6f} {x[1]:.6f} {x[2]:.6f}\n")
    keys = [k for k in rows[0] if k not in ("pos", "sym", "comment")]
    with open(os.path.join(a.outdir, "minfix_v1.csv"), "w") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    n_min = sum(r["minimum"] for r in rows); n_g = sum(r["graph_kept"] for r in rows)
    print(f"{len(rows)} molecules: minimum {n_min}, graph kept {n_g}, needed >1 round {sum(r['rounds'] > 1 for r in rows)}")
    for r in rows:
        print(r["name"], r["lowest_hist"], r["dE_vs_v1_kcal"], r["graph_kept"], r["planarity_z_ptp"])


if __name__ == "__main__":
    main()
