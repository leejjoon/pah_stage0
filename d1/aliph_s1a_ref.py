# Gate S1a (SPHEREX_STAGE1_PLAN Phase 1): harmonic reference in d1/mode_energy.py's format for a d1/aliph_dft.py
# minimum, so `mode_energy.py analyse` and d1/mlmd_tslopes.py read it unchanged.
# Modes: the aliph_dft.py Hessian (B3LYP/6-31G* 6D, (99,590) grid, analytic) at its optimised geometry, mass-weighted
# with ASE masses (as mode_energy.py ref and the MD), translations and rotations projected out exactly as there.
# IR intensities: central difference (step 0.01 A amu^1/2) of the centre-of-mass dipole along each mode, computed at the
# AIMD level (GPU4PySCF, default grid, density fitting when --df, as d1/aimd_pyscf.py --gpu --df), so the
# reference intensities and the MD dipoles come from the same electronic structure.
#   python aliph_s1a_ref.py <aliph_dft out.json> <ref.npz> [--df]        (container D)
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HA_EV, BOHR_A, D_PER_EA, KM_FACTOR = 27.211386245988, 0.529177210903, 4.80320471, 42.2561


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("json"); ap.add_argument("out")
    ap.add_argument("--df", action="store_true"); a = ap.parse_args()
    from ase import Atoms
    from aimd_pyscf import PySCFCalc
    d = json.load(open(a.json)); sym = d["sym"]; q, mult = int(d["charge"]), int(d["mult"])
    at = Atoms(symbols=sym, positions=np.array(d["pos"])); m = at.get_masses(); n = len(sym)
    pos = at.positions - (m[:, None] * at.positions).sum(0) / m.sum()
    H = np.load(a.json.replace(".json", "") + ".hess.npy")                       # (N, N, 3, 3) Ha/bohr^2
    H = H.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n) * HA_EV / BOHR_A ** 2      # eV/A^2
    H = 0.5 * (H + H.T)
    sm = np.repeat(np.sqrt(m), 3); Hm = H / np.outer(sm, sm)
    T = []
    for i in range(3):
        v = np.zeros((n, 3)); v[:, i] = 1; T.append((v * np.sqrt(m)[:, None]).ravel())
    for i in range(3):
        e = np.zeros(3); e[i] = 1; T.append((np.cross(e, pos) * np.sqrt(m)[:, None]).ravel())
    Q, _ = np.linalg.qr(np.array(T).T); P = np.eye(3 * n) - Q @ Q.T
    w2, L = np.linalg.eigh(P @ Hm @ P)
    keep = np.argsort(np.abs(w2))[6:]; keep = keep[np.argsort(w2[keep])]
    w2, L = w2[keep], L[:, keep]
    w_si = np.sqrt(np.abs(w2) * 1.602176634e-19 / 1.66053906660e-27) * 1e10
    wn = np.sign(w2) * w_si / (2 * np.pi * 2.99792458e10)
    print("lowest frequencies (cm^-1):", np.round(wn[:4], 1).tolist(),
          "| max |dwn| vs aliph_dft.py:", round(float(np.abs(np.sort(wn) - np.sort(d["freq"])).max()), 2), flush=True)
    calc = PySCFCalc(q, mult, cart=True, gpu=True, df=a.df)
    at0 = Atoms(symbols=sym, positions=pos)

    def dip(p):
        at0.positions = p; r = calc.compute(at0); return r["dipole"] * D_PER_EA       # Debye about the COM
    r0 = calc.compute(at0); e0 = r0["energy"] / HA_EV; s2 = r0["s2"]
    gmax = float(np.abs(r0["forces"]).max())
    h = 0.01; dmu = []; t0 = time.time()
    for k in range(L.shape[1]):
        dd = (L[:, k] / sm).reshape(n, 3) * h
        dmu.append((dip(pos + dd) - dip(pos - dd)) / (2 * h))
    dmu = np.array(dmu); I = KM_FACTOR * (dmu ** 2).sum(1)
    print(f"dipole derivatives: {time.time() - t0:.0f} s; total IR {I.sum():.1f} km/mol (aliph_dft.py analytic "
          f"{sum(d['I']):.1f}); max |F| at the minimum at this level {gmax * 1000:.1f} meV/A", flush=True)
    np.savez(a.out, symbols=np.array(sym), masses=m, pos=pos, e0=e0, s2=s2, w2=w2, wn=wn, L=L, dmu=dmu, I=I,
             charge=q, mult=mult, gmax=gmax / HA_EV * BOHR_A,
             method="modes: aliph_dft.py B3LYP(VWN3)/6-31G* 6D (99,590); dipoles: GPU4PySCF default grid"
             + (" DF" if a.df else ""))


if __name__ == "__main__":
    main()
