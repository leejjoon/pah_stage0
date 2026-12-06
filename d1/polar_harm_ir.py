# polar_v7 top-up diagnostic (SPHEREx Stage 1, after Gate S1a): harmonic IR intensities of a PolarMACE dipole model
# along the DFT normal modes of d1/aliph_dft.py minima, against the analytic DFT intensities of the same modes.
# Only the dipole model enters: geometry, Hessian and modes are the DFT ones (B3LYP/6-31G* 6D, (99,590) grid), so
# force-model frequency errors do not move intensity between bands.
#   python polar_harm_ir.py <aliph_dft out.json ...> --dipole polar.model --out res.json [--h 0.01]   (container B)
# Modes: Hessian (.hess.npy, Ha/bohr^2) mass-weighted with ASE masses, translations/rotations projected out (as
# d1/aliph_s1a_ref.py); paired with the json's frequencies in sorted order (checked: max |dwn| reported).
# Model intensities: central differences (step h A amu^1/2) of the model dipole about the isotopic-mass COM (as the
# labels, mlmd_polar.py), float64, evaluated in batches of disjoint graphs (mlmd_polar.Graphs; checked once against
# the ASE calculator).
# Groups (scaled axis x0.9578): C-H stretch modes above 2700 cm^-1 split by the sp3-H share of their H motion
# (aliphatic > 0.5, else aromatic); 6.2 = 1500-1700, 7.7 = 1150-1500, 11.2 = 860-930 cm^-1; total. Per molecule:
# summed DFT and model intensity per group, their ratio, and the aliphatic share of the C-H stretch intensity.
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HA_EV, BOHR_A, D_PER_EA, KM_FACTOR, SCALE = 27.211386245988, 0.529177210903, 4.80320471, 42.2561, 0.9578
ISO = {1: 1.00782503, 6: 12.0}
BANDS = {"6.2": (1500, 1700), "7.7": (1150, 1500), "11.2": (860, 930)}


def modes(d, hess):
    from ase import Atoms
    sym = d["sym"]; at = Atoms(symbols=sym, positions=np.array(d["pos"])); m = at.get_masses(); n = len(sym)
    pos = at.positions - (m[:, None] * at.positions).sum(0) / m.sum()
    H = np.load(hess).transpose(0, 2, 1, 3).reshape(3 * n, 3 * n) * HA_EV / BOHR_A ** 2
    H = 0.5 * (H + H.T); sm = np.repeat(np.sqrt(m), 3); Hm = H / np.outer(sm, sm)
    T = []
    for i in range(3):
        v = np.zeros((n, 3)); v[:, i] = 1; T.append((v * np.sqrt(m)[:, None]).ravel())
    for i in range(3):
        e = np.zeros(3); e[i] = 1; T.append((np.cross(e, pos) * np.sqrt(m)[:, None]).ravel())
    Q, _ = np.linalg.qr(np.array(T).T); P = np.eye(3 * n) - Q @ Q.T
    w2, L = np.linalg.eigh(P @ Hm @ P)
    keep = np.argsort(np.abs(w2))[6:]; keep = keep[np.argsort(w2[keep])]; w2, L = w2[keep], L[:, keep]
    wn = np.sign(w2) * np.sqrt(np.abs(w2) * 1.602176634e-19 / 1.66053906660e-27) * 1e10 / (2 * np.pi * 2.99792458e10)
    return at, pos, sm, wn, L


def sp3_share(sym, pos, L):
    n = len(sym); D = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    nb = [sum(1 for j in range(n) if j != i and D[i, j] < (1.2 if "H" in (sym[i], sym[j]) else 1.75)) for i in range(n)]
    C = [i for i in range(n) if sym[i] == "C"]; Hs = [j for j in range(n) if sym[j] == "H"]
    sp3 = [j for j in Hs if nb[min(C, key=lambda i: D[i, j])] == 4]
    w = (L.reshape(n, 3, -1) ** 2).sum(1)
    return w[sp3].sum(0) / np.maximum(w[Hs].sum(0), 1e-30)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("jsons", nargs="+"); ap.add_argument("--dipole", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--h", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    from mace.calculators import MACECalculator
    import torch
    import polar_fastgraph; polar_fastgraph.install()
    from mlmd_polar import Graphs
    torch.set_default_dtype(torch.float64)                                      # Graphs' template batch dtype = model's
    dc = MACECalculator(model_paths=a.dipole, device="cuda", default_dtype="float64", model_type="PolarMACE")
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for f in a.jsons:
        job = os.path.basename(f)[:-5]
        if job in res:
            continue
        d = json.load(open(f)); q, mult = int(d["charge"]), int(d["mult"])
        at, pos, sm, wn, L = modes(d, f[:-5] + ".hess.npy"); n = len(at); sym = at.get_chemical_symbols()
        fj = np.array(d["freq"]); Id = np.array(d["I"])[np.argsort(fj)]; dwn = float(np.abs(np.sort(fj) - wn).max())
        miso = np.array([ISO[z] for z in at.numbers]); t0 = time.time()
        disp = (L.T / sm).reshape(-1, n, 3) * a.h                                  # (3N-6, N, 3)
        geo = np.concatenate([pos[None] + disp, pos[None] - disp])                 # + then -
        geo = geo - (miso[None, :, None] * geo).sum(1, keepdims=True) / miso.sum()
        mu = []
        for s in range(0, len(geo), a.batch):                                      # disjoint-graph batches (mlmd_polar.Graphs)
            x = torch.tensor(geo[s:s + a.batch], dtype=torch.float64, device="cuda")
            G = Graphs(dc, at, len(x), q, mult, "cuda")
            with torch.no_grad():
                mu.append(dc.models[0](G.set(x), training=False, compute_force=False)["dipole"].double().cpu().numpy())
        mu = np.concatenate(mu) * D_PER_EA; K = L.shape[1]
        dmu = (mu[:K] - mu[K:]) / (2 * a.h)
        if not res:                                                                # once: batched == ASE calculator
            b = at.copy(); b.calc = None; b.positions = geo[0]; b.info.update(charge=q, spin=mult)
            ref0 = np.asarray(dc.get_property("dipole", b)) * D_PER_EA
            print(f"check: batched vs calculator dipole {np.abs(ref0 - mu[0]).max():.2e} D", flush=True)
        Im = KM_FACTOR * (dmu ** 2).sum(1); ws = wn * SCALE; f3 = sp3_share(sym, pos, L)
        grp = {"CH_aliph": (ws > 2700) & (f3 > 0.5), "CH_arom": (ws > 2700) & (f3 <= 0.5), "total": ws > -1e9}
        grp.update({k: (ws >= lo) & (ws < hi) for k, (lo, hi) in BANDS.items()})
        r = dict(charge=q, n_atoms=n, n_C=sym.count("C"), max_dwn=dwn, n_imag=int((wn < 0).sum()), seconds=time.time() - t0)
        for k, s in grp.items():
            r[f"dft_{k}"] = float(Id[s].sum()); r[f"model_{k}"] = float(Im[s].sum())
        chd = r["dft_CH_aliph"] + r["dft_CH_arom"]; chm = r["model_CH_aliph"] + r["model_CH_arom"]
        r["aliph_share_dft"] = r["dft_CH_aliph"] / chd if chd > 0 else None
        r["aliph_share_model"] = r["model_CH_aliph"] / chm if chm > 0 else None
        res[job] = r
        print(f"{job:24s} q{q} {n:3d} at | CH aliph {r['dft_CH_aliph']:7.1f} -> {r['model_CH_aliph']:7.1f} | CH arom "
              f"{r['dft_CH_arom']:7.1f} -> {r['model_CH_arom']:7.1f} | 6.2 {r['dft_6.2']:7.1f} -> {r['model_6.2']:7.1f} | "
              f"11.2 {r['dft_11.2']:6.1f} -> {r['model_11.2']:6.1f} | max dwn {dwn:.2f}", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
