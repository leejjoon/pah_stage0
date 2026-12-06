# polar_v7 top-up (SPHEREx Stage 1, after Gate S1a): normal-mode-displaced frames for the dipole model.
# polar_v7 misses the C-H stretch (and 6.2 um) dipole derivatives of aliphatic cations it was trained on (d1/polar_harm_ir.py,
# in-sample median ratio ~0.5): thermal frames carry 0.01-0.04 D of stretch signal against a 0.07-0.11 D fit residual.
# These frames put the derivative in the data directly: single-mode displacements about a minimum, both signs, labelled
# later with d1/dft_seed_run.py (same settings as every training label).
#   python polar_topup_frames.py dft <aliph_dft out.json ...> --out frames_dir [--seed 11]            (container D)
#       minimum and modes from d1/aliph_dft.py (geometry, .hess.npy Hessian, Ha/bohr^2)
#   python polar_topup_frames.py v8 <min.xyz ...> --charge 1 --force v8.model --out frames_dir         (container B)
#       minimum re-relaxed with MACE v8 (head q<charge>, fmax 1e-3 eV/A) and v8 Hessian (central differences, 0.005 A)
#       for species without a DFT Hessian; only the displacement directions come from v8, the labels are DFT
# Frames per species (<out>/<name>.extxyz, one file per species; info: charge, mult, source, config_type, nm_mode,
# nm_wn (unscaled cm^-1), nm_amp):
#   nm_ref    the minimum itself (not tagged `min`: mlff_dataset.py would treat it as a duplicate minimum)
#   nm_ch     every C-H stretch mode (scaled wavenumber > 2700 cm^-1), +- displacement with largest H displacement
#             CH_AMPS (0.07, 0.14, 0.21 A; harmonic energy ~0.01-0.1 eV, inside the C-H zero-point spread)
#   nm_skel   every mode at 1100-1700 cm^-1 (scaled; 6.2 / 7.7 um region), +- displacement of harmonic energy SKEL_E
#   nm_rand   N_RAND frames with every mode above RAND_WMIN displaced at once, Gaussian with the classical variance
#             kT/omega^2 at RAND_T; frames stretching any bond by more than RAND_MAXDEV are redrawn (linearised soft
#             torsions break bonds; thermal frames already cover them)
# Masses: ASE (as d1/aliph_s1a_ref.py and d1/polar_harm_ir.py); translations / rotations projected out.
import argparse, hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HA_EV, BOHR_A, SCALE, KB = 27.211386245988, 0.529177210903, 0.9578, 8.617333262e-5
CH_AMPS, SKEL_E, SKEL_BAND, N_RAND, RAND_T = (0.07, 0.14, 0.21), 0.10, (1100, 1700), 20, 600.0
RAND_WMIN, RAND_MAXDEV = 300.0, 0.15      # cm^-1 (scaled), A
WN_PER_SQRT = 1e10 * np.sqrt(1.602176634e-19 / 1.66053906660e-27) / (2 * np.pi * 2.99792458e10)  # sqrt(eV/A^2/amu) -> cm^-1


def normal_modes(sym, pos, H):
    """H in eV/A^2 (3N x 3N). Returns centred positions, sqrt-mass vector, wavenumbers (cm^-1), mass-weighted modes."""
    from ase import Atoms
    m = Atoms(symbols=sym, positions=pos).get_masses(); n = len(sym)
    pos = pos - (m[:, None] * pos).sum(0) / m.sum()
    H = 0.5 * (H + H.T); sm = np.repeat(np.sqrt(m), 3); Hm = H / np.outer(sm, sm)
    T = []
    for i in range(3):
        v = np.zeros((n, 3)); v[:, i] = 1; T.append((v * np.sqrt(m)[:, None]).ravel())
    for i in range(3):
        e = np.zeros(3); e[i] = 1; T.append((np.cross(e, pos) * np.sqrt(m)[:, None]).ravel())
    Q, _ = np.linalg.qr(np.array(T).T); P = np.eye(3 * n) - Q @ Q.T
    w2, L = np.linalg.eigh(P @ Hm @ P)
    keep = np.argsort(np.abs(w2))[6:]; keep = keep[np.argsort(w2[keep])]
    w2, L = w2[keep], L[:, keep]
    return pos, sm, np.sign(w2) * np.sqrt(np.abs(w2)) * WN_PER_SQRT, w2, L


def frames_for(name, sym, pos, H, q, mult, seed):
    pos, sm, wn, w2, L = normal_modes(sym, np.asarray(pos, float), H)
    if (wn < -100).any():
        raise SystemExit(f"{name}: imaginary modes {wn[wn < -100]}")
    if (wn < -20).any():           # soft methyl-rotor modes of v8 minima: below RAND_WMIN, so never displaced
        print(f"{name}: warning: soft imaginary modes {np.round(wn[wn < -20], 1)} cm^-1", flush=True)
    n = len(sym); isH = np.array([s == "H" for s in sym])
    cart = (L.T / sm).reshape(-1, n, 3)                    # Cartesian displacement per unit Q (A per amu^1/2 A)
    ws = wn * SCALE; out = [(pos, dict(config_type="nm_ref", nm_mode=-1, nm_wn=0.0, nm_amp=0.0))]
    for k in np.where(ws > 2700)[0]:
        hmax = np.linalg.norm(cart[k][isH], axis=1).max()
        for a in CH_AMPS:
            for s in (1, -1):
                out.append((pos + s * a / hmax * cart[k], dict(config_type="nm_ch", nm_mode=int(k), nm_wn=float(wn[k]),
                                                               nm_amp=float(s * a))))
    for k in np.where((ws >= SKEL_BAND[0]) & (ws < SKEL_BAND[1]))[0]:
        Qa = np.sqrt(2 * SKEL_E / w2[k])
        for s in (1, -1):
            out.append((pos + s * Qa * cart[k], dict(config_type="nm_skel", nm_mode=int(k), nm_wn=float(wn[k]),
                                                     nm_amp=float(s * SKEL_E))))
    rng = np.random.default_rng([seed, int(hashlib.md5(name.encode()).hexdigest()[:8], 16)])
    sig = np.where(ws >= RAND_WMIN, np.sqrt(KB * RAND_T / np.maximum(w2, 1e-4)), 0.0)
    D0 = np.linalg.norm(pos[:, None] - pos[None], axis=-1); bond = (D0 > 0) & (D0 < 1.75)
    n_rand = 0
    while n_rand < N_RAND:
        p = pos + np.einsum("k,kij->ij", rng.normal(size=len(w2)) * sig, cart)
        if np.abs(np.linalg.norm(p[:, None] - p[None], axis=-1) - D0)[bond].max() > RAND_MAXDEV:
            continue
        out.append((p, dict(config_type="nm_rand", nm_mode=-1, nm_wn=0.0, nm_amp=RAND_T))); n_rand += 1
    return out, wn


def write(path, name, sym, frames, q, mult):
    with open(path, "w") as f:
        for p, info in frames:
            f.write(f"{len(sym)}\nProperties=species:S:1:pos:R:3 charge={q} mult={mult} source={name}.xyz "
                    f"config_type={info['config_type']} sample_T=none nm_mode={info['nm_mode']} "
                    f"nm_wn={info['nm_wn']:.2f} nm_amp={info['nm_amp']:.4f} pbc=\"F F F\"\n")
            f.writelines(f"{s} {x:.8f} {y:.8f} {z:.8f}\n" for s, (x, y, z) in zip(sym, p))


def v8_min_hess(at, calc, h=0.005):
    from ase.optimize import BFGS
    at.calc = calc; BFGS(at, logfile=None).run(fmax=1e-3, steps=2000)
    p0 = at.positions.copy(); n = len(at); H = np.zeros((3 * n, 3 * n))
    for i in range(3 * n):
        for s in (1, -1):
            at.positions = p0.copy(); at.positions[i // 3, i % 3] += s * h
            H[i] -= s * at.get_forces().ravel() / (2 * h)
    at.positions = p0
    return p0, H


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["dft", "v8"]); ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--charge", type=int, default=1); ap.add_argument("--force")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    calc = None
    for f in a.inputs:
        stem = os.path.basename(f).rsplit(".", 1)[0]
        if any(os.path.exists(f"{a.out}/{x}.extxyz") for x in (stem, f"{stem}_q{a.charge}")):
            continue
        if a.mode == "dft":
            d = json.load(open(f)); name = os.path.basename(f)[:-5]; sym = d["sym"]; q, mult = int(d["charge"]), int(d["mult"])
            n = len(sym); pos = np.array(d["pos"])
            H = np.load(f[:-5] + ".hess.npy").transpose(0, 2, 1, 3).reshape(3 * n, 3 * n) * HA_EV / BOHR_A ** 2
        else:
            from ase.io import read
            from mace.calculators import MACECalculator
            at = read(f); name = os.path.basename(f).rsplit(".", 1)[0]; q = a.charge; mult = 2 if q % 2 else 1
            if not name.endswith(f"_q{q}"):
                name += f"_q{q}"
            at.info.update(charge=q, spin=mult)
            calc = calc or MACECalculator(model_paths=a.force, device="cuda", default_dtype="float64", head=f"q{q}")
            pos, H = v8_min_hess(at, calc); sym = at.get_chemical_symbols()
        fr, wn = frames_for(name, sym, pos, H, q, mult, a.seed)
        write(f"{a.out}/{name}.extxyz", name, sym, fr, q, mult)
        c = {k: sum(1 for _, i in fr if i["config_type"] == k) for k in ("nm_ref", "nm_ch", "nm_skel", "nm_rand")}
        print(f"{name}: {len(fr)} frames {c}, lowest wn {wn[0]:.0f} cm^-1", flush=True)


if __name__ == "__main__":
    main()
