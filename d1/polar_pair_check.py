# polar_v7 top-up pilot: fit of dipole models on the +-displaced frame pairs themselves (d1/polar_topup_frames.py,
# labelled by d1/dft_seed_run.py). Per pair (mode k, amplitude a): the finite-difference intensity
# 42.2561 * |(mu(+a) - mu(-a)) / (2 Q)|^2 (km/mol) from the DFT labels, from each model, and the analytic DFT intensity of
# the same mode (d1/aliph_dft.py json). Label vs analytic checks the pipeline; model vs label separates underfitting
# (pairs missed) from a small-amplitude problem (pairs fitted, h -> 0 slope wrong).
#   python polar_pair_check.py <labelled.extxyz> <aliph_dft json dir> --models name=path,... [--out res.json]  (container B)
import argparse, collections, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from polar_topup_frames import normal_modes, HA_EV, BOHR_A  # noqa: E402
from polar_harm_ir import sp3_share  # noqa: E402
D_PER_EA, KM = 4.80320471, 42.2561
ISO = {"H": 1.00782503, "C": 12.0}
KV = re.compile(r'(\w+)=("[^"]*"|\S+)')


def read(p):
    out = []
    with open(p) as f:
        while (l := f.readline()).strip():
            n = int(l); i = {k: v.strip('"') for k, v in KV.findall(f.readline())}
            r = [f.readline().split() for _ in range(n)]
            out.append((i, [x[0] for x in r], np.array([[float(y) for y in x[1:4]] for x in r])))
    return out


def model_dipoles(path, sym, P, q, mult):
    import torch
    from mace.calculators import MACECalculator
    import polar_fastgraph; polar_fastgraph.install()
    from mlmd_polar import Graphs
    from ase import Atoms
    torch.set_default_dtype(torch.float64)
    dc = MACECalculator(model_paths=path, device="cuda", default_dtype="float64", model_type="PolarMACE")
    at = Atoms(symbols=sym, positions=P[0]); m = np.array([ISO[s] for s in sym])
    X = P - (m[None, :, None] * P).sum(1, keepdims=True) / m.sum(); mu = []
    for s in range(0, len(X), 128):
        x = torch.tensor(X[s:s + 128], dtype=torch.float64, device="cuda"); G = Graphs(dc, at, len(x), q, mult, "cuda")
        with torch.no_grad():
            mu.append(dc.models[0](G.set(x), training=False, compute_force=False)["dipole"].double().cpu().numpy())
    return np.concatenate(mu) * D_PER_EA


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("frames"); ap.add_argument("dftdir")
    ap.add_argument("--models", required=True); ap.add_argument("--out")
    a = ap.parse_args(); models = dict(x.split("=", 1) for x in a.models.split(","))
    by = collections.defaultdict(list)
    for fr in read(a.frames):
        by[fr[0]["source"][:-4]].append(fr)
    rows = []
    for sp, frs in sorted(by.items()):
        d = json.load(open(f"{a.dftdir}/{sp}.json")); n = len(d["sym"])
        H = np.load(f"{a.dftdir}/{sp}.hess.npy").transpose(0, 2, 1, 3).reshape(3 * n, 3 * n) * HA_EV / BOHR_A ** 2
        pos0, sm, wn, w2, L = normal_modes(d["sym"], np.array(d["pos"]), H)
        Ian = np.array(d["I"])[np.argsort(d["freq"])]; f3 = sp3_share(d["sym"], pos0, L)
        ref = next(f for f in frs if f[0]["config_type"] == "nm_ref"); sym = ref[1]
        P = np.array([f[2] for f in frs]); q, mult = int(ref[0]["charge"]), int(ref[0]["mult"])
        mus = {"label": np.array([[float(x) for x in f[0]["dft_dipole"].split()] for f in frs]) * D_PER_EA}
        for k, p in models.items():
            mus[k] = model_dipoles(p, sym, P, q, mult)
        idx = {(f[0]["config_type"], int(f[0]["nm_mode"]), float(f[0]["nm_amp"])): j for j, f in enumerate(frs)}
        for (ct, k, amp), jp in idx.items():
            if ct not in ("nm_ch", "nm_skel") or amp <= 0 or (ct, k, -amp) not in idx:
                continue
            jm = idx[(ct, k, -amp)]
            dx = (P[jp] - P[jm]).ravel() * sm                                  # mass-weighted
            Q2 = float(L[:, k] @ dx)                                           # = 2 Q
            g = ct if ct == "nm_skel" else ("ch_aliph" if f3[k] > 0.5 else "ch_arom")
            r = dict(species=sp, ct=g, mode=k, amp=amp, wn=float(wn[k]), I_analytic=float(Ian[k]))
            for name, mu in mus.items():
                r[f"I_{name}"] = float(KM * (((mu[jp] - mu[jm]) / Q2) ** 2).sum())
            rows.append(r)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)
    names = ["label"] + list(models)
    print(f"{'species':16s} {'group':12s} amp   n | sum I: analytic " + " ".join(f"{x:>9s}" for x in names))
    for sp in sorted(by):
        for ct, amps in (("ch_aliph", (0.07, 0.14, 0.21)), ("ch_arom", (0.07, 0.14, 0.21)), ("nm_skel", (0.1,))):
            for am in amps:
                s = [r for r in rows if r["species"] == sp and r["ct"] == ct and abs(r["amp"] - am) < 1e-6]
                if not s:
                    continue
                print(f"{sp:16s} {ct:12s} {am:.2f} {len(s):3d} | {sum(r['I_analytic'] for r in s):9.1f} "
                      + " ".join(f"{sum(r[f'I_{x}'] for r in s):9.1f}" for x in names))


if __name__ == "__main__":
    main()
