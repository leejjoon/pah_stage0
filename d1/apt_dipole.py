# Dipole series from atomic polar tensors (APTs) along a trajectory: the SPHEREx Stage 1 candidate replacements for
# polar_v7 in cation C-H stretch spectra (reports/spherex_s1_polar_topup/README.md). Each frame is COM-centred and
# Kabsch-fitted (mass-weighted) onto the reference minimum; each methyl's H atoms are relabelled by the cyclic
# permutation closest to the reference (as d1/aliph_s1a_compare.mode_energies), so a 120-degree rotor turn is not a
# large displacement; u = fitted positions - reference. Body-frame dipole change dmu_x = sum_{a,y} APT[a,y,x] u[a,y],
# rotated back to the lab frame. Because u has no COM motion, the COM convention of the APT (sum rule q*I or 0) does
# not matter.
#   lin:  mu = mu0 + dmu(APT_DFT)                       (harmonic dipole surface of DFT; no electrical anharmonicity)
#   hyb:  mu = mu_polar + dmu(APT_DFT - APT_polar)      (polar_v7 with its linear term replaced by DFT's)
# Subcommands:
#   polar-apt <ref npz> <polar.model> <out.npy> [--h 0.005]       finite-difference APT of the polar model (container B)
#   series lin|hyb <run npz> <ref npz> <APT_DFT .npy> <out npz> [--model-run npz --polar-apt npy]
#       copies <run npz> with `dipole` (e*A about the COM, one per frame of frames_pos) replaced
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
D_PER_EA = 4.80320471


def kabsch(P, Q, w):
    C = (P * w[:, None]).T @ Q; U, S, Vt = np.linalg.svd(C); d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def methyl_groups(sym, P):
    d = np.linalg.norm(P[:, None] - P[None], axis=-1); out = []
    for i, s in enumerate(sym):
        if s == "C":
            hs = [j for j, t in enumerate(sym) if t == "H" and d[i, j] < 1.2]
            if len(hs) == 3:
                out.append(hs)
    return out


def apt_dmu(frames, ref_pos, m, groups, apt):
    """lab-frame dipole change (n_frames, 3) of the linear APT model; apt (natm, 3 y, 3 x) in e"""
    out = np.empty((len(frames), 3))
    for k, pos in enumerate(frames):
        c = pos - (m[:, None] * pos).sum(0) / m.sum(); R = kabsch(c, ref_pos, m); cc = c @ R.T
        for hs in groups:
            best = min(((hs[j:] + hs[:j]) for j in range(3)), key=lambda h: np.linalg.norm(cc[h] - ref_pos[hs], axis=1).sum())
            cc[hs] = cc[best].copy()
        out[k] = np.einsum("ay,ayx->x", cc - ref_pos, apt) @ R
    return out


MIRROR = np.diag([-1.0, 1.0, 1.0])


def ch2_groups(sym, P):
    d = np.linalg.norm(P[:, None] - P[None], axis=-1); out = []
    for i, s in enumerate(sym):
        if s == "C":
            hs = [j for j, t in enumerate(sym) if t == "H" and d[i, j] < 1.2]
            if len(hs) == 2:
                out.append(hs)
    return out


def is_chiral(sym, P, m, tol=0.1):
    """True when the minimum and its mirror image differ by more than tol (A rms) after the best proper rotation and
    the H relabelling of methyl / CH2 groups: then a pucker flip leads to the mirror-image minimum (2026-12-09)"""
    g3, g2 = methyl_groups(sym, P), ch2_groups(sym, P)
    if not g2:
        return False
    cc, _ = _fit(P[None] @ MIRROR, P, m, g3, g2)
    return float(np.sqrt(((cc[0] - P) ** 2).sum(1).mean())) > tol


def _fit(F, P, m, g3, g2):
    """frames (n, N, 3): COM removal, batched mass-weighted Kabsch onto P, then methyl (cyclic) and CH2 (swap) H
    relabelling to the closest labelling of P. Returns fitted frames and the rotations (cc = c @ R.T)."""
    c = F - (m[None, :, None] * F).sum(1, keepdims=True) / m.sum()
    C = np.einsum("fai,faj->fij", c * m[None, :, None], np.broadcast_to(P, c.shape))
    U, S, Vt = np.linalg.svd(C); V, Ut = Vt.transpose(0, 2, 1), U.transpose(0, 2, 1)
    D = np.zeros_like(C); D[:, 0, 0] = 1; D[:, 1, 1] = 1; D[:, 2, 2] = np.sign(np.linalg.det(V @ Ut))
    R = V @ D @ Ut; cc = np.einsum("fai,fji->faj", c, R); idx = np.arange(len(cc))
    for hs in g3:
        cand = np.stack([cc[:, hs[j:] + hs[:j]] for j in range(3)])
        cc[:, hs] = cand[np.linalg.norm(cand - P[hs][None, None], axis=-1).sum(-1).argmin(0), idx]
    for hs in g2:
        cand = np.stack([cc[:, hs], cc[:, hs[::-1]]])
        cc[:, hs] = cand[np.linalg.norm(cand - P[hs][None, None], axis=-1).sum(-1).argmin(0), idx]
    return cc, R


def apt_dmu_mirror(frames, ref_pos, m, sym, apt, chunk=500, blend=0.05):
    """apt_dmu for minima with a CH2 pucker that can flip (2026-12-09: in the S1 hyb cation MLMD, superH cations spend
    ~half of the 600/900 K frames in the other pucker, where u from the one minimum is ~2 A on the CH2 H and the
    axial/equatorial APTs land on the wrong atoms). For a chiral minimum the flipped pucker is its mirror image, an
    exact minimum whose APT is M APT[a] M (M = a reflection, applied to both indices). Each frame is fitted to the
    minimum and to its mirror (methyl and CH2 H relabelled), with squared deviations r0, r1, and the two linear
    predictions are blended with w1 = 1 / (1 + exp(-(r0 - r1) / (blend (r0 + r1)))): a hard switch would put a step
    (median ~0.3 e*A for C90H24_6503_H2_q1 at 900 K, ~2 per ps) into the series at every crossing of the flip barrier,
    and a step train is a flat pedestal under the qm=3 prefactor, i.e. under the 3.4 um window. Achiral minima: as
    apt_dmu (no CH2 swap). Returns (lab-frame dmu (n, 3), w1 (n,))."""
    g3, g2 = methyl_groups(sym, ref_pos), ch2_groups(sym, ref_pos)
    if not is_chiral(sym, ref_pos, m):
        return apt_dmu(frames, ref_pos, m, g3, apt), np.zeros(len(frames))
    Pm = ref_pos @ MIRROR; Am = np.einsum("yi,aij,jx->ayx", MIRROR, apt, MIRROR)
    out, wts = [], []
    for s in range(0, len(frames), chunk):
        F = np.asarray(frames[s:s + chunk], float)
        c0, R0 = _fit(F, ref_pos, m, g3, g2); c1, R1 = _fit(F, Pm, m, g3, g2)
        r0 = ((c0 - ref_pos) ** 2).sum((1, 2)); r1 = ((c1 - Pm) ** 2).sum((1, 2))
        w = 1.0 / (1.0 + np.exp(-np.clip((r0 - r1) / (blend * (r0 + r1)), -50, 50)))
        d0 = np.einsum("fay,ayx,fxj->fj", c0 - ref_pos, apt, R0); d1 = np.einsum("fay,ayx,fxj->fj", c1 - Pm, Am, R1)
        out.append((1 - w)[:, None] * d0 + w[:, None] * d1); wts.append(w)
    return np.concatenate(out), np.concatenate(wts)


def polar_apt(a):
    from polar_pair_check import model_dipoles
    rf = np.load(a.ref, allow_pickle=True); sym = [str(s) for s in rf["symbols"]]; P0 = rf["pos"]; n = len(sym)
    X = []
    for i in range(n):
        for y in range(3):
            for s in (1, -1):
                P = P0.copy(); P[i, y] += s * a.h; X.append(P)
    mu = model_dipoles(a.model, sym, np.array(X), int(rf["charge"]), int(rf["mult"])) / D_PER_EA   # e*A
    mu = mu.reshape(n, 3, 2, 3)
    np.save(a.out, (mu[:, :, 0] - mu[:, :, 1]) / (2 * a.h))
    print(f"{a.out}: polar APT, sum over atoms\n{np.load(a.out).sum(0).round(4)}")


def series(a):
    z = dict(np.load(a.run, allow_pickle=True)); rf = np.load(a.ref, allow_pickle=True)
    sym = [str(s) for s in rf["symbols"]]; m = rf["masses"]; P0 = rf["pos"]; groups = methyl_groups(sym, P0)
    F = z["frames_pos"]; assert len(z["dipole"]) == len(F), (a.run, len(z["dipole"]), len(F))
    apt = np.load(a.apt)
    if a.kind == "lin":
        mu0 = np.asarray(rf["mu0"]) if "mu0" in rf.files else np.zeros(3)   # constant: no effect on the spectrum
        z["dipole"] = mu0 + apt_dmu(F, P0, m, groups, apt)
    else:
        zm = np.load(a.model_run, allow_pickle=True)
        assert np.abs(zm["frames_pos"] - F).max() < 1e-9, "model run is not on the same frames"
        z["dipole"] = zm["dipole"] + apt_dmu(F, P0, m, groups, apt - np.load(a.polar_apt))
    z["method"] = np.array(f"apt_{a.kind}")
    np.savez(a.out, **z); print(f"{a.out}: {a.kind}, {len(F)} frames, {len(groups)} methyl group(s)")


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("polar-apt"); p.add_argument("ref"); p.add_argument("model"); p.add_argument("out")
    p.add_argument("--h", type=float, default=0.005)
    s = sp.add_parser("series"); s.add_argument("kind", choices=["lin", "hyb"]); s.add_argument("run"); s.add_argument("ref")
    s.add_argument("apt"); s.add_argument("out"); s.add_argument("--model-run"); s.add_argument("--polar-apt")
    a = ap.parse_args()
    polar_apt(a) if a.cmd == "polar-apt" else series(a)


if __name__ == "__main__":
    main()
