# Per-replica QA of the SPHEREx Stage 1 hyb cation MLMD (d1/cation_hyb_mlmd.sh -> d1/apt_hyb_post.py outputs), before
# their spectra enter the Phase 1 rules (reports/spherex_s1_polar_topup/README.md section 7):
#   python cation_hyb_qa.py <hyb dir> <apt ref dir> <out.tsv> [--procs 48]
# Per run <job>_<T>K_r<k>.npz, against the B3LYP minimum of <apt ref dir>/ref_<job>.npz (the reference of the hyb term):
#   intact      Rule B1 as d1/mace_md_batch.py: no bond lost or gained (d1/mlmd_integrity.bonds) in every frame of the
#               last 100 fs, scored against the minimum's graph; first_change_ps, frames_changed (fraction of frames)
#   T_nve, drift_meV_atom   from qa rows of the NVE part (step > nvt steps), drift = slope x NVE length / atoms
#   dC_max, dC_p99          largest C displacement (A) from the minimum after the mass-weighted Kabsch fit (apt_dipole),
#               max and 99th percentile over frames: a conformer change (ring flip, pucker inversion) keeps the bond graph
#               but leaves the linear APT correction far from where it was fitted
#   dH_p99      the same for H after the cyclic methyl relabelling of apt_dipole.apt_dmu
#   dmu_rms, dmu_blk_lo, dmu_blk_hi   rms |hyb - polar| (e*A) over the run and the lowest / highest 1 ps block value: a step
#               or plateau in the block series marks a run where the correction changed regime (NaN for plain
#               polar_v7 runs without dipole_polar, e.g. the neutral Phase 1 MLMD of d1/neutral_aliph_mlmd.sh, whose
#               run/ dir and ref/ dir are passed as <hyb dir> and <apt ref dir>; runs are <job>_q0|q1_<T>K_r<k>.npz)
import argparse, glob, os, re, sys
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlmd_integrity import RCOV, FACTOR  # noqa: E402
from apt_dipole import methyl_groups  # noqa: E402

KB = 8.617333262e-5


def adjacency(sym, P):
    r = np.array([RCOV[s] for s in sym]); cut = FACTOR * (r[:, None] + r[None]); n = len(sym)
    d = np.linalg.norm(P[..., :, None, :] - P[..., None, :, :], axis=-1)
    return (d < cut) & ~np.eye(n, dtype=bool)


def fitted(F, P0, m, groups):
    """frames (n, N, 3) COM-centred and Kabsch-fitted onto P0 (batched), methyl H relabelled as apt_dipole.apt_dmu"""
    c = F - (m[None, :, None] * F).sum(1, keepdims=True) / m.sum()
    C = np.einsum("fai,faj->fij", c * m[None, :, None], np.broadcast_to(P0, c.shape))
    U, S, Vt = np.linalg.svd(C); d = np.sign(np.linalg.det(np.einsum("fij,fjk->fik", Vt.transpose(0, 2, 1), U.transpose(0, 2, 1))))
    D = np.zeros_like(C); D[:, 0, 0] = 1; D[:, 1, 1] = 1; D[:, 2, 2] = d
    R = np.einsum("fij,fjk,fkl->fil", Vt.transpose(0, 2, 1), D, U.transpose(0, 2, 1))
    cc = np.einsum("fai,fji->faj", c, R)
    for hs in groups:
        cand = np.stack([cc[:, hs[j:] + hs[:j]] for j in range(3)])          # (3, f, 3 H, 3)
        cost = np.linalg.norm(cand - P0[hs][None, None], axis=-1).sum(-1)    # (3, f)
        cc[:, hs] = cand[cost.argmin(0), np.arange(len(cc))]
    return cc


def one(job):
    p, refdir = job
    b = os.path.basename(p); mm = re.match(r"(.+_q[01])_(\d+)K_r(\d+)\.npz$", b); sp, T, r = mm.group(1), int(mm.group(2)), int(mm.group(3))
    rf = np.load(f"{refdir}/ref_{sp}.npz", allow_pickle=True); sym = [str(s) for s in rf["symbols"]]; m = rf["masses"]; P0 = rf["pos"]
    z = np.load(p, allow_pickle=True); F = z["frames_pos"].astype(float); N = len(sym); fe = int(z["frames_every"])
    dt_frame_ps = fe * 0.5e-3
    A0 = adjacency(sym, P0)
    ch = np.empty(len(F), bool); lost_all = None; gained_all = None
    win = max(1, int(round(0.1 / dt_frame_ps)))
    for s in range(0, len(F), 500):
        A = adjacency(sym, F[s:s + 500]); ch[s:s + 500] = (A != A0).any((1, 2))
    Aw = adjacency(sym, F[-win:]); lost = (A0 & ~Aw).all(0); gained = (~A0 & Aw).all(0)
    intact = not (lost.any() or gained.any())
    first = float(np.argmax(ch) * dt_frame_ps) if ch.any() else np.nan
    qa = z["qa"]; nvt_steps = int(round(float(z["nvt_ps"]) * 2000)); k = qa[:, 0] > nvt_steps
    t = qa[k, 0] * 0.5e-3; Tn = float(qa[k, 1].mean()); drift = float(np.polyfit(t, qa[k, 2], 1)[0] * float(z["nve_ps"]) / N * 1000)
    cc = np.concatenate([fitted(F[s:s + 500], P0, m, methyl_groups(sym, P0)) for s in range(0, len(F), 500)])
    dd = np.linalg.norm(cc - P0, axis=-1); iC = [i for i, x in enumerate(sym) if x == "C"]; iH = [i for i, x in enumerate(sym) if x == "H"]
    dC = dd[:, iC].max(1); dH = dd[:, iH].max(1)
    if "dipole_polar" in z.files:   # hyb runs; plain polar_v7 runs (the neutrals) have no correction: NaN
        dm = np.linalg.norm(z["dipole"] - z["dipole_polar"], axis=1); nb = int(round(1.0 / 2e-3))   # dipoles every 2 fs
        blk = np.sqrt((dm[: len(dm) // nb * nb] ** 2).reshape(-1, nb).mean(1))
    else:
        dm = blk = np.full(1, np.nan)
    return dict(species=sp, T=T, r=r, N=N, intact=int(intact), frames_changed=float(ch.mean()), first_change_ps=first,
                T_nve=Tn, drift_meV_atom=drift, dC_max=float(dC.max()), dC_p99=float(np.percentile(dC, 99)),
                dH_p99=float(np.percentile(dH, 99)), dmu_rms=float(np.sqrt((dm ** 2).mean())), dmu_blk_lo=float(blk.min()),
                dmu_blk_hi=float(blk.max()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("hyb"); ap.add_argument("refdir"); ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=48); ap.add_argument("--only", default="")
    a = ap.parse_args()
    files = sorted(glob.glob(f"{a.hyb}/*_q[01]_*K_r*.npz"))
    if a.only:
        files = [f for f in files if any(s in os.path.basename(f) for s in a.only.split(","))]
    with Pool(a.procs) as pool:
        rows = pool.map(one, [(f, a.refdir) for f in files], chunksize=1)
    keys = list(rows[0])
    with open(a.out, "w") as fh:
        fh.write("\t".join(keys) + "\n")
        for x in rows:
            fh.write("\t".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in x.values()) + "\n")
    print(f"{a.out}: {len(rows)} runs, {sum(x['intact'] for x in rows)} intact")


if __name__ == "__main__":
    main()
