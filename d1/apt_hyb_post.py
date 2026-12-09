# SPHEREx Stage 1 cation MLMD post-processing (reports/spherex_s1_polar_topup/README.md sections 6-7): replace the
# polar_v7 dipole of d1/mlmd_polar.py runs (made with --frames-fs equal to --dipole-fs, so every dipole has its frame)
# by the "hyb" dipole of d1/apt_dipole.py, mu = mu_polar + dmu(APT_DFT - APT_polar), and thin the stored frames to
# every --keep-fs (default 10 fs, mlmd_polar.py's usual stride; mode_energy.py and mlmd_tslopes.py need no more).
#   python apt_hyb_post.py <ref npz> <APT_DFT .npy> <APT_polar .npy> <out dir> <run npz> [...] [--keep-fs 10] [--rm]
#       [--mirror]
# --mirror (2026-12-09): apt_dipole.apt_dmu_mirror, for cations with a CH2 pucker that flips to the mirror-image minimum
# (superH H2 / H2t); stores the blend weight of the mirror reference per dipole as `mirror_w` and method "apt_hyb_mirror".
# Without it (cation_mlmd_v1, 2026-12-07..09) a flipped pucker kept the unflipped reference: wrong for CH2 cations.
# Output <out dir>/<run name>: keys of the run with dipole = hyb, dipole_polar = the original, method "apt_hyb",
# frames_pos/frames_vel thinned, frames_every updated (in 0.5 fs steps). --rm deletes each input run once written.
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from apt_dipole import apt_dmu, apt_dmu_mirror, methyl_groups  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ref"); ap.add_argument("apt"); ap.add_argument("polar_apt")
    ap.add_argument("out"); ap.add_argument("runs", nargs="+"); ap.add_argument("--keep-fs", type=float, default=10.0)
    ap.add_argument("--rm", action="store_true"); ap.add_argument("--mirror", action="store_true"); a = ap.parse_args()
    rf = np.load(a.ref, allow_pickle=True); sym = [str(s) for s in rf["symbols"]]; m = rf["masses"]; P0 = rf["pos"]
    groups = methyl_groups(sym, P0); dA = np.load(a.apt) - np.load(a.polar_apt)
    os.makedirs(a.out, exist_ok=True)
    for p in a.runs:
        z = dict(np.load(p, allow_pickle=True)); F = z["frames_pos"]
        assert len(z["dipole"]) == len(F), (p, len(z["dipole"]), len(F))
        assert [str(s) for s in rf["symbols"]] == sym and F.shape[1] == len(sym)
        if a.mirror:
            d, w = apt_dmu_mirror(F, P0, m, sym, dA); z["mirror_w"] = w.astype(np.float32)
        else:
            d = apt_dmu(F.astype(float), P0, m, groups, dA)
        mu = z["dipole"] + d
        k = int(round(a.keep_fs * 2 / int(z["frames_every"])))
        z.update(dipole=mu, dipole_polar=z["dipole"], method=np.array("apt_hyb_mirror" if a.mirror else "apt_hyb"), frames_pos=F[k - 1::k],
                 frames_vel=z["frames_vel"][k - 1::k], frames_every=int(z["frames_every"]) * k)
        dst = os.path.join(a.out, os.path.basename(p)); np.savez(dst + ".tmp.npz", **z); os.replace(dst + ".tmp.npz", dst)
        if a.rm:
            os.remove(p)
        print(f"{dst}: hyb, {len(mu)} dipoles, frames every {int(z['frames_every']) / 2:g} fs, "
              f"rms(hyb - polar) {np.sqrt(((mu - z['dipole_polar']) ** 2).sum(1).mean()):.4f} e*A", flush=True)


if __name__ == "__main__":
    main()
