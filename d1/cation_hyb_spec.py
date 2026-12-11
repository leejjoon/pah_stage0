# Adapter: SPHEREx Stage 1 hyb cation MLMD runs (d1/cation_hyb_mlmd.sh, one npz per replica) -> the per-(species, T)
# dipole files of d1/cation_mlmd_dipoles.py, so d1/cation_spec_export.py makes Rule B1 spectra exactly as for the
# Stage-D1 cation libraries (L = 16 ps primary with --acf-ps 16; 5.1 ps without).
#   python cation_hyb_spec.py <hyb dir> <qa tsv (cation_hyb_qa.py)> <out dir> [--key dipole|dipole_polar] [--species a,b]
#       [--exclude-list file]
# Out: <out>/<species>_<T>K_spec.npz with dipole [R_intact, F, 3] (e*A), T_nve [R_intact] (qa NVE mean), replicas,
# intact [R], dt_fs, n_frames, acf_len_s (FRACTION of the series, as cation_mlmd_dipoles.py), species, temp, method.
# Replicas with intact == 0 in the QA table are dropped (Rule B1). Also takes the plain polar_v7 neutral runs
# (d1/neutral_aliph_mlmd.sh run/, <job>_q0_<T>K_r<k>.npz; --key dipole).
import argparse, collections, glob, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlmd_spectra import FRACTION  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("hyb"); ap.add_argument("qa"); ap.add_argument("out")
    ap.add_argument("--key", default="dipole"); ap.add_argument("--species", default=""); ap.add_argument("--exclude-list", default="")
    a = ap.parse_args()
    L = [l.rstrip("\n").split("\t") for l in open(a.qa)]; H = L[0]
    qa = {(r["species"], int(r["T"]), int(r["r"])): r for r in (dict(zip(H, x)) for x in L[1:])}
    excl = {os.path.basename(l.strip())[:-5] for l in open(a.exclude_list) if l.strip()} if a.exclude_list else set()
    runs = collections.defaultdict(dict)
    for p in glob.glob(f"{a.hyb}/*_q[01]_*K_r*.npz"):
        sp, T, r = re.match(r"(.+_q[01])_(\d+)K_r(\d+)\.npz$", os.path.basename(p)).groups()
        if sp in excl or (a.species and sp not in a.species.split(",")):
            continue
        runs[(sp, int(T))][int(r)] = p
    os.makedirs(a.out, exist_ok=True)
    for (sp, T), reps in sorted(runs.items()):
        rr = sorted(reps); intact = np.array([int(qa[(sp, T, r)]["intact"]) for r in rr], bool)
        keep = [r for r, k in zip(rr, intact) if k]
        D, Tn, dt, method = [], [], None, None
        for r in keep:
            z = np.load(reps[r], allow_pickle=True); D.append(np.asarray(z[a.key], np.float32))
            Tn.append(float(qa[(sp, T, r)]["T_nve"])); dt = float(z["dt_fs"]); method = str(z["method"])
        F = D[0].shape[0]
        np.savez(f"{a.out}/{sp}_{T}K_spec.npz", dipole=np.array(D), T_nve=np.array(Tn), replicas=np.array(keep), intact=intact,
                 dt_fs=dt, n_frames=F, acf_len_s=int(F * FRACTION) * dt * 1e-15, species=sp, temp=float(T),
                 method=f"{method}:{a.key}")
        print(f"{sp} {T} K: {len(keep)}/{len(rr)} intact, {F} dipoles at {dt} fs, key {a.key}", flush=True)


if __name__ == "__main__":
    main()
