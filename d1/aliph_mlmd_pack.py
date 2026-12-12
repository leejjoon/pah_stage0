# Archive split of the SPHEREx Stage 1 Phase 1 MLMD (coordinator 2026-12-12 16:37, item 4): a compact spectra package
# per charge (mirrored to z2mini) and 10 fs-thinned trajectory packages per T (gh200 store only).
#   python aliph_mlmd_pack.py thin <run dir> <out dir> [--every 5] [--jobs 16]
#       each <job>_<T>K_r<r>.npz: frames_pos/frames_vel taken every `every`-th frame (2 fs -> 10 fs), frames_every
#       multiplied, every other key (2 fs dipole, qa, metadata) copied unchanged; adds thinned_from (source path) and
#       thin_every. Files already thinned (frames_every >= 20 MD steps of 0.5 fs, i.e. frames every 10 fs, as
#       the hyb runs) are linked, not rewritten. dt_fs (the 2 fs dipole spacing) is unchanged.
#   python aliph_mlmd_pack.py stage <name> <out dir> <src>:<dest>[,...]   hard-link trees into <out dir>/<name>/ and
#       write <name>/SHA256SUMS (relative paths, not listing itself)
# The tarballs are made by tar from the staged trees (see reports/spherex_s1_phase1/README.md, archive section).
import argparse, glob, hashlib, os, sys
from multiprocessing import Pool
import numpy as np


def _thin(args):
    src, dst, every = args
    if os.path.exists(dst):
        return dst, "exists"
    z = np.load(src, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    if int(d["frames_every"]) >= 20:                     # MD steps of 0.5 fs between saved frames
        os.link(src, dst); return dst, "linked"
    d["frames_pos"] = d["frames_pos"][::every]; d["frames_vel"] = d["frames_vel"][::every]
    d["frames_every"] = np.array(int(d["frames_every"]) * every)
    d["thinned_from"] = np.array(os.path.abspath(src)); d["thin_every"] = np.array(every)
    tmp = dst + ".tmp.npz"
    np.savez(tmp, **d); os.replace(tmp, dst)
    return dst, "thinned"


def cmd_thin(a):
    os.makedirs(a.out, exist_ok=True)
    fs = sorted(glob.glob(f"{a.run}/*_r*.npz"))
    tasks = [(f, os.path.join(a.out, os.path.basename(f)), a.every) for f in fs]
    n = {}
    with Pool(a.jobs) as p:
        for i, (d, s) in enumerate(p.imap_unordered(_thin, tasks)):
            n[s] = n.get(s, 0) + 1
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(tasks)} {n}", flush=True)
    print(f"done {len(tasks)} {n}", flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def cmd_stage(a):
    root = os.path.join(a.out, a.name); os.makedirs(root, exist_ok=True)
    for spec in a.map.split(","):
        src, dest = spec.split(":")
        for p in sorted(glob.glob(src)):
            if os.path.isdir(p):
                for dp, _, fns in os.walk(p):
                    for fn in fns:
                        s = os.path.join(dp, fn); t = os.path.join(root, dest, os.path.basename(p), os.path.relpath(s, p))
                        os.makedirs(os.path.dirname(t), exist_ok=True)
                        if not os.path.exists(t):
                            os.link(s, t)
            else:
                t = os.path.join(root, dest, os.path.basename(p)); os.makedirs(os.path.dirname(t), exist_ok=True)
                if not os.path.exists(t):
                    os.link(p, t)
    files = sorted(os.path.relpath(os.path.join(dp, f), root) for dp, _, fns in os.walk(root) for f in fns if f != "SHA256SUMS")
    with Pool(16) as p:
        hs = p.map(sha, [os.path.join(root, f) for f in files])
    with open(os.path.join(root, "SHA256SUMS"), "w") as fh:
        for h, f in zip(hs, files):
            fh.write(f"{h}  {f}\n")
    print(f"{a.name}: {len(files)} files staged", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("thin"); t.add_argument("run"); t.add_argument("out"); t.add_argument("--every", type=int, default=5)
    t.add_argument("--jobs", type=int, default=16)
    s = sp.add_parser("stage"); s.add_argument("name"); s.add_argument("out"); s.add_argument("map")
    a = ap.parse_args()
    {"thin": cmd_thin, "stage": cmd_stage}[a.cmd](a)
