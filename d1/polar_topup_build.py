# polar_v7 top-up: training set = a COM-centred dataset (d1/mlff_dipole_prep.py output, e.g. dataset_v7_com) plus
# QA'd normal-mode frames (d1/polar_topup_frames.py -> d1/dft_seed_run.py run/collect -> d1/mlff_qa.py).
#   python polar_topup_build.py <base _com dir> <out dir> <qa.extxyz>[,<more>] [--dup K] [--info "k=v ..."] [--splits ...]
# --info: per-frame weights for the new frames, e.g. config_forces_weight=0 config_energy_weight=0 (the 0.21 A C-H frames
# carry forces up to 17 eV/A; PolarMACE forces are not used downstream, MLMD takes forces from v8) and
# config_dipole_weight=W (read only with DIPOLE_FRAME_WEIGHT=1, d1/polar_fastgraph.py). Pilot A used
# config_forces_weight=0.1 with --dup 3.
# Frames with a quarantine flag (unstable, s2_review, energy_outlier, dipole_outlier) or a C-H distance below 0.75 A are
# dropped; the rest are COM-centred (mlff_dipole_prep.centre_file) and appended K times to train_q<charge>. Every
# frame's species must be in the `train` split of the species tables (the held-out-skeleton rule); the run stops
# otherwise. Validation and held-out files are linked unchanged, so validation numbers compare with the base model.
import argparse, collections, csv, os, re, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlff_dipole_prep import centre_file  # noqa: E402

KV = re.compile(r'(\w+)=("[^"]*"|\S+)')
QUARANTINE = {"unstable", "s2_review", "energy_outlier", "dipole_outlier"}


def frames(p):
    with open(p) as f:
        while (l := f.readline()).strip():
            n = int(l); h = f.readline(); rows = [f.readline() for _ in range(n)]
            yield {k: v.strip('"') for k, v in KV.findall(h)}, l + h + "".join(rows), rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("out"); ap.add_argument("qa")
    ap.add_argument("--dup", type=int, default=1)
    ap.add_argument("--info", default="", help='extra info keys for the new frames, e.g. "config_forces_weight=0 '
                    'config_energy_weight=0 config_dipole_weight=10" (the dipole one needs DIPOLE_FRAME_WEIGHT=1)')
    D = "/var/tmp/jjlee-pah/d1"   # default: dataset_v7's species tables (its report.md)
    ap.add_argument("--splits", default=",".join(f"{D}/{x}" for x in (
        "mlff_seed/species_v2.csv", "mlff_seed/transfer2/species_transfer2.csv", "al2/species_r2.csv",
        "highspin_seed_run/species_highspin.csv", "al3/own/species_own_ok.csv", "al3/al3_track1/species_r3.csv",
        "al4t/species_own_ok.csv")))
    a = ap.parse_args()
    split = {}
    for p in a.splits.split(","):
        for r in csv.DictReader(open(p)):
            split[r["pair"]] = r["split"]
    keep = collections.defaultdict(list); drop = collections.Counter()
    for p in a.qa.split(","):
        for info, txt, rows in frames(p):
            pair = info["source"].rsplit("_q", 1)[0]
            if split.get(pair) != "train":
                raise SystemExit(f"{info['source']}: split {split.get(pair)!r}, not train: refusing")
            fl = set(info.get("qa_flags", "ok").split(","))
            sym = np.array([r.split()[0] for r in rows]); pos = np.array([[float(x) for x in r.split()[1:4]] for r in rows])
            ch = np.linalg.norm(pos[sym == "C"][:, None] - pos[sym == "H"][None], axis=-1).min()
            if fl & QUARANTINE or ch < 0.75:
                drop[",".join(sorted(fl & QUARANTINE)) or "short_ch"] += 1; continue
            if a.info:
                l0, h, rest = txt.split("\n", 2)
                txt = f"{l0}\n{h} {a.info}\n{rest}"
            keep[info["charge"]].append(txt)
    os.makedirs(a.out, exist_ok=True)
    for f in sorted(os.listdir(a.base)):
        if not f.endswith(".extxyz"):
            continue
        q = re.search(r"_q(\d)\.extxyz$", f).group(1); dst = os.path.join(a.out, f)
        if f.startswith("train_") and keep.get(q):
            with tempfile.TemporaryDirectory() as td:
                raw = os.path.join(td, "new.extxyz"); open(raw, "w").write("".join(keep[q]))
                n, w = centre_file(raw, os.path.join(td, "new_c.extxyz"))
                new = open(os.path.join(td, "new_c.extxyz")).read()
            with open(dst, "w") as o:
                o.write(open(os.path.join(a.base, f)).read()); o.write(new * a.dup)
            print(f"{f}: base + {n} new frames x{a.dup} (centring residual {w:.1e})")
        else:
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(os.path.realpath(os.path.join(a.base, f)), dst)
    print(f"dropped: {dict(drop) or 'none'}")


if __name__ == "__main__":
    main()
