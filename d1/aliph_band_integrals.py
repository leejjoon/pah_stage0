# C-H stretch band integrals of Rule B1 spectra (d1/cation_spec_export.py layout <spec dir>/<T>/<species>_<T>K.npz) for
# the SPHEREx Stage 1 3.4 um rules, with the local linear continuum the coordinator asked for (notes, 2026-12-07 21:27):
# baseline through the medians of sigma in two flanking windows (default 2620-2700 and 3230-3310 cm^-1, on the scaled
# axis), subtracted per replica before integrating. Windows (scaled cm^-1): dead 2000-2600 (raw), 3.4 2750-2990,
# 3.3 2995-3200, CH3_hi 2940-2995, CH3_lo 2850-2940, CH2_hi 2900-2965, CH2_lo 2740-2900 (Phase 1 plan); raw and
# baseline-subtracted (_b) for each. Values in km/mol, replica mean and standard error.
#   python aliph_band_integrals.py <spec dir> <out tsv> [--lo 2620,2700] [--hi 3230,3310]
import argparse, glob, os
import numpy as np

KM = 6.02214076e23 * 1e-5
WIN = {"dead": (2000, 2600), "3.4": (2750, 2990), "3.3": (2995, 3200), "CH3_hi": (2940, 2995), "CH3_lo": (2850, 2940),
       "CH2_hi": (2900, 2965), "CH2_lo": (2740, 2900)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("spec"); ap.add_argument("out")
    ap.add_argument("--lo", default="2620,2700"); ap.add_argument("--hi", default="3230,3310"); a = ap.parse_args()
    lo = [float(x) for x in a.lo.split(",")]; hi = [float(x) for x in a.hi.split(",")]
    rows = []
    for p in sorted(glob.glob(f"{a.spec}/*/*_*K.npz")):
        z = np.load(p); f = z["freq"]; s = z["sigma"]; df = f[1] - f[0]; T = int(os.path.basename(os.path.dirname(p)))
        sp = os.path.basename(p)[: -len(f"_{T}K.npz")]
        kl = (f >= lo[0]) & (f <= lo[1]); kh = (f >= hi[0]) & (f <= hi[1])
        yl = np.median(s[:, kl], 1); yh = np.median(s[:, kh], 1); xl = np.mean(lo); xh = np.mean(hi)
        base = yl[:, None] + (yh - yl)[:, None] * (f[None] - xl) / (xh - xl)
        r = dict(species=sp, T=T, R=len(s), T_nve=float(np.mean(z["prefactor_T"])), L_ps=float(z["acf_len_s"]) * 1e12)
        for w, (a0, a1) in WIN.items():
            k = (f >= a0) & (f <= a1)
            for tag, y in (("", s), ("_b", s - base)):
                if w == "dead" and tag:
                    continue
                v = y[:, k].sum(1) * df * KM
                r[w + tag] = v.mean(); r[w + tag + "_se"] = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
        rows.append(r)
    keys = list(rows[0])
    with open(a.out, "w") as fh:
        fh.write("\t".join(keys) + "\n")
        for r in rows:
            fh.write("\t".join(f"{r[k]:.4g}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    print(f"{a.out}: {len(rows)} (species, T)")


if __name__ == "__main__":
    main()
