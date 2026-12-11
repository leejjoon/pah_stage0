# SPHEREx Stage 1 Phase 1: decomposition of the baseline-subtracted NEUTRAL 3.4 um window (2750-2990 cm^-1, scaled)
# of the 104-species neutral MLMD (d1/neutral_aliph_mlmd.sh: MACE v8 head q0 + plain polar_v7 dipole), the neutral
# counterpart of d1/aliph_3p4_decomp.py (cations):  I_3.4_b(T) = A(T) + s(T) * I_aliph   (or A + I_aliph + B N_H,aliph)
#   python aliph_3p4_decomp_neutral.py <out dir> [--L L16|L5]
# Differences from the cation script, and why:
#  - The fundamentals subtracted are the sticks the MLMD carries: the v8 harmonic modes with polar_v7 intensities
#    (neutral_mlmd_v1/ref/ref_<job>.npz: wn x SCALE, I). polar_v7's neutral aliphatic C-H intensities are 1.4x (CH2) /
#    2.1x (H2t) DFT (2026-12-05), so DFT sticks alone would put that model error into s and B. DFT sticks (gap-fill
#    B3LYP/6-31G* JSON, freq x SCALE) are a second column: s_dft = (3.4_b - A) / I_aliph,DFT is the factor that maps
#    the DFT fundamentals onto these (polar_v7) spectra. For the 39 PAHdb species: polar_v7 only (PAHdb has no modes).
#  - Aliphatic sticks are tagged by sp3-H participation of the mode (sum of the squared mass-weighted eigenvector on H
#    bound to 4-coordinate C > 0.5; coordinator guardrail 1, 2026-12-10), over 2600-3200 cm^-1 (scaled), not by the
#    2990 cm^-1 window edge: CH3 asymmetric stretches at 2990-3015 cm^-1 that the thermal red shift moves into the
#    window are counted. I_aliph = all aliphatic C-H stretch sticks; I_arom,3.3 = the other C-H stretch sticks.
#  - No polar_v7 aromatic-neutral calibration exists (the D1 neutral libraries are Mai et al.'s model and dipole), so
#    A is fitted on the 39 gap-fill methyl species (13 cores x M1/M2/M4) jointly with s_CH3. Primary form:
#    A = a0 + a1 * I_arom,3.3 (the species' own aromatic C-H stretch sticks): each methyl replaces an aromatic H, and
#    a per-core constant A (the cation form, kept as "methyl ladder" for comparison) then drags s_CH3 down at 900 K
#    (0.54 against 0.72). "core+a1*I_arom33" (per-core offsets plus the same slope) is the within-core check. The
#    fitted A is applied to every species (gap-fill H2/H2t and PAHdb alike).
#  - C20H16_347 (two dihydro rings, 4 conformers) stays out of the class summaries, as for the cations.
# Classes from the reference geometry: CH3 (only CH3), CH2 (only CH2), CH2+CH (CH2 and CH, H2t-type), mixed (other).
# Out: <out>/sticks.tsv, ladder_<L>.tsv, a_model_<L>.tsv, per_species_<L>.tsv, summary_<L>.txt.
import argparse, csv, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlmd_spectra import SCALE  # noqa: E402
from aliph_3p4_decomp import huber, rd, W34, W33, TS  # noqa: E402

S = "/var/tmp/jjlee-pah/spherex_s1"; O = f"{S}/neutral_mlmd_v1"; GAPFILL = f"{S}/aliph_gapfill_dft_v1/results"
CHS = (2600, 3200); PCUT = 0.5
MASS = {"C": 12.011, "H": 1.008}


def sp3_h(sym, P):
    dd = np.linalg.norm(P[:, None] - P[None], axis=-1)
    nb = lambda i: [j for j in range(len(sym)) if j != i and dd[i, j] < (1.2 if "H" in (sym[i], sym[j]) else 1.75)]
    h3, cnt = [], {1: 0, 2: 0, 3: 0}
    for i, s in enumerate(sym):
        if s == "C" and len(nb(i)) == 4:
            hs = [j for j in nb(i) if sym[j] == "H"]; h3 += hs
            if hs:
                cnt[len(hs)] += len(hs)
    return sorted(h3), cnt


def stick_sums(f, I, Lmw, h3):
    """f scaled cm^-1, I km/mol, Lmw (3N, modes) mass-weighted orthonormal eigenvectors"""
    idx = np.r_[[3 * i + k for i in h3 for k in range(3)]].astype(int)
    p = (Lmw[idx] ** 2).sum(0) if len(idx) else np.zeros(len(f))
    ch = (f >= CHS[0]) & (f <= CHS[1]); al = ch & (p > PCUT); ar = ch & ~al
    w = lambda m, win: float(I[m & (f >= win[0]) & (f <= win[1])].sum())
    return dict(I_aliph=float(I[al].sum()), I_aliph_in34=w(al, W34), I_aliph_above34=float(I[al & (f > W34[1])].sum()),
                I_arom33=float(I[ar].sum()), I_arom_in34=w(ar, W34), I_cut34=w(ch, W34),
                n_ambig=int((ch & (p > 0.2) & (p < 0.8)).sum()))


def info(job):
    r = np.load(f"{O}/ref/ref_{job}.npz", allow_pickle=True); sym = [str(s) for s in r["symbols"]]; P = r["pos"]
    h3, cnt = sp3_h(sym, P)
    d = dict(job=job, NC=sym.count("C"), NH=sym.count("H"), H_CH3=cnt[3], H_CH2=cnt[2], H_CH=cnt[1])
    d.update({k: v for k, v in stick_sums(r["wn"] * SCALE, r["I"], r["L"], h3).items()})
    g = f"{GAPFILL}/{job}.json"
    if os.path.exists(g):
        j = json.load(open(g)); n = len(j["sym"]); assert j["sym"] == sym
        H = np.load(g[:-5] + ".hess.npy").transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
        mm = np.repeat([MASS[s] for s in sym], 3); w, v = np.linalg.eigh(H / np.sqrt(np.outer(mm, mm)))
        # match modes above 2000 cm^-1 only: methyl torsions with small imaginary frequencies reorder the low end
        f = np.sign(w) * np.sqrt(abs(w)) * 5140.487; fd = np.array(j["freq"]); hi, hd = f > 2000, fd > 2000
        assert hi.sum() == hd.sum() and np.abs(f[hi] - fd[hd]).max() < 0.5, job
        h3d, _ = sp3_h(sym, np.array(j["pos"]))
        d.update({k + "_dft": v for k, v in stick_sums(fd[hd] * SCALE, np.array(j["I"])[hd], v[:, hi], h3d).items()})
    hs = (d["H_CH3"] > 0, d["H_CH2"] > 0, d["H_CH"] > 0)
    d["cls"] = {(1, 0, 0): "CH3", (0, 1, 0): "CH2", (0, 1, 1): "CH2+CH"}.get(tuple(map(int, hs)), "mixed")
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--L", default="L16"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); L = a.L; log = []
    P = lambda *x: (print(*x), log.append(" ".join(str(y) for y in x)))
    sp = {r["job"]: r for r in rd(f"{O}/species.tsv")}
    inf = {j: info(j) for j in sp}
    keys = list(inf["C22H12_2347_M1_q0"])
    with open(f"{a.out}/sticks.tsv", "w") as fh:
        fh.write("\t".join(keys) + "\n")
        for j in sorted(inf):
            fh.write("\t".join(f"{inf[j].get(k, ''):.4g}" if isinstance(inf[j].get(k), float) else str(inf[j].get(k, "")) for k in keys) + "\n")
    B = {(r["species"], r["T"]): r for r in rd(f"{O}/bands/neutral_polar_{L}.tsv")}
    cores = sorted({j.rsplit("_", 2)[0] for j in sp if sp[j]["source"] == "gapfill"})
    # stick diagnostics
    for c in ("CH3", "CH2", "CH2+CH"):
        x = [inf[j] for j in inf if inf[j]["cls"] == c and "I_aliph_dft" in inf[j]]
        if x:
            P(f"sticks {c} (gap-fill, n={len(x)}): polar_v7/DFT I_aliph median {np.median([v['I_aliph'] / v['I_aliph_dft'] for v in x]):.2f};"
              f" I_arom33 polar/DFT {np.median([v['I_arom33'] / v['I_arom33_dft'] for v in x]):.2f}; aliph above 2990 (DFT) median"
              f" {np.median([v['I_aliph_above34_dft'] / max(v['I_aliph_dft'], 1e-9) for v in x]):.0%}; ambiguous modes max {max(v['n_ambig'] for v in x)}")
    lad = open(f"{a.out}/ladder_{L}.tsv", "w"); lad.write("T\tsticks\tcore\tNC\tA_core\n")
    am = open(f"{a.out}/a_model_{L}.tsv", "w"); am.write("T\tsticks\tmodel\ta0\ta1\ts_CH3\trms\tn\n")
    per = open(f"{a.out}/per_species_{L}.tsv", "w")
    per.write("T\tspecies\tsource\tcls\tNC\tN_H_aliph\tI34_b\tI34_b_se\tI33_b\tI_aliph\tI_aliph_dft\tA\tA_src\ts\ts_dft\tB_per_H\n")
    for T in TS:
        for st in ("polar", "dft"):
            sfx = "" if st == "polar" else "_dft"
            rows = [(ci, inf[f"{c}_{v}_q0"]) for ci, c in enumerate(cores) for v in ("M1", "M2", "M4")]
            y = np.array([float(B[(d["job"], T)]["3.4_b"]) for _, d in rows]); Ia = np.array([d["I_aliph" + sfx] for _, d in rows])
            nh = np.array([d["H_CH3"] for _, d in rows]); cid = np.array([ci for ci, _ in rows])
            X = np.zeros((len(y), len(cores) + 1)); X[np.arange(len(y)), cid] = 1
            out = {}
            for form, col, yy in (("s", Ia, y), ("B", nh, y - Ia)):
                X[:, -1] = col; c, *_ = np.linalg.lstsq(X, yy, rcond=None); res = yy - X @ c
                s2 = (res ** 2).sum() / (len(y) - X.shape[1]); se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[-1, -1])
                out[form] = (c, se, np.sqrt(s2))
            c, se, rms = out["s"]; Acore = dict(zip(cores, c[:-1]))
            P(f"{L} {T} K [{st} sticks] methyl ladder: s_CH3 = {c[-1]:.3f} +- {se:.3f} (fit rms {rms:.1f});"
              f" B_CH3 = {out['B'][0][-1]:.2f} +- {out['B'][1]:.2f} km/mol per H; A_core median {np.median(c[:-1]):.1f}"
              f" [{min(c[:-1]):.1f}, {max(c[:-1]):.1f}]")
            for k, v in zip(cores, c[:-1]):
                lad.write(f"{T}\t{st}\t{k}\t{k.split('H')[0][1:]}\t{v:.4g}\n")
            # primary: A = a0 + a1 * I_arom33 (the species' own aromatic C-H stretch sticks, polar_v7), fitted jointly with
            # s_CH3 on the 39 methyl species; each CH3 replaces an aromatic H, so a per-core constant A is biased
            ar = np.array([d["I_arom33"] for _, d in rows]); D = X[:, :-1]
            fits = {}
            for name, Xa in (("a0+a1*I_arom33", np.c_[np.ones_like(y), ar, Ia]), ("core+a1*I_arom33", np.c_[D, ar, Ia])):
                cc, *_ = np.linalg.lstsq(Xa, y, rcond=None); res = y - Xa @ cc; s2 = (res ** 2).sum() / (len(y) - Xa.shape[1])
                se = np.sqrt(np.diag(s2 * np.linalg.inv(Xa.T @ Xa))); fits[name] = cc
                am.write(f"{T}\t{st}\t{name}\t{cc[0] if name[0] == 'a' else np.nan:.4g}\t{cc[-2]:.4g}\t{cc[-1]:.4g}\t{np.sqrt(s2):.3g}\t{len(y)}\n")
                P(f"   {name}: a1 = {cc[-2]:.4f} +- {se[-2]:.4f}, s_CH3 = {cc[-1]:.3f} +- {se[-1]:.3f}"
                  + (f", a0 = {cc[0]:.1f} +- {se[0]:.1f}" if name[0] == "a" else "") + f"; rms {np.sqrt(s2):.1f} km/mol")
            if st == "dft":
                continue
            byc = {}
            for j in sorted(sp):
                d = inf[j]; r = B[(j, T)]; core = j.rsplit("_", 2)[0]
                A_, src = fits["a0+a1*I_arom33"][0] + fits["a0+a1*I_arom33"][1] * d["I_arom33"], "a0+a1*I_arom33"
                nH = d["H_CH3"] + d["H_CH2"] + d["H_CH"]; y_ = float(r["3.4_b"])
                s_ = (y_ - A_) / d["I_aliph"]; sd = (y_ - A_) / d["I_aliph_dft"] if "I_aliph_dft" in d else np.nan
                b_ = (y_ - A_ - d["I_aliph"]) / nH
                per.write(f"{T}\t{j}\t{sp[j]['source']}\t{d['cls']}\t{d['NC']}\t{nH}\t{y_}\t{r['3.4_b_se']}\t{r['3.3_b']}\t{d['I_aliph']:.4g}\t"
                          f"{d.get('I_aliph_dft', np.nan):.4g}\t{A_:.4g}\t{src}\t{s_:.4g}\t{sd:.4g}\t{b_:.4g}\n")
                if j != "C20H16_347_q0":
                    byc.setdefault((d["cls"], sp[j]["source"]), []).append((s_, sd, b_))
            for (k, so), x in sorted(byc.items()):
                x = np.array(x)
                P(f"   {k:7s} {so:7s} n={len(x):2d}: s {np.median(x[:, 0]):.2f} [{np.percentile(x[:, 0], 10):.2f}, {np.percentile(x[:, 0], 90):.2f}]"
                  f"  s_dft {np.nanmedian(x[:, 1]) if np.isfinite(x[:, 1]).any() else np.nan:.2f}"
                  f"  B/H {np.median(x[:, 2]):.1f} [{np.percentile(x[:, 2], 10):.1f}, {np.percentile(x[:, 2], 90):.1f}] km/mol")
        g = [inf[j] for j in sp if inf[j]["I_arom33"] > 1]   # a few fully hydrogenated edges have no aromatic C-H
        P(f"   3.3_b / I_arom33 (polar_v7 sticks) median {np.median([float(B[(d['job'], T)]['3.3_b']) / d['I_arom33'] for d in g]):.2f};"
          f" (3.4_b+3.3_b) / (I_aliph+I_arom33) median {np.median([(float(B[(d['job'], T)]['3.4_b']) + float(B[(d['job'], T)]['3.3_b'])) / (d['I_aliph'] + d['I_arom33']) for d in g]):.2f}")
    lad.close(); am.close(); per.close()
    open(f"{a.out}/summary_{L}.txt", "w").write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
