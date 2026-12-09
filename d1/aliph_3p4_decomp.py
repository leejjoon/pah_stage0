# SPHEREx Stage 1 Phase 1: decomposition of the baseline-subtracted cation 3.4 um window (2750-2990 cm^-1, scaled) into
# an aromatic-core background, the harmonic fundamentals and a per-aliphatic-H non-fundamental term (coordinator
# 2026-12-07 21:27, item 2):  I_3.4_b(T) = A_arom(T) + I_harm,3.4 + B_x(T) * N_H,x  (x = CH3, CH2, CH, planar CH2)
#   python aliph_3p4_decomp.py <out dir> [--L L16|L5]
# Inputs (aliph_band_integrals.py tables): D1 aromatic cations (polar_v7) cation_mlmd_v1/bands/d1_polar_<L>.tsv; S1
# gap-fill cations (hyb and polar_v7) cation_mlmd_v{1,2}/bands/s1_{hyb,polar}_<L>.tsv (v2 = the 27 chiral cations
# rerun with the mirror-aware hyb; v1 rows of those are dropped). Harmonic sticks: PAHdb v4.00 (scaled as stored) for
# D1, the Gate S0 B3LYP/6-31G* cation results (aliph_gapfill_dft_v1/results, frequencies x mlmd_spectra.SCALE) for S1.
# Steps:
#  1. A_arom on the 100 D1 aromatic cations, per T: robust (Huber) fits a + b N_C and a N_C + b I0_3.3 (0 K stick sum
#     of the 3.3 window, which slice/emission.py has for every species); residual scatter = A_arom's uncertainty.
#  2. Methyl ladder M1/M2/M4 of the 13 cores, per T: 3.4_b - I_harm,3.4 = A_core + B_CH3 N_H,CH3 with one intercept per
#     core and a common slope; A_core compared with the D1 model at the core's N_C (the direct 3.4 um transfer test).
#  3. Other carriers: B per aliphatic H = (3.4_b - I_harm,3.4 - A) / N_H with A = the core's ladder intercept (H2, H2t)
#     or the D1 model (PAHdb 'cat' cations); C20H16_347_cat (4 conformers) excluded.
# Also s = (3.4_b - A) / I_harm,3.4 per class: the multiplicative form (B = 0) of README section 6, step 4.
# Out: <out>/a_arom_<L>.tsv, ladder_{hyb,polar}_<L>.tsv, per_species_{hyb,polar}_<L>.tsv, summary_<L>.txt;
# d1_sticks.tsv (PAHdb cache).
import argparse, csv, glob, gzip, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlmd_spectra import SCALE  # noqa: E402

S = "/var/tmp/jjlee-pah/spherex_s1"
PAHDB = "/var/tmp/jjlee-pah/data/pahdb-complete-theoretical-v4.00.xml"
GAPFILL = f"{S}/aliph_gapfill_dft_v1/results"
W34, W33 = (2750, 2990), (2995, 3200)
TS = ("300", "600", "900")


def rd(p):
    return list(csv.DictReader(open(p), delimiter="\t"))


def huber(X, y, k=1.345, it=50):
    c = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(it):
        r = y - X @ c; s = 1.4826 * np.median(np.abs(r - np.median(r))) or 1.0
        w = np.minimum(1, k * s / np.maximum(np.abs(r), 1e-12)); sw = np.sqrt(w)
        c = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    r = y - X @ c
    return c, r, 1.4826 * np.median(np.abs(r))


def d1_sticks(uids, cache):
    if os.path.exists(cache):
        return {r["uid"]: r for r in rd(cache)}
    import xml.etree.ElementTree as ET
    out = {}; want = set(uids)
    for ev, el in ET.iterparse(PAHDB, events=("end",)):
        if el.tag.endswith("specie"):
            u = el.get("uid")
            if u in want:
                f, I = [], []
                for m in el.iter():
                    if m.tag.endswith("mode"):
                        fr = [c for c in m if c.tag.endswith("frequency")]; it = [c for c in m if c.tag.endswith("intensity")]
                        if fr and it:
                            f.append(float(fr[0].text)); I.append(float(it[0].text))
                f, I = np.array(f), np.array(I)
                g = lambda w: float(I[(f >= w[0]) & (f <= w[1])].sum())
                out[u] = dict(uid=u, I0_34=g(W34), I0_33=g(W33))
            el.clear()
    with open(cache, "w") as fh:
        fh.write("uid\tI0_34\tI0_33\n")
        for u, r in sorted(out.items()):
            fh.write(f"{u}\t{r['I0_34']:.4f}\t{r['I0_33']:.4f}\n")
    return {u: {k: str(v) for k, v in r.items()} for u, r in out.items()}


def s1_info(job):
    d = json.load(open(f"{GAPFILL}/{job}.json")); f = np.array(d["freq"]) * SCALE; I = np.array(d["I"])
    sym = d["sym"]; P = np.array(d["pos"]); dd = np.linalg.norm(P[:, None] - P[None], axis=-1)
    nb = lambda i: [j for j in range(len(sym)) if j != i and dd[i, j] < (1.2 if sym[j] == "H" else 1.75)]
    cnt = {1: 0, 2: 0, 3: 0}
    for i, s in enumerate(sym):
        if s == "C" and len(nb(i)) == 4:
            h = sum(sym[j] == "H" for j in nb(i)); cnt[h] = cnt.get(h, 0) + h
    g = lambda w: float(I[(f >= w[0]) & (f <= w[1]) & (f > 0)].sum())
    return dict(NC=sym.count("C"), NH=sym.count("H"), H_CH3=cnt[3], H_CH2=cnt[2], H_CH=cnt[1], I0_34=g(W34), I0_33=g(W33))


def s1_bands(kind, L):
    rows = {}
    v2 = {r["species"] for r in rd(f"{S}/cation_mlmd_v2/bands/s1_{kind}_{L}.tsv")}
    for r in rd(f"{S}/cation_mlmd_v1/bands/s1_{kind}_{L}.tsv"):
        if r["species"] not in v2:
            rows[(r["species"], r["T"])] = r
    for r in rd(f"{S}/cation_mlmd_v2/bands/s1_{kind}_{L}.tsv"):
        rows[(r["species"], r["T"])] = r
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--L", default="L16"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); L = a.L; log = []
    P = lambda *x: (print(*x), log.append(" ".join(str(y) for y in x)))
    # 1. A_arom on D1
    D = rd(f"{S}/cation_mlmd_v1/bands/d1_polar_{L}.tsv")
    uid = lambda sp: re.search(r"v4u(\d+)", sp).group(1)
    st = d1_sticks(sorted({uid(r["species"]) for r in D}), f"{a.out}/d1_sticks.tsv")
    A = {}
    with open(f"{a.out}/a_arom_{L}.tsv", "w") as fh:
        fh.write("T\tmodel\tc0\tc1\trms\trobust_sigma\tn\toutliers(>3 sigma)\n")
        for T in TS:
            r = [x for x in D if x["T"] == T]
            nc = np.array([float(re.match(r"C(\d+)", x["species"]).group(1)) for x in r])
            i33 = np.array([float(st[uid(x["species"])]["I0_33"]) for x in r]); y = np.array([float(x["3.4_b"]) for x in r])
            for name, X in (("a+b*NC", np.c_[np.ones_like(nc), nc]), ("a*NC+b*I0_33", np.c_[nc, i33])):
                c, res, sg = huber(X, y)
                out = [f"{x['species']}({v:+.0f})" for x, v in zip(r, res) if abs(v) > 3 * sg]
                fh.write(f"{T}\t{name}\t{c[0]:.4g}\t{c[1]:.4g}\t{np.sqrt(np.mean(res**2)):.3g}\t{sg:.3g}\t{len(y)}\t{','.join(out)}\n")
                A[(T, name)] = (c, sg)
                P(f"A_arom {L} {T} K {name}: c = {c.round(4)}, rms {np.sqrt(np.mean(res**2)):.1f}, robust sigma {sg:.1f} km/mol;"
                  f" median 3.4_b {np.median(y):.1f}; >3 sigma: {len(out)}")
    Amod = lambda T, nc: A[(T, "a+b*NC")][0] @ [1, nc]
    # 2/3. S1
    info = {}
    for kind in ("hyb", "polar"):
        B = s1_bands(kind, L)
        for (sp, T) in B:
            job = sp
            if job not in info:
                info[job] = s1_info(job)
        cores = sorted({sp.rsplit("_", 2)[0] for sp, T in B if not sp.endswith("_cat_q1")})
        lad = open(f"{a.out}/ladder_{kind}_{L}.tsv", "w"); lad.write("T\tcore\tNC_core\tA_core\tA_D1(NC)\tA_core-A_D1\n")
        per = open(f"{a.out}/per_species_{kind}_{L}.tsv", "w")
        per.write("T\tspecies\tclass\tNC\tH_CH3\tH_CH2\tH_CH\tI34_b\tI34_b_se\tI_harm34\tA_used\tA_src\texcess\tB_per_H\n")
        for T in TS:
            # ladder: y = A_core[c] + b*N_H,CH3, y = 3.4_b - I_harm
            rows, yv, cid = [], [], []
            for ci, c in enumerate(cores):
                for v in ("M1", "M2", "M4"):
                    sp = f"{c}_{v}_q1"; inf = info[sp]
                    rows.append(inf["H_CH3"]); yv.append(float(B[(sp, T)]["3.4_b"]) - inf["I0_34"]); cid.append(ci)
            X = np.zeros((len(yv), len(cores) + 1)); X[np.arange(len(yv)), cid] = 1; X[:, -1] = rows
            c, *_ = np.linalg.lstsq(X, np.array(yv), rcond=None); res = np.array(yv) - X @ c
            dof = len(yv) - X.shape[1]; s2 = (res ** 2).sum() / dof; cov = s2 * np.linalg.inv(X.T @ X)
            bCH3, bse = c[-1], np.sqrt(cov[-1, -1]); Acore = dict(zip(cores, c[:-1]))
            # per-core slopes, for the spread
            pc = []
            for ci, cc in enumerate(cores):
                k = np.array(cid) == ci; pc.append(np.polyfit(np.array(rows)[k], np.array(yv)[k], 1)[0])
            dA = []
            for cc in cores:
                ncc = info[f"{cc}_H2_q1"]["NC"]; ad = Amod(T, ncc); dA.append(Acore[cc] - ad)
                lad.write(f"{T}\t{cc}\t{ncc}\t{Acore[cc]:.4g}\t{ad:.4g}\t{Acore[cc]-ad:.4g}\n")
            sgA = A[(T, "a+b*NC")][1]
            P(f"{kind} {L} {T} K methyl ladder: B_CH3 (non-fund., per H) = {bCH3:.2f} +- {bse:.2f} km/mol; per-core slopes"
              f" median {np.median(pc):.2f} [{min(pc):.2f}, {max(pc):.2f}]; fit rms {np.sqrt(s2):.1f}; I_harm,3.4 per CH3-H"
              f" median {np.median([info[f'{cc}_M4_q1']['I0_34'] / 12 for cc in cores]):.2f}")
            P(f"   A_core - A_D1(N_C): median {np.median(dA):+.1f}, range [{min(dA):+.1f}, {max(dA):+.1f}] km/mol"
              f" (D1 robust sigma {sgA:.1f}); A_core median {np.median(list(Acore.values())):.1f}")
            byc, byc_s = {}, {}
            for (sp, TT), r in sorted(B.items()):
                if TT != T or sp == "C20H16_347_cat_q1":
                    continue
                inf = info[sp]; v = sp.rsplit("_", 2)[1]; core = sp.rsplit("_", 2)[0]
                cls = {"M1": "CH3", "M2": "CH3", "M4": "CH3", "H2": "CH2", "H2t": "CH2+CH"}.get(v)
                if v == "cat":
                    cls = "cat_CH2" if inf["H_CH2"] else "cat_CH"
                Au, src = (Acore[core], "ladder") if core in Acore else (Amod(T, inf["NC"]), "D1")
                nh = inf["H_CH3"] + inf["H_CH2"] + inf["H_CH"]
                ex = float(r["3.4_b"]) - inf["I0_34"] - Au; bp = ex / nh
                byc.setdefault(cls, []).append(bp); byc_s.setdefault(cls, []).append((ex + inf["I0_34"]) / inf["I0_34"] if inf["I0_34"] > 1 else np.nan)
                per.write(f"{T}\t{sp}\t{cls}\t{inf['NC']}\t{inf['H_CH3']}\t{inf['H_CH2']}\t{inf['H_CH']}\t{r['3.4_b']}\t{r['3.4_b_se']}\t"
                          f"{inf['I0_34']:.4g}\t{Au:.4g}\t{src}\t{ex:.4g}\t{bp:.4g}\n")
            P("   s = (3.4_b - A) / I_harm,3.4 (median [p10, p90]): " + "; ".join(
                f"{k} {np.nanmedian(x):.2f} [{np.nanpercentile(x, 10):.2f}, {np.nanpercentile(x, 90):.2f}]" for k, x in sorted(byc_s.items())))
            P("   B per aliphatic H (median [p10, p90], n): " + "; ".join(
                f"{k} {np.median(x):.1f} [{np.percentile(x, 10):.1f}, {np.percentile(x, 90):.1f}] n={len(x)}" for k, x in sorted(byc.items())))
        lad.close(); per.close()
    open(f"{a.out}/summary_{L}.txt", "w").write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
