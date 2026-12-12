# SPHEREx Stage 1 Phase 1, coordinator decisions of 2026-12-12 16:37 (shared notes), items 1 and 2:
#  1. Refit the cation 3.4 um decomposition (d1/aliph_3p4_decomp.py) with the neutral conventions
#     (d1/aliph_3p4_decomp_neutral.py): I_aliph = C-H stretch sticks tagged by sp3-H participation (> 0.5), not the
#     2750-2990 window sum, and the aromatic background  A_cat = a0 + a1 N_C + a2 I_arom,3.3  (N_C for the skeletal
#     overtones and combinations, I_arom,3.3 for the aromatic H that each CH3 replaces). Fitted per T jointly with
#     s_CH3 on the 100 D1 aromatic cations (I_aliph = 0; polar_v7 spectra, PAHdb sticks) and the 39 gap-fill methyl
#     cations; the fit on the 39 methyl cations alone is the check.
#  2. Residual background: the 3.3 um wing that slice/emission.py already puts into the 3.4 window. Each species' 0 K
#     aromatic C-H stretch sticks are broadened as emission.py does at temperature T (3.3 um position and strength
#     rules, size terms where > 2 se; Lorentzian of the CH-stretch line family's FWHM; neutral tables
#     d1/tdep_rules_v1_clean.csv + d1/perline_widths_v2_clean.csv, cation tables d1/tdep_rules_cation_v1.csv +
#     d1/perline_widths_cation_v1.csv, the v5 production set), as an absorption profile (no Planck factor), and
#     integrated over 2750-2990 cm^-1 after the same baseline as the MLMD bands (aliph_band_integrals.py: line through
#     the medians of 2620-2700 and 3230-3310). W = that integral. Then the same fits on y - W give
#     dA = A - W, the part emission.py must still add, and its species scatter. T = the replica-mean T_nve.
# Sticks: neutrals and S1 cations with polar_v7 spectra: the v8 modes with polar_v7 intensities (ref/); S1 cations
# with hyb spectra: the B3LYP/6-31G* gap-fill modes and intensities (the hyb dipole carries the DFT polar tensors);
# D1 cations: PAHdb v4.00 (scaled as stored; every C-H stretch aromatic). Frequencies of ref/ and DFT x SCALE.
#   python aliph_3p4_refit.py <out dir> [--L L16|L5]
# Out: sticks.tsv, wing_<L>.tsv (per species and T: y = 3.4_b, W, sticks), fits_<L>.tsv, per_species_<L>.tsv,
# summary_<L>.txt.
import argparse, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "slice"))
from mlmd_spectra import SCALE  # noqa: E402
from aliph_3p4_decomp import huber, rd, s1_bands, PAHDB, TS  # noqa: E402
from aliph_3p4_decomp_neutral import sp3_h, CHS, PCUT, MASS  # noqa: E402
from emission import load_rules  # noqa: E402

S = "/var/tmp/jjlee-pah/spherex_s1"; GAPFILL = f"{S}/aliph_gapfill_dft_v1/results"
W34, W33, LO, HI = (2750, 2990), (2995, 3200), (2620, 2700), (3230, 3310)
G = np.arange(2300.0, 3700.0, 0.25)
RN = load_rules(os.path.join(HERE, "tdep_rules_v1_clean.csv"), os.path.join(HERE, "perline_widths_v2_clean.csv"))
RQ = load_rules(os.path.join(HERE, "tdep_rules_cation_v1.csv"), os.path.join(HERE, "perline_widths_cation_v1.csv"), base=RN)
VAR = {"M1": "CH3", "M2": "CH3", "M4": "CH3", "H2": "CH2", "H2t": "CH2+CH"}


def tag(f, I, Lmw, h3):
    idx = np.r_[[3 * i + k for i in h3 for k in range(3)]].astype(int)
    p = (Lmw[idx] ** 2).sum(0) if len(idx) else np.zeros(len(f))
    ch = (f >= CHS[0]) & (f <= CHS[1])
    return f[ch], I[ch], p[ch] > PCUT


def sticks_ref(path):
    r = np.load(path, allow_pickle=True); sym = [str(s) for s in r["symbols"]]; h3, cnt = sp3_h(sym, r["pos"])
    return (*tag(r["wn"] * SCALE, r["I"], r["L"], h3), sym.count("C"), cnt)


def sticks_dft(job):
    j = json.load(open(f"{GAPFILL}/{job}.json")); sym = j["sym"]; n = len(sym)
    H = np.load(f"{GAPFILL}/{job}.hess.npy").transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    mm = np.repeat([MASS[s] for s in sym], 3); w, v = np.linalg.eigh(H / np.sqrt(np.outer(mm, mm)))
    f = np.sign(w) * np.sqrt(abs(w)) * 5140.487; fd = np.array(j["freq"]); hi, hd = f > 2000, fd > 2000
    assert hi.sum() == hd.sum() and np.abs(f[hi] - fd[hd]).max() < 0.5, job
    h3, cnt = sp3_h(sym, np.array(j["pos"]))
    return (*tag(fd[hd] * SCALE, np.array(j["I"])[hd], v[:, hi], h3), sym.count("C"), cnt)


def sticks_pahdb(uids, cache):
    if os.path.exists(cache):
        out = {}
        for r in rd(cache):
            out.setdefault(r["uid"], ([], []))
            out[r["uid"]][0].append(float(r["f"])); out[r["uid"]][1].append(float(r["I"]))
        return {u: (np.array(f), np.array(I)) for u, (f, I) in out.items()}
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
                        if fr and it and CHS[0] <= float(fr[0].text) <= CHS[1]:
                            f.append(float(fr[0].text)); I.append(float(it[0].text))
                out[u] = (np.array(f), np.array(I))
            el.clear()
    with open(cache, "w") as fh:
        fh.write("uid\tf\tI\n")
        for u in sorted(out):
            for x, y in zip(*out[u]):
                fh.write(f"{u}\t{x:.3f}\t{y:.5g}\n")
    return out


def wing(f, I, nc, T, q):
    """3.4_b of the aromatic sticks (f, I) broadened as slice/emission.py does at T (charge q)."""
    R, W = RQ if q else RN
    x = np.log10(nc / 50.0); dTe = (min(max(T, 300.0), 1200.0) - 300.0) / 100.0
    ps = R["3.3"]["pos"][0] + R["3.3"]["pos"][1] * x; ss = R["3.3"]["strength"][0] + R["3.3"]["strength"][1] * x
    w0, ws = next((a, s) for lo, hi, a, s in W if lo == 2800)
    p = f + ps * dTe; g = np.clip(1 + ss * dTe, 0.5, 2.0); gam = 0.5 * (w0 + ws * dTe)
    y = (I * g / np.pi * gam / ((G[:, None] - p[None]) ** 2 + gam ** 2)).sum(1)
    yl = np.median(y[(G >= LO[0]) & (G <= LO[1])]); yh = np.median(y[(G >= HI[0]) & (G <= HI[1])])
    b = yl + (yh - yl) * (G - np.mean(LO)) / (np.mean(HI) - np.mean(LO))
    return tuple(float((y - b)[(G >= w[0]) & (G <= w[1])].sum() * (G[1] - G[0])) for w in (W34, W33))


def fit(X, y, robust):
    if robust:
        c, r, sg = huber(X, y)
    else:
        c = np.linalg.lstsq(X, y, rcond=None)[0]; r = y - X @ c; sg = 1.4826 * np.median(np.abs(r))
    dof = max(len(y) - X.shape[1], 1); cov = (r ** 2).sum() / dof * np.linalg.pinv(X.T @ X)
    return c, np.sqrt(np.diag(cov)), r, sg


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--L", default="L16"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); L = a.L; log = []
    P = lambda *x: (print(*x, flush=True), log.append(" ".join(str(y) for y in x)))
    P(f"rules: neutral 3.3 pos {RN[0]['3.3']['pos']}, strength {RN[0]['3.3']['strength']}, CH FWHM "
      f"{next((a, s) for lo, hi, a, s in RN[1] if lo == 2800)}; cation pos {RQ[0]['3.3']['pos']}, strength "
      f"{RQ[0]['3.3']['strength']}, CH FWHM {next((a, s) for lo, hi, a, s in RQ[1] if lo == 2800)}")
    # ---- species: (set, kind) -> {job: dict(f, I, al, NC, cls, H)} and bands {(job, T): row}
    st, bands = {}, {}
    # neutrals (polar_v7)
    O = f"{S}/neutral_mlmd_v1"; sp = {r["job"]: r for r in rd(f"{O}/species.tsv")}
    st[("neu", "polar")] = {}
    for j in sp:
        f, I, al, nc, cnt = sticks_ref(f"{O}/ref/ref_{j}.npz")
        hs = tuple(int(cnt[k] > 0) for k in (3, 2, 1))
        cls = {(1, 0, 0): "CH3", (0, 1, 0): "CH2", (0, 1, 1): "CH2+CH"}.get(hs, "mixed")
        st[("neu", "polar")][j] = dict(f=f, I=I, al=al, NC=nc, cls=cls, src=sp[j]["source"],
                                       core=j.rsplit("_", 2)[0] if sp[j]["source"] == "gapfill" else j)
    bands[("neu", "polar")] = {(r["species"], r["T"]): r for r in rd(f"{O}/bands/neutral_polar_{L}.tsv")}
    # S1 cations: hyb -> DFT sticks, polar -> ref sticks
    for kind in ("hyb", "polar"):
        B = s1_bands(kind, L); bands[("cat", kind)] = B; st[("cat", kind)] = {}
        for j in sorted({k[0] for k in B}):
            if kind == "hyb":
                f, I, al, nc, cnt = sticks_dft(j)
            else:
                v2 = f"{S}/cation_mlmd_v2/ref/ref_{j}.npz"
                f, I, al, nc, cnt = sticks_ref(v2 if os.path.exists(v2) else f"{S}/cation_mlmd_v1/ref/ref_{j}.npz")
            v = j.rsplit("_", 2)[1]; cls = VAR.get(v) or ("cat_CH2" if cnt[2] else "cat_CH")
            st[("cat", kind)][j] = dict(f=f, I=I, al=al, NC=nc, cls=cls, src="gapfill" if v in VAR else "pahdb",
                                        core=j.rsplit("_", 2)[0] if v in VAR else j)
    # D1 aromatic cations (polar_v7 spectra, PAHdb sticks)
    D = rd(f"{S}/cation_mlmd_v1/bands/d1_polar_{L}.tsv"); uid = lambda s: re.search(r"v4u(\d+)", s).group(1)
    pd = sticks_pahdb(sorted({uid(r["species"]) for r in D}), f"{a.out}/d1_sticks_ch.tsv")
    d1 = {r["species"]: dict(f=pd[uid(r["species"])][0], I=pd[uid(r["species"])][1],
                             al=np.zeros(len(pd[uid(r["species"])][0]), bool),
                             NC=int(re.match(r"C(\d+)", r["species"]).group(1)), cls="arom", src="d1", core=r["species"]) for r in D}
    d1b = {(r["species"], r["T"]): r for r in D}
    for k in (("cat", "hyb"), ("cat", "polar")):
        st[k].update(d1); bands[k].update(d1b)
    # ---- per species and T: y, W, sums
    with open(f"{a.out}/sticks.tsv", "w") as fh:
        fh.write("set\tkind\tspecies\tsrc\tcls\tNC\tI_aliph\tI_aliph_in34\tI_arom33\tn_aliph\n")
        for (s_, k_), dd in st.items():
            for j, d in sorted(dd.items()):
                d["Ial"] = float(d["I"][d["al"]].sum()); d["Iar"] = float(d["I"][~d["al"]].sum())
                d["Ial34"] = float(d["I"][d["al"] & (d["f"] >= W34[0]) & (d["f"] <= W34[1])].sum())
                fh.write(f"{s_}\t{k_}\t{j}\t{d['src']}\t{d['cls']}\t{d['NC']}\t{d['Ial']:.4g}\t{d['Ial34']:.4g}\t{d['Iar']:.4g}\t{int(d['al'].sum())}\n")
    rows = {}
    wf = open(f"{a.out}/wing_{L}.tsv", "w")
    wf.write("set\tkind\tspecies\tsrc\tcls\tT\tT_nve\tNC\tI_aliph\tI_arom33\t3.4_b\t3.4_b_se\tW\t3.3_b\tW33\n")
    for key, B in bands.items():
        for (j, T), r in sorted(B.items()):
            d = st[key][j]; Tn = float(r["T_nve"]); Wv, W3 = wing(d["f"][~d["al"]], d["I"][~d["al"]], d["NC"], Tn, key[0] == "cat")
            rows[(key, j, T)] = dict(d, y=float(r["3.4_b"]), y33=float(r["3.3_b"]), W=Wv, W33=W3, T_nve=Tn, j=j)
            wf.write(f"{key[0]}\t{key[1]}\t{j}\t{d['src']}\t{d['cls']}\t{T}\t{Tn:.1f}\t{d['NC']}\t{d['Ial']:.4g}\t{d['Iar']:.4g}\t"
                     f"{r['3.4_b']}\t{r['3.4_b_se']}\t{Wv:.4g}\t{r['3.3_b']}\t{W3:.4g}\n")
    wf.close()
    # ---- fits
    ff = open(f"{a.out}/fits_{L}.tsv", "w"); ff.write("set\tkind\tT\ttarget\tsample\tmodel\tcoef\tse\ts_CH3\ts_CH3_se\trms\trobust_sigma\tn\n")
    pf = open(f"{a.out}/per_species_{L}.tsv", "w")
    pf.write("set\tkind\tT\tspecies\tsrc\tcls\tNC\tI_aliph\tI_aliph_in34\tI_arom33\t3.4_b\tW\tA\tdA\ts\ts_win\n")
    MODELS = {"neu": [("a0+a1*Iar", ("1", "Iar")), ("a0+a1*NC", ("1", "NC")), ("a0+a1*NC+a2*Iar", ("1", "NC", "Iar")), ("core+a*Iar", ())],
              "cat": [("a0+a1*NC+a2*Iar", ("1", "NC", "Iar")), ("a0+a1*NC", ("1", "NC")), ("core+a*Iar", ())]}
    col = lambda R, c: np.array([1.0 if c == "1" else float(x[c] if c in ("NC",) else x[c]) for x in R])
    for key in (("neu", "polar"), ("cat", "hyb"), ("cat", "polar")):
        P(f"===== {key[0]} {key[1]} {L}")
        for T in TS:
            R = [v for (k, j, TT), v in rows.items() if k == key and TT == T]
            meth = [v for v in R if v["cls"] == "CH3" and v["src"] == "gapfill"]
            arom = [v for v in R if v["src"] == "d1"]
            Wm = np.median([v["W"] for v in arom or meth]); Am = np.median([v["y"] for v in arom]) if arom else np.nan
            if arom:
                P(f"{T} K D1 aromatic cations (n={len(arom)}): 3.4_b median {Am:.1f}, W (emission.py 3.3 wing) median {Wm:.1f},"
                  f" W/3.4_b median {np.median([v['W'] / v['y'] for v in arom if v['y'] > 5]):.2f}; 3.4_b - W median"
                  f" {np.median([v['y'] - v['W'] for v in arom]):+.1f}, robust sigma "
                  f"{1.4826 * np.median(np.abs(np.array([v['y'] - v['W'] for v in arom]) - np.median([v['y'] - v['W'] for v in arom]))):.1f}")
            else:
                P(f"{T} K W (emission.py 3.3 wing) median over the 39 methyl species {Wm:.1f} km/mol")
            for nm, RR in (("D1 aromatic", arom), ("gap-fill methyl", meth)):
                if RR:
                    q = lambda f: np.median([f(v) for v in RR])
                    P(f"   {T} K {nm}: 3.3_b / I_arom33 {q(lambda v: v['y33'] / v['Iar']):.2f}; rule-broadened W33 / I_arom33 "
                      f"{q(lambda v: v['W33'] / v['Iar']):.2f}; (3.4_b + 3.3_b) / (I_aliph + I_arom33) "
                      f"{q(lambda v: (v['y'] + v['y33']) / (v['Ial'] + v['Iar'])):.2f}; aliph above 2990 / I_aliph "
                      f"{q(lambda v: (v['Ial'] - v['Ial34']) / v['Ial'] if v['Ial'] > 0 else 0):.2f}; 3.3_b / (I_arom33 + I_aliph above 2990) "
                      f"{q(lambda v: v['y33'] / (v['Iar'] + v['Ial'] - v['Ial34'])):.2f}")
            prim = {}
            for target in ("3.4_b", "3.4_b-W"):
                for sample, RR in (("D1+methyl", arom + meth), ("methyl", meth)):
                    if not arom and sample == "D1+methyl":
                        continue
                    for mname, cols in MODELS[key[0]]:
                        if key[0] == "cat" and sample == "methyl" and mname == "a0+a1*NC" or sample != "methyl" and mname.startswith("core"):
                            continue
                        if cols:
                            X = np.c_[[col(RR, c) for c in cols]].T; X = np.c_[X, [v["Ial"] for v in RR]]
                        else:                                   # per-core offsets + a * I_arom,3.3 (within-core check)
                            cs = sorted({v["core"] for v in RR}); X = np.c_[np.array([[v["core"] == c for c in cs] for v in RR], float),
                                                                         [v["Iar"] for v in RR], [v["Ial"] for v in RR]]
                        y = np.array([v["y"] - (v["W"] if target == "3.4_b-W" else 0) for v in RR])
                        c, se, r, sg = fit(X, y, robust=bool(arom))
                        rms = np.sqrt(np.mean(r ** 2))
                        if mname.startswith("core"):
                            c, se = c[-2:], se[-2:]
                        ff.write(f"{key[0]}\t{key[1]}\t{T}\t{target}\t{sample}\t{mname}\t{','.join(f'{x:.4g}' for x in c[:-1])}\t"
                                 f"{','.join(f'{x:.3g}' for x in se[:-1])}\t{c[-1]:.4g}\t{se[-1]:.3g}\t{rms:.3g}\t{sg:.3g}\t{len(y)}\n")
                        P(f"   {T} K {target:8s} {sample:9s} {mname:16s} coef " + ", ".join(f"{x:.4g}+-{e:.2g}" for x, e in zip(c[:-1], se[:-1]))
                          + f"; s_CH3 {c[-1]:.3f}+-{se[-1]:.3f}; rms {rms:.1f}, robust sigma {sg:.1f} (n={len(y)})")
                        if mname == MODELS[key[0]][0][0] and sample == ("D1+methyl" if arom else "methyl"):
                            prim[target] = (c, cols, sg)
            # per species with the primary model: A, dA = A - W, s
            cA, cols, sgA = prim["3.4_b"]; cD, _, sgD = prim["3.4_b-W"]
            byc = {}
            for v in R:
                xv = [1.0 if c == "1" else float(v[c]) for c in cols]
                A = float(np.dot(cA[:-1], xv)); dA = float(np.dot(cD[:-1], xv)) if v["src"] != "d1" else v["y"] - v["W"]
                s = (v["y"] - A) / v["Ial"] if v["Ial"] > 1 else np.nan
                sw = (v["y"] - A) / v["Ial34"] if v["Ial34"] > 1 else np.nan
                pf.write(f"{key[0]}\t{key[1]}\t{T}\t{v['j']}\t{v['src']}\t{v['cls']}\t{v['NC']}\t{v['Ial']:.4g}\t{v['Ial34']:.4g}\t{v['Iar']:.4g}\t"
                         f"{v['y']:.4g}\t{v['W']:.4g}\t{A:.4g}\t{dA:.4g}\t{s:.4g}\t{sw:.4g}\n")
                if v["src"] != "d1" and not v["j"].startswith("C20H16_347"):
                    byc.setdefault((v["cls"], v["src"]), []).append((s, A, v["W"], dA, sw))
            for (c_, s_), x in sorted(byc.items()):
                x = np.array(x)
                P(f"   {T} K {c_:7s} {s_:7s} n={len(x):2d}: s {np.nanmedian(x[:, 0]):.2f} [{np.nanpercentile(x[:, 0], 10):.2f},"
                  f" {np.nanpercentile(x[:, 0], 90):.2f}]  s_win {np.nanmedian(x[:, 4]):.2f}  A {np.median(x[:, 1]):.1f}  W {np.median(x[:, 2]):.1f}  dA {np.median(x[:, 3]):+.1f}")
            P(f"   {T} K dA scatter (robust sigma of the 3.4_b-W fit) {sgD:.1f} km/mol; of the 3.4_b fit {sgA:.1f}")
    ff.close(); pf.close()
    open(f"{a.out}/summary_{L}.txt", "w").write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
