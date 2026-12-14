# SPHEREx Stage 1 Phase 1 Step 3 (coordinator 2026-12-12 16:37 item 3, resolutions of 21:45): carrier-split C-H stretch
# temperature rules on the MACE v8 MLMD, written as d1/tdep_rules_aliph_v1.csv and d1/perline_widths_aliph_v1.csv.
#   python aliph_rules_fit.py <out dir> [--L L16] [--iter 6] [--jobs 48]
#   python aliph_rules_fit.py --widths-from <tdep_rules_aliph_v1.csv> <perline_widths_aliph_v1.csv>
#
# Forward model = slice/emission.py's line treatment: each 0 K stick i is routed to a rule band by its frequency and
# its species' carrier class (emission.py has no eigenvectors for PAHdb sticks, so no sp3 tagging here):
#   arom carrier (no sp3 H): every C-H stretch stick -> 3.3_arom
#   CH3 carrier: f >= FA -> 3.3_arom; 2940 <= f < FA -> CH3_hi; f < 2940 -> CH3_lo
#   CH2 carrier (CH2, CH2+CH, PAHdb cation CH2/CH): f >= FA -> 3.3_arom; 2900 <= f < FA -> CH2_hi; f < 2900 -> CH2_lo
# FA = 3025 cm^-1 on the x 0.9578 scale (v8 and B3LYP/6-31G* sticks): no aromatic C-H stick of the 39 methyl species
# lies below it, while 6-52 % of their sp3-tagged CH3 intensity lies in 2995-3025 (with FA = 2995 those sticks took
# the 3.3_arom rule and the cation P3 window closed at 1.25-1.44). Another stick set (PAHdb scaling) needs its own FA.
# and broadened as  I_i g_b(T) Lorentzian(f_i + dpos_b(T), FWHM_b(T))  (absorption profile, no Planck factor), with the
# MLMD baseline (line through the medians of 2620-2700 and 3230-3310) applied to model and MLMD alike. On top, the
# residual background dA (the part of the MLMD 3.4 um band no stick model makes; refit items 1-2: ~ N_C) as flat
# densities in three windows P1 2750-2850, P2 2850-2940, P3 2940-2990 (sum = the 3.4 window), dA_P = d0_P + d1_P N_C.
# Fit, per charge and T, iterated (--iter):
#   a. per species: 3.3_arom shape (shift, FWHM, free amplitude) by least squares on 2995-3200, aliphatic part fixed;
#      g_arom (per species) closes the 3.3 window integral 3.3_b exactly.
#   b. per charge: one robust (Huber) joint fit over species and the windows P1-P3 of
#        y_P - F_arom,P = d0_P + d1_P N_C + sum_b g_b F_b,P      (b = CH3_hi, CH3_lo, CH2_hi, CH2_lo)
#      i.e. in-window sub-band strengths (s_win, not s_tagged; coordinator 21:45 A) and dA. Cations include the 100 D1
#      aromatic species (F_b = 0), which pin dA.
#   c. per aliphatic species: sub-band shapes (shift_hi, shift_lo, common aliphatic FWHM, free amplitudes) by least
#      squares on 2750-2990 of the MLMD minus the arom model minus dA.
# Rules (same statistics as tdep_rules_v1_clean.csv where per-species values exist): per species, slope against the
# replica-mean T_nve; OLS in x = log10(Nc/50) over species: value at Nc = 50, per decade, s.e., scatter (MAD).
#   3.3_arom: position, width (per-line FWHM growth), width300, strength (fraction of the 300 K value per 100 K),
#             scale300 (g at 300 K: MLMD / sticks), pos300 (MLMD - stick offset at 300 K; diagnostic, emission.py puts
#             sticks at their 0 K positions at 300 K).
#   CH3_*/CH2_*: position, width, width300, pos300 per species as above; strength and scale300 from the class fit b
#             (no size term).
#   dA_P1..3: d0, d1 at 300/600/900 K (km/mol; linear in N_C, not log).
# Closure: the rules (size terms where |b| > 2 s.e., as emission.py) forward-evaluated on every species' sticks + dA,
# against the MLMD 3.3_b, 3.4_b, sub-band windows and 3.4/3.3: median ratio per charge, carrier and T.
# Samples: neutrals 104 v8 + polar_v7 (ref sticks, v8 modes, polar_v7 I); S1 cations 86 hyb (B3LYP/6-31G* gap-fill
# sticks; v2 mirror rerun where present); D1 cations 100 polar_v7 (PAHdb v4.00 sticks). Excluded: C20H16_347 (4
# conformers), C94H26_v4u9427 (PAHdb CPHF pole, coordinator 21:45), the 3 neutral 'mixed' (CH2 and CH3) species.
# --arom-neutral <neutral_arom_mlmd_v1 dir> (2026-12-14, v2 candidate; output never replaces the committed v1 tables
# unless copied by hand): adds the 28 pure-aromatic neutrals (v8 + polar_v7, ref sticks) as q0 carrier 'arom', which
# pin the q0 dA as the D1 cations pin q1, and makes phi per charge (each charge's own aromatic species; without the
# option q0 keeps the D1 cation shape, so the fit is the v1 fit).
# --two-stage (with --arom-neutral; coordinator 2026-12-14 11:18, d1/tdep_rules_aliph_v2.csv): q0 is fitted in two
# decoupled steps instead of the joint step b; q1 is fitted as in v1.
#   B1. dA_P(0, T) = d0_P + d1_P N_C by Huber regression per window P1-P3 on the 28 aromatic neutrals only
#       (y_P - their fitted 3.3_arom model); dA_3.4 = sum over P (no shape phi).
#   B2. with dA_P fixed, (g_CH3_hi, g_CH3_lo) and (g_CH2_hi, g_CH2_lo) by Huber regression over the q0 aliphatic
#       species, rows 3.4, P1, P2, P3 weighted 2.0, 0.5, 1.0, 1.0.
#   The q0 aromatic species have no 3.3_arom row in the table (emission.py gives them the mean of the q0 CH3 and CH2
#   rules, and so does the closure here); their fitted values are in the summary. Output: tdep_rules_aliph_v2.csv,
#   perline_widths_aliph_v2.csv.
import argparse, os, re, sys
from multiprocessing import Pool
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from aliph_3p4_decomp import huber, rd, s1_bands, TS  # noqa: E402
import aliph_3p4_refit as rf  # noqa: E402

S = "/var/tmp/jjlee-pah/spherex_s1"; D1SPEC = "/var/tmp/jjlee-pah/d1/cation_rules/spec_{L}"
KM = 6.02214076e23 * 1e-5
LO, HI = (2620, 2700), (3230, 3310)
WIN = {"3.3": (2995, 3200), "3.4": (2750, 2990), "P1": (2750, 2850), "P2": (2850, 2940), "P3": (2940, 2990),
       "CH3_hi": (2940, 2995), "CH3_lo": (2850, 2940), "CH2_hi": (2900, 2965), "CH2_lo": (2740, 2900)}
PW = ("P1", "P2", "P3")
ALB = ("CH3_hi", "CH3_lo", "CH2_hi", "CH2_lo")
CARRIER = {"arom": "arom", "CH3": "CH3", "CH2": "CH2", "CH2+CH": "CH2", "cat_CH2": "CH2", "cat_CH": "CH2"}
G = np.arange(2300.0, 3700.0, 0.5)
EXCL = ("C20H16_347", "C94H26_v4u9427")


FA = 3025.0


def route(f, car):
    b = np.full(f.size, "3.3_arom", dtype=object)
    if car == "CH3":
        b[(f < FA) & (f >= 2940)] = "CH3_hi"; b[f < 2940] = "CH3_lo"
    elif car == "CH2":
        b[(f < FA) & (f >= 2900)] = "CH2_hi"; b[f < 2900] = "CH2_lo"
    return b


def baseline(x, y):
    yl = np.median(y[..., (x >= LO[0]) & (x <= LO[1])], -1); yh = np.median(y[..., (x >= HI[0]) & (x <= HI[1])], -1)
    xl, xh = np.mean(LO), np.mean(HI)
    return y - (yl[..., None] + (yh - yl)[..., None] * (x - xl) / (xh - xl))


def lor(f, I, pos, fwhm):
    g = 0.5 * fwhm
    return (I[:, None] / np.pi * g / ((G[None, :] - (f + pos)[:, None]) ** 2 + g ** 2)).sum(0) if f.size else np.zeros_like(G)


def model(sp, par, dA=None):
    """Baseline-subtracted forward spectrum on G per band: dict band -> array. par: band -> (pos shift, FWHM, g)."""
    out = {}
    for b in set(sp["band"]):
        m = sp["band"] == b; p, w, g = par[b]
        out[b] = baseline(G, lor(sp["f"][m], sp["I"][m] * g, p, w))
    if dA is not None:
        y = np.zeros_like(G)
        for P in PW:
            lo, hi = WIN[P]; y[(G >= lo) & (G < hi)] += dA[P] / (hi - lo)
        out["dA"] = y                                      # flat densities: zero at the anchors, so no baseline change
    return out


def wint(x, y, w):
    lo, hi = WIN[w]; k = (x >= lo) & (x <= hi)
    return float(y[k].sum() * (x[1] - x[0]))


def load_mlmd(path):
    z = np.load(path); f = z["freq"]; s = baseline(f, z["sigma"]) * KM
    return f, s.mean(0), float(np.mean(z["prefactor_T"]))


def samples(L, arom_neutral=None):
    """species dicts: key (charge, job) -> f, I, band, NC, carrier, cls, src, spec{T: path}."""
    out = {}
    if arom_neutral:
        import csv
        for r in csv.DictReader(open(f"{arom_neutral}/species.csv")):
            j = r["job"]; f, I, al, nc, cnt = rf.sticks_ref(f"{arom_neutral}/ref/ref_{j}.npz")
            assert not al.any(), j
            out[(0, j)] = dict(f=f, I=I, NC=nc, cls="arom", src="arom_neutral",
                               spec={T: f"{arom_neutral}/spec/polar_{L}/{T}/{j}_{T}K.npz" for T in TS})
    O = f"{S}/neutral_mlmd_v1"
    for j, r in {r["job"]: r for r in rd(f"{O}/species.tsv")}.items():
        f, I, al, nc, cnt = rf.sticks_ref(f"{O}/ref/ref_{j}.npz")
        hs = tuple(int(cnt[k] > 0) for k in (3, 2, 1))
        cls = {(1, 0, 0): "CH3", (0, 1, 0): "CH2", (0, 1, 1): "CH2+CH"}.get(hs, "mixed")
        out[(0, j)] = dict(f=f, I=I, NC=nc, cls=cls, src=r["source"], spec={T: f"{O}/spec/polar_{L}/{T}/{j}_{T}K.npz" for T in TS})
    v2 = {r["species"] for r in rd(f"{S}/cation_mlmd_v2/bands/s1_hyb_{L}.tsv")}
    for j in sorted({k[0] for k in s1_bands("hyb", L)}):
        f, I, al, nc, cnt = rf.sticks_dft(j)
        v = j.rsplit("_", 2)[1]; cls = rf.VAR.get(v) or ("cat_CH2" if cnt[2] else "cat_CH")
        d = "cation_mlmd_v2" if j in v2 else "cation_mlmd_v1"
        out[(1, j)] = dict(f=f, I=I, NC=nc, cls=cls, src="gapfill" if v in rf.VAR else "pahdb",
                           spec={T: f"{S}/{d}/spec/hyb_{L}/{T}/{j}_{T}K.npz" for T in TS})
    D = rd(f"{S}/cation_mlmd_v1/bands/d1_polar_{L}.tsv"); uid = lambda s: re.search(r"v4u(\d+)", s).group(1)
    pd = rf.sticks_pahdb(sorted({uid(r["species"]) for r in D}), f"{S}/decomp_v2/d1_sticks_ch.tsv")
    for j in sorted({r["species"] for r in D}):
        f, I = pd[uid(j)]
        out[(1, j)] = dict(f=f, I=I, NC=int(re.match(r"C(\d+)", j).group(1)), cls="arom", src="d1",
                           spec={T: f"{D1SPEC.format(L=L)}/{T}/{j}_{T}K.npz" for T in TS})
    keep = {}
    for k, d in out.items():
        if any(k[1].startswith(e) for e in EXCL) or d["cls"] == "mixed":
            continue
        d["car"] = CARRIER[d["cls"]]; d["band"] = route(d["f"], d["car"]); keep[k] = d
    return keep


# ---------------------------------------------------------------- per-species fits (run in a pool)
_SP = {}


def fit_arom(args):
    """3.3_arom shape on 2995-3200 with the aliphatic bands fixed; then g closes 3.3_b."""
    k, T, par = args
    d = _SP[k]; x, y, Tn = d["mlmd"][T]
    fix = model(d, par); other = sum((v for b, v in fix.items() if b != "3.3_arom"), np.zeros_like(G))
    m = d["band"] == "3.3_arom"; fa, Ia = d["f"][m], d["I"][m]
    if Ia.sum() < 1.0:                                   # no aromatic C-H (e.g. perhydro C24H24_357)
        return k, T, None
    kx = (x >= WIN["3.3"][0]) & (x <= WIN["3.3"][1]); yo = np.interp(x[kx], G, other)

    def res(p):
        return np.interp(x[kx], G, baseline(G, lor(fa, Ia * p[0], p[1], p[2]))) + yo - y[kx]
    p0 = np.clip([1.0, par["3.3_arom"][0], par["3.3_arom"][1]], [0.05 + 1e-6, -80 + 1e-6, 2 + 1e-6], [5 - 1e-6, 60 - 1e-6, 200 - 1e-6])
    r = least_squares(res, p0, bounds=([0.05, -80, 2], [5, 60, 200]), x_scale=[0.2, 5, 5])
    _, pos, w = r.x
    unit = baseline(G, lor(fa, Ia, pos, w))
    g = (wint(x, y, "3.3") - wint(G, other, "3.3")) / wint(G, unit, "3.3")
    return k, T, (pos, w, g)


def fit_aliph(args):
    """CH*_hi / CH*_lo shapes on 2750-2990 of MLMD - arom model - dA (free amplitudes, common FWHM)."""
    k, T, par, dA = args
    d = _SP[k]; x, y, Tn = d["mlmd"][T]; car = d["car"]; bh, bl = f"{car}_hi", f"{car}_lo"
    fx = model(d, par, dA); base = fx.get("3.3_arom", 0.0) + fx["dA"]
    kx = (x >= 2750) & (x <= 2990); r0 = y[kx] - np.interp(x[kx], G, base)
    mh, ml = d["band"] == bh, d["band"] == bl
    names = [b for m, b in ((mh, bh), (ml, bl)) if m.sum()]                  # present sub-bands (one or both)
    hb = [(d["band"] == b, par[b]) for b in names]
    if not hb:
        return k, T, None
    nb = len(hb)

    def res(p):
        yy = sum(lor(d["f"][m], d["I"][m] * p[i], p[nb + i], p[-1]) for i, (m, _) in enumerate(hb))
        return np.interp(x[kx], G, baseline(G, yy)) - r0
    lb = [0.0] * nb + [-80.0] * nb + [2.0]; ub = [5.0] * nb + [60.0] * nb + [200.0]
    p0 = np.clip([pp[2] for _, pp in hb] + [pp[0] for _, pp in hb] + [hb[0][1][1]], np.array(lb) + 1e-6, np.array(ub) - 1e-6)
    r = least_squares(res, p0, bounds=(lb, ub), x_scale=[0.2] * nb + [5.0] * nb + [5.0])
    pos = dict(zip(names, r.x[nb:2 * nb]))
    return k, T, (pos.get(bh, np.nan), pos.get(bl, np.nan), r.x[-1])


W2 = {"3.4": 2.0, "P1": 0.5, "P2": 1.0, "P3": 1.0}                                  # step B2 row weights


def two_stage_q0(sp, par, T, dAc, gcl, phi):
    """--two-stage, q0 at T: B1 dA_P on the aromatic neutrals alone, then B2 the CH3/CH2 g_b with dA_P fixed."""
    fit, se_, nar = {}, {}, 0
    for P_ in PW:
        X, Y = [], []
        for k, d in sp.items():
            if k[0] != 0 or d["car"] != "arom":
                continue
            fx = model(d, par[(k, T)]); x, y, _ = d["mlmd"][T]
            X.append([1.0, d["NC"]]); Y.append(wint(x, y, P_) - wint(G, fx["3.3_arom"], P_))
        X = np.array(X); Y = np.array(Y); nar = len(Y)
        c, r, _ = huber(X, Y)
        cov = (r ** 2).sum() / max(len(Y) - 2, 1) * np.linalg.inv(X.T @ X)
        fit[P_] = (c[0], c[1]); se_[P_] = tuple(np.sqrt(np.diag(cov)))
    tot0 = sum(fit[P_][0] for P_ in PW); tot1 = sum(fit[P_][1] for P_ in PW)
    dAc[(0, T)] = dict(fit); dAc[(0, T)]["se"] = se_; dAc[(0, T)]["nsp"] = nar
    dAc[(0, T)]["tot"] = (tot0, float(np.sqrt(sum(se_[P_][0] ** 2 for P_ in PW))), tot1, float(np.sqrt(sum(se_[P_][1] ** 2 for P_ in PW))))
    v50 = np.array([fit[P_][0] + 50 * fit[P_][1] for P_ in PW]); phi[(0, T)] = v50 / v50.sum()   # record only
    X, Y = [], []
    for k, d in sp.items():
        if k[0] != 0 or d["car"] == "arom":
            continue
        unit = {b: (pp[0], pp[1], 1.0) for b, pp in par[(k, T)].items()}
        fx = model(d, unit); x, y, _ = d["mlmd"][T]
        dA = {P_: fit[P_][0] + fit[P_][1] * d["NC"] for P_ in PW}; dA["3.4"] = sum(dA.values())
        for w_, wt in W2.items():
            row = np.array([wint(G, fx[b], w_) if b in fx else 0.0 for b in ALB])
            ya = wint(x, y, w_) - (par[(k, T)]["3.3_arom"][2] * wint(G, fx["3.3_arom"], w_) if "3.3_arom" in fx else 0.0) - dA[w_]
            X.append(wt * row); Y.append(wt * ya)
    X = np.array(X); Y = np.array(Y)
    use = [jb for jb in range(len(ALB)) if np.abs(X[:, jb]).sum() > 0]
    c, r, sg = huber(X[:, use], Y)
    cov = (r ** 2).sum() / max(len(Y) - len(use), 1) * np.linalg.pinv(X[:, use].T @ X[:, use]); se = np.sqrt(np.diag(cov))
    for ii, jb in enumerate(use):
        gcl[(0, T)][ALB[jb]] = c[ii]; gcl[(0, T)][ALB[jb] + "_se"] = se[ii]
    gcl[(0, T)]["sigma"] = sg; gcl[(0, T)]["n"] = len(Y)
    for k in sp:
        if k[0] == 0:
            for b in ALB:
                pp = par[(k, T)][b]; par[(k, T)][b] = (pp[0], pp[1], gcl[(0, T)][b])


def _init(sp):
    _SP.update(sp)


def ols_x(x, y):
    X = np.c_[np.ones_like(x), x]; c = np.linalg.lstsq(X, y, rcond=None)[0]; r = y - X @ c
    dof = max(len(y) - 2, 1); cov = (r ** 2).sum() / dof * np.linalg.inv(X.T @ X)
    return c, np.sqrt(np.diag(cov)), 1.4826 * np.median(np.abs(r - np.median(r)))


def slope_T(Tn, v):
    Tn = np.asarray(Tn, float); v = np.asarray(v, float)
    return np.polyfit((Tn - 300.0) / 100.0, v, 1)[0]


def write_widths(rules_csv, out_csv):
    """perline_widths_aliph_v1.csv: per charge and carrier, the per-line FWHM of each routed line family at Nc = 50
    (300 K value and growth per 100 K; size terms are in the rules table), in the perline_widths_v2_clean.csv layout
    plus charge and carrier."""
    import csv
    R = {(r["charge"], r["carrier"], r["band"], r["quantity"]): r for r in csv.DictReader(open(rules_csv))}
    rng = {("arom", "3.3_arom"): (2600, 3200), ("CH3", "3.3_arom"): (FA, 3200), ("CH2", "3.3_arom"): (FA, 3200),
           ("CH3", "CH3_hi"): (2940, FA), ("CH3", "CH3_lo"): (2600, 2940), ("CH2", "CH2_hi"): (2900, FA), ("CH2", "CH2_lo"): (2600, 2900)}
    with open(out_csv, "w") as fh:
        w = csv.writer(fh)
        w.writerow(["charge", "carrier", "family", "lo_cm1", "hi_cm1", "fwhm_300K", "fwhm_slope_per_100K", "n_species", "source"])
        for (q, car, b, qty), r in sorted(R.items()):
            if qty != "width300":
                continue
            s_ = R[(q, car, b, "width")]
            w.writerow([q, car, b, rng[(car, b)][0], rng[(car, b)][1], f"{float(r['at_Nc50']):.3f}", f"{float(s_['at_Nc50']):.3f}", r["n_species"],
                        "per-species least-squares Lorentzian FWHM of the routed sticks against the MACE v8 MLMD (L = 16 ps), "
                        "OLS at Nc = 50 (aliph_rules_fit.py); " + ("one FWHM shared by the hi and lo sub-bands" if b != "3.3_arom" else "3.3_arom shape on 2995-3200")])


def main():
    if sys.argv[1:2] == ["--widths-from"]:
        write_widths(sys.argv[2], sys.argv[3]); return
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--L", default="L16")
    ap.add_argument("--iter", type=int, default=3); ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--arom-neutral", default=None); ap.add_argument("--two-stage", action="store_true"); a = ap.parse_args()
    assert not a.two_stage or a.arom_neutral, "--two-stage needs --arom-neutral"
    VER = "v2" if a.two_stage else "v1"
    os.makedirs(a.out, exist_ok=True); log = []
    P = lambda *x: (print(*x, flush=True), log.append(" ".join(str(y) for y in x)))
    sp = samples(a.L, a.arom_neutral)
    for k, d in sp.items():
        d["mlmd"] = {T: load_mlmd(d["spec"][T]) for T in TS}
    n = {}
    for (q, j), d in sp.items():
        n[(q, d["car"])] = n.get((q, d["car"]), 0) + 1
    P(f"species: {sorted(n.items())}")
    # parameters: per species and T: band -> (pos, FWHM, g); per charge and T: g_b, dA
    par = {(k, T): {b: (0.0, 12.0, 1.0) for b in ("3.3_arom",) + ALB} for k in sp for T in TS}
    gcl = {(q, T): {b: 1.0 for b in ALB} for q in (0, 1) for T in TS}
    dAc = {(q, T): {P_: (0.0, 0.0) for P_ in PW} for q in (0, 1) for T in TS}
    phi = {}
    dA_of = lambda k, T: {P_: dAc[(k[0], T)][P_][0] + dAc[(k[0], T)][P_][1] * sp[k]["NC"] for P_ in PW}
    with Pool(a.jobs, initializer=_init, initargs=(sp,)) as pool:
        for it in range(a.iter):
            # a. 3.3_arom
            for k, T, *res in pool.imap_unordered(fit_arom, [(k, T, par[(k, T)]) for k in sp for T in TS], chunksize=4):
                if res[0] is not None:
                    par[(k, T)]["3.3_arom"] = res[0]
            # b. class strengths + dA, per charge and T. dA_P = (d0 + d1 N_C) phi_P(T): the window shape phi of the D1
            #    aromatic cations (no aliphatic sticks), used for both charges (no aromatic-only neutral in the sample)
            for q in (1, 0):
                for T in TS:
                    num = np.zeros(3); den = 0.0; na = 0
                    for k, d in sp.items():
                        if d["car"] != "arom" or k[0] != q:
                            continue
                        fx = model(d, par[(k, T)]); x, y, _ = d["mlmd"][T]
                        num += [wint(x, y, P_) - wint(G, fx["3.3_arom"], P_) for P_ in PW]
                        den += wint(x, y, "3.4") - wint(G, fx["3.3_arom"], "3.4"); na += 1
                    # q0 without aromatic neutrals, or with a residual too small to have a shape (< 5 km/mol per species,
                    # the aromatic neutrals at 300 K): the D1 cation shape
                    phi[(q, T)] = num / den if q == 1 or (na and den / na > 5.0) else phi[(1, T)]
            for q in (0, 1):
                for T in TS:
                    if a.two_stage and q == 0:
                        two_stage_q0(sp, par, T, dAc, gcl, phi)
                        continue
                    X, Y = [], []
                    for k, d in sp.items():
                        if k[0] != q:
                            continue
                        unit = {b: (pp[0], pp[1], 1.0) for b, pp in par[(k, T)].items()}
                        fx = model(d, unit); x, y, _ = d["mlmd"][T]
                        for i, P_ in enumerate(PW):
                            row = np.zeros(2 + len(ALB)); row[0] = phi[(q, T)][i]; row[1] = phi[(q, T)][i] * d["NC"]
                            for jb, b in enumerate(ALB):
                                if b in fx:
                                    row[2 + jb] = wint(G, fx[b], P_)
                            ya = wint(x, y, P_) - (par[(k, T)]["3.3_arom"][2] * wint(G, fx["3.3_arom"], P_) if "3.3_arom" in fx else 0.0)
                            X.append(row); Y.append(ya)
                    X = np.array(X); Y = np.array(Y)
                    use = [jb for jb in range(len(ALB)) if np.abs(X[:, 2 + jb]).sum() > 0]
                    cols = [0, 1] + [2 + jb for jb in use]
                    c, r, sg = huber(X[:, cols], Y)
                    dof = max(len(Y) - len(cols), 1); cov = (r ** 2).sum() / dof * np.linalg.pinv(X[:, cols].T @ X[:, cols])
                    se = np.sqrt(np.diag(cov))
                    dAc[(q, T)] = {P_: (c[0] * phi[(q, T)][i], c[1] * phi[(q, T)][i]) for i, P_ in enumerate(PW)}
                    dAc[(q, T)]["se"] = {P_: (se[0] * phi[(q, T)][i], se[1] * phi[(q, T)][i]) for i, P_ in enumerate(PW)}
                    dAc[(q, T)]["tot"] = (c[0], se[0], c[1], se[1]); dAc[(q, T)]["nsp"] = int(len(Y) / 3)
                    for ii, jb in enumerate(use):
                        gcl[(q, T)][ALB[jb]] = c[2 + ii]; gcl[(q, T)][ALB[jb] + "_se"] = se[2 + ii]
                    gcl[(q, T)]["sigma"] = sg; gcl[(q, T)]["n"] = len(Y)
                    for k in sp:
                        if k[0] == q:
                            for b in ALB:
                                pp = par[(k, T)][b]; par[(k, T)][b] = (pp[0], pp[1], gcl[(q, T)][b])
            # c. aliphatic shapes
            tasks = [(k, T, par[(k, T)], dA_of(k, T)) for k in sp for T in TS if sp[k]["car"] != "arom"]
            for k, T, res in pool.imap_unordered(fit_aliph, tasks, chunksize=4):
                if res is None:
                    continue
                car = sp[k]["car"]; ph, pl, w = res
                for b, pv in ((f"{car}_hi", ph), (f"{car}_lo", pl)):
                    if np.isfinite(pv):
                        par[(k, T)][b] = (pv, w, par[(k, T)][b][2])
            for q in (0, 1):
                P(f"iter {it}: q{q} " + "; ".join(f"{T} K g " + ", ".join(f"{b} {gcl[(q, T)][b]:.3f}" for b in ALB if b + "_se" in gcl[(q, T)])
                                                    + f", dA_3.4 = {dAc[(q, T)]['tot'][0]:.1f} + {dAc[(q, T)]['tot'][2]:.3f} N_C, phi {np.round(phi[(q, T)], 3)}" for T in TS))
    # ---------------------------------------------------------------- per-species table
    with open(f"{a.out}/per_species_{a.L}.tsv", "w") as fh:
        fh.write("charge\tspecies\tcarrier\tsrc\tNC\tT\tT_nve\tband\tpos\tfwhm\tg\n")
        for k, d in sorted(sp.items()):
            for T in TS:
                for b, (p, w, g) in par[(k, T)].items():
                    if (d["band"] == b).any():
                        fh.write(f"{k[0]}\t{k[1]}\t{d['car']}\t{d['src']}\t{d['NC']}\t{T}\t{d['mlmd'][T][2]:.1f}\t{b}\t{p:.3f}\t{w:.3f}\t{g:.4f}\n")
    # ---------------------------------------------------------------- rules
    rows = []; diag = []

    def add(q, car, band, qty, unit, x, y, note=""):
        x = np.asarray(x, float); y = np.asarray(y, float); ok = np.isfinite(y)
        c, se, sc = ols_x(x[ok], y[ok])
        (diag if (a.two_stage and q == 0 and car == "arom") else rows).append(dict(charge=q, carrier=car, band=band, quantity=qty, unit=unit, n_species=int(ok.sum()), at_Nc50=c[0], se=se[0],
                         per_decade_Nc=c[1], se_decade=se[1], scatter=sc, note=note))
    for q in (0, 1):
        for car, bands in (("arom", ("3.3_arom",)), ("CH3", ("3.3_arom", "CH3_hi", "CH3_lo")), ("CH2", ("3.3_arom", "CH2_hi", "CH2_lo"))):
            for b in bands:
                ks = [k for k in sp if k[0] == q and sp[k]["car"] == car and (sp[k]["band"] == b).any() and (b != "3.3_arom" or sp[k]["I"][sp[k]["band"] == b].sum() >= 1)]
                if not ks:
                    continue
                x = [np.log10(sp[k]["NC"] / 50.0) for k in ks]
                Tn = lambda k: [sp[k]["mlmd"][T][2] for T in TS]
                add(q, car, b, "position", "cm-1 per 100 K", x, [slope_T(Tn(k), [par[(k, T)][b][0] for T in TS]) for k in ks])
                add(q, car, b, "width", "per-line FWHM, cm-1 per 100 K", x, [slope_T(Tn(k), [par[(k, T)][b][1] for T in TS]) for k in ks])
                add(q, car, b, "width300", "per-line FWHM at 300 K, cm-1", x, [par[(k, "300")][b][1] for k in ks])
                add(q, car, b, "pos300", "cm-1 (MLMD - stick offset at 300 K; applied in the closure; stick-set specific)", x, [par[(k, "300")][b][0] for k in ks])
                if b == "3.3_arom":
                    add(q, car, b, "strength", "fraction of 300 K per 100 K", x,
                        [slope_T(Tn(k), [par[(k, T)][b][2] / par[(k, "300")][b][2] for T in TS]) for k in ks])
                    add(q, car, b, "scale300", "g at 300 K (MLMD / 0 K sticks)", x, [par[(k, "300")][b][2] for k in ks])
                else:
                    Tm = [np.mean([sp[k]["mlmd"][T][2] for k in ks]) for T in TS]
                    gv = [gcl[(q, T)][b] for T in TS]; gs = [gcl[(q, T)][b + "_se"] for T in TS]
                    sl = slope_T(Tm, np.array(gv) / gv[0])
                    rows.append(dict(charge=q, carrier=car, band=b, quantity="strength", unit="fraction of 300 K per 100 K", n_species=len(ks),
                                     at_Nc50=sl, se=float(np.hypot(gs[0], gs[2]) / gv[0] / ((Tm[2] - Tm[0]) / 100.0)), per_decade_Nc=0.0,
                                     se_decade=np.nan, scatter=np.nan, v300=1.0, v600=gv[1] / gv[0], v900=gv[2] / gv[0], T600=Tm[1], T900=Tm[2],
                                     note=("class fit (step B2, dA fixed)" if (a.two_stage and q == 0) else "class fit (step b)") + "; g/g(300) tabulated in v300/v600/v900 at the mean T_nve (use these: g is not linear in T); "
                                          "g at 300/600/900 K: " + "/".join(f"{v:.3f}+-{e:.3f}" for v, e in zip(gv, gs))))
                    rows.append(dict(charge=q, carrier=car, band=b, quantity="scale300", unit="g at 300 K (MLMD / 0 K sticks, in-window)", n_species=len(ks),
                                     at_Nc50=gv[0], se=gs[0], per_decade_Nc=0.0, se_decade=np.nan, scatter=np.nan,
                                     note="class fit (step B2, dA fixed)" if (a.two_stage and q == 0) else "class fit (step b)"))
        for i, nm in enumerate(("d0", "d1")):
            v = [dAc[(q, T)]["tot"][2 * i] for T in TS]; e = [dAc[(q, T)]["tot"][2 * i + 1] for T in TS]
            rows.append(dict(charge=q, carrier="all", band="dA_3.4", quantity=nm, unit="km/mol" if nm == "d0" else "km/mol per C",
                             n_species=dAc[(q, "300")]["nsp"], at_Nc50=np.nan, se=np.nan, per_decade_Nc=np.nan, se_decade=np.nan,
                             scatter=np.nan, v300=v[0], v600=v[1], v900=v[2],
                             note=("2750-2990 total = sum of dA_P1..P3, each fitted on the 28 aromatic neutrals alone (two-stage, step B1); "
                                   "share of each window at N_C = 50: " + "; ".join(f"{T}: " + "/".join(f"{z:.3f}" for z in phi[(q, T)]) for T in TS)
                                   + "; 300/600/900 K: " + "/".join(f"{x:.3f}+-{y:.3f}" for x, y in zip(v, e))) if (q == 0 and a.two_stage) else
                                  "2750-2990 total; split into P1-P3 by the " + ("aromatic-neutral (D1 cation where that has no shape)" if q == 0 and a.arom_neutral else "D1 cation") + " shape phi(T) = " + "; ".join(f"{T}: " + "/".join(f"{z:.3f}" for z in phi[(q, T)]) for T in TS)
                                  + "; 300/600/900 K: " + "/".join(f"{x:.3f}+-{y:.3f}" for x, y in zip(v, e))))
        for P_ in PW:
            for i, nm in enumerate(("d0", "d1")):
                v = [dAc[(q, T)][P_][i] for T in TS]; e = [dAc[(q, T)]["se"][P_][i] for T in TS]
                rows.append(dict(charge=q, carrier="all", band=f"dA_{P_}", quantity=nm,
                                 unit="km/mol" if nm == "d0" else "km/mol per C", n_species=dAc[(q, "300")]["nsp"],
                                 at_Nc50=np.nan, se=np.nan, per_decade_Nc=np.nan, se_decade=np.nan, scatter=np.nan,
                                 note=f"{WIN[P_][0]}-{WIN[P_][1]} cm-1, flat density; 300/600/900 K: " + "/".join(f"{x:.3f}+-{y:.3f}" for x, y in zip(v, e)),
                                 v300=v[0], v600=v[1], v900=v[2]))
    keys = ["charge", "carrier", "band", "quantity", "unit", "n_species", "at_Nc50", "se", "per_decade_Nc", "se_decade", "scatter", "v300", "v600", "v900", "T600", "T900", "note"]
    with open(f"{a.out}/tdep_rules_aliph_{VER}.csv", "w") as fh:
        import csv
        w = csv.DictWriter(fh, keys); w.writeheader()
        for r in rows:
            w.writerow({kk: (f"{r[kk]:.5g}" if isinstance(r.get(kk), (float, np.floating)) else r.get(kk, "")) for kk in keys})
    R = {(r["charge"], r["carrier"], r["band"], r["quantity"]): r for r in rows}
    for r in diag:
        P(f"q0 arom 3.3_arom {r['quantity']:9s} {r['at_Nc50']:8.4f} +- {r['se']:.4f}  per dec {r['per_decade_Nc']:+.3f} +- {r['se_decade']:.3f}  n={r['n_species']}"
          "  (diagnostic, not in the table: emission.py and the closure use the mean of the q0 CH3 and CH2 rules)")
    for r in rows:
        if r["quantity"] in ("position", "width", "width300", "strength", "scale300", "pos300"):
            P(f"q{r['charge']} {r['carrier']:4s} {r['band']:8s} {r['quantity']:9s} {r['at_Nc50']:8.4f} +- {r['se']:.4f}  per dec {r['per_decade_Nc']:+.3f} +- {r['se_decade']:.3f}  n={r['n_species']}  {r['note']}")
    for q in (0, 1):
        for P_ in PW:
            P(f"q{q} dA {P_}: " + R[(q, 'all', f'dA_{P_}', 'd0')]["note"] + "  |  d1 " + R[(q, 'all', f'dA_{P_}', 'd1')]["note"].split(": ")[1])
    # ---------------------------------------------------------------- closure with the rules
    def rv(q, car, b, qty, x):
        if a.two_stage and q == 0 and car == "arom":                                    # as emission.aliph_params
            return np.mean([rv(q, c, b, qty, x) for c in ("CH3", "CH2")])
        r = R.get((q, car, b, qty)) or R.get((q, "all", b, qty))
        bb = r["per_decade_Nc"] if np.isfinite(r["se_decade"]) and abs(r["per_decade_Nc"]) > 2 * r["se_decade"] else 0.0
        return r["at_Nc50"] + bb * x
    cl = open(f"{a.out}/closure_{a.L}.tsv", "w")
    cols = ["3.3", "3.4", "P1", "P2", "P3", "CH3_hi", "CH3_lo", "CH2_hi", "CH2_lo"]
    cl.write("charge\tspecies\tcarrier\tNC\tT\tT_nve\t" + "\t".join(f"{c}_mlmd\t{c}_rule" for c in cols) + "\n")
    agg = {}; agg2 = {}
    for k, d in sorted(sp.items()):
        q = k[0]; x = np.log10(d["NC"] / 50.0)
        for T in TS:
            xm, ym, Tn = d["mlmd"][T]; dTe = (min(max(Tn, 300.0), 1200.0) - 300.0) / 100.0
            pr = {}
            for b in set(d["band"]):
                car = d["car"]
                pos = rv(q, car, b, "pos300", x) + rv(q, car, b, "position", x) * dTe
                w = rv(q, car, b, "width300", x) + rv(q, car, b, "width", x) * dTe
                if b == "3.3_arom":
                    g = rv(q, car, b, "scale300", x) * np.clip(1 + rv(q, car, b, "strength", x) * dTe, 0.5, 2.0)
                else:
                    rs = R[(q, car, b, "strength")]
                    g = rv(q, car, b, "scale300", x) * np.interp(Tn, [300.0, rs["T600"], rs["T900"]], [1.0, rs["v600"], rs["v900"]])
                pr[b] = (pos, w, g)
            dA = {P_: np.interp(Tn, [float(t) for t in TS], [dAc[(q, t)][P_][0] + dAc[(q, t)][P_][1] * d["NC"] for t in TS]) for P_ in PW}
            fx = model(d, pr, dA); tot = sum(fx.values())
            vals = [(wint(xm, ym, c), wint(G, tot, c)) for c in cols]
            fs = model(d, par[(k, T)], dA_of(k, T)); ts = sum(fs.values())                      # per-species fitted values
            agg2.setdefault((q, d["car"], T), []).append([wint(G, ts, c) / u if abs(u) > 3 else np.nan for c, (u, _) in zip(cols, vals)])
            cl.write(f"{q}\t{k[1]}\t{d['car']}\t{d['NC']}\t{T}\t{Tn:.1f}\t" + "\t".join(f"{u:.4g}\t{v:.4g}" for u, v in vals) + "\n")
            agg.setdefault((q, d["car"], T), []).append([v / u if abs(u) > 3 else np.nan for u, v in vals]
                                                        + [(vals[1][1] / vals[0][1]) / (vals[1][0] / vals[0][0]) if vals[1][0] > 3 else np.nan])
    cl.close()
    P("closure (rules + dA, forward / MLMD; median [16, 84 pct]) for " + ", ".join(cols) + ", and (3.4/3.3)")
    for key in sorted(agg):
        v = np.array(agg[key]); s = []
        for i, c in enumerate(cols + ["3.4/3.3"]):
            if np.isfinite(v[:, i]).sum() >= 3:
                s.append(f"{c} {np.nanmedian(v[:, i]):.2f} [{np.nanpercentile(v[:, i], 16):.2f},{np.nanpercentile(v[:, i], 84):.2f}]")
        P(f"q{key[0]} {key[1]:4s} {key[2]} K n={len(v):3d}: " + "  ".join(s))
    P("closure with the per-species fitted shapes and g (no rule averaging), same layout")
    for key in sorted(agg2):
        v = np.array(agg2[key])
        P(f"q{key[0]} {key[1]:4s} {key[2]} K n={len(v):3d}: " + "  ".join(f"{c} {np.nanmedian(v[:, i]):.2f}" for i, c in enumerate(cols) if np.isfinite(v[:, i]).sum() >= 3))
    write_widths(f"{a.out}/tdep_rules_aliph_{VER}.csv", f"{a.out}/perline_widths_aliph_{VER}.csv")
    open(f"{a.out}/summary_{a.L}.txt", "w").write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
