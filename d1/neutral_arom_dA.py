# SPHEREx Stage 1: the 3.4 um background of pure-aromatic NEUTRALS (neutral_arom_mlmd_v1, 28 species, MACE v8 +
# polar_v7, 2026-12-14; user decision of 2026-12-14). Phase 1 fitted the neutral dA (d0 + d1 N_C) on methyl / CH2
# neutrals only (no aromatic neutral had polar_v7 spectra), and emission.py gives neutral aromatic species the mean
# of the q0 CH3 and CH2 3.3_arom rules plus that dA. This script tests both on the aromatic neutrals:
#  A. rules space (d1/aliph_rules_fit.py, d1/tdep_rules_aliph_v1.csv): every C-H stretch stick on 3.3_arom with the
#     mean q0 CH3/CH2 rule (size terms where > 2 s.e., N_C within 20-120, as emission.aliph_params), g = scale300 x
#     clip(1 + strength dTe, 0.5, 2), Lorentzian, MLMD baseline. dA_need = MLMD - forward arom lines in 3.4_b and in
#     P1-P3; compared with the table's dA (d0 + d1 N_C, interpolated in T_nve as the closure does) and phi(T).
#     Closure of 3.3_b and 3.4_b with and without dA.
#  B. Section 9.2 space (d1/aliph_3p4_refit.py): W = the v5-table 3.3 um wing (rf.wing), dA = 3.4_b - W; fit
#     d0 + d1 N_C (Huber) and compare with the 39-methyl fit (-7.2 + 0.08 N_C, -8.6 + 0.70 N_C, -0.8 + 1.22 N_C); then
#     s_CH3 of the 39 gap-fill methyl species (results/refit_wing_<L>.tsv) with dA pinned by the aromatic fit instead.
# Sticks: primary = ref/ (v8 modes, polar_v7 intensities, x 0.9578: the stick set the rules were fitted on); check =
# PAHdb v4.00 B3LYP sticks as stored (x 0.9597) moved to the 0.9578 axis (x 0.9578/0.9597, as slice/aliph_pool.py), the
# input emission.py sees in Phase 2 (part A only; part B, on the v5 Stage-0 tables, takes the PAHdb sticks as stored).
#   python neutral_arom_dA.py <neutral_arom_mlmd_v1 dir> <out dir> [--L L16|L5]
# Out: <out>/arom_dA_<L>.tsv (species x T x stick set), <out>/arom_dA_summary_<L>.txt
import argparse, csv, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "slice"))
import aliph_3p4_refit as rf  # noqa: E402
import aliph_rules_fit as af  # noqa: E402
from aliph_3p4_decomp import huber, rd, TS  # noqa: E402

REPO = os.path.join(HERE, "..")
RULES = os.path.join(HERE, "tdep_rules_aliph_v1.csv")
R_AX = 0.9578 / 0.9597
PW = ("P1", "P2", "P3")
M92 = {"300": (-7.2, 0.08), "600": (-8.6, 0.70), "900": (-0.8, 1.22)}          # Section 9.2, 39 methyl neutrals
S92 = {"300": 0.82, "600": 0.78, "900": 0.67}


def load_rules():
    R = {}
    for r in csv.DictReader(open(RULES)):
        R[(int(r["charge"]), r["carrier"], r["band"], r["quantity"])] = {
            k: (float(v) if v not in ("", "nan") else np.nan) for k, v in r.items() if k not in ("charge", "carrier", "band", "quantity", "unit", "note")}
    return R


def arom_par(R, nc, Tn):
    """emission.aliph_params for q0 arom, in rules-fit space: (pos shift, FWHM, g) of 3.3_arom; dA per window."""
    x = np.log10(min(max(nc, 20.0), 120.0) / 50.0); dTe = (min(max(Tn, 300.0), 1200.0) - 300.0) / 100.0

    def rv(c, q):
        r = R[(0, c, "3.3_arom", q)]
        bb = r["per_decade_Nc"] if np.isfinite(r["se_decade"]) and abs(r["per_decade_Nc"]) > 2 * r["se_decade"] else 0.0
        return r["at_Nc50"] + bb * x
    a = {q: np.mean([rv(c, q) for c in ("CH3", "CH2")]) for q in ("pos300", "position", "width300", "width", "scale300", "strength")}
    par = (a["pos300"] + a["position"] * dTe, a["width300"] + a["width"] * dTe, a["scale300"] * np.clip(1 + a["strength"] * dTe, 0.5, 2.0))
    dA = {P: float(np.interp(Tn, [300.0, 600.0, 900.0], [R[(0, "all", f"dA_{P}", "d0")][f"v{t}"] + R[(0, "all", f"dA_{P}", "d1")][f"v{t}"] * nc
                                                            for t in TS])) for P in PW}
    phi = {T: [R[(0, "all", f"dA_{P}", "d1")][f"v{T}"] / R[(0, "all", "dA_3.4", "d1")][f"v{T}"] for P in PW] for T in TS}
    return par, dA, phi


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("out"); ap.add_argument("--L", default="L16")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); L = a.L; log = []
    P = lambda *x: (print(*x, flush=True), log.append(" ".join(str(y) for y in x)))
    R = load_rules()
    sp = list(csv.DictReader(open(f"{a.run}/species.csv")))
    pd = rf.sticks_pahdb(sorted({r["uid"] for r in sp}), f"{a.out}/arom_pahdb_sticks_ch.tsv")
    rows = []
    for r in sp:
        j = r["job"]; f, I, al, nc, cnt = rf.sticks_ref(f"{a.run}/ref/ref_{j}.npz")
        assert not al.any() and nc == int(r["nC"]), j
        sets = {"ref": (f, I), "pahdb": (pd[r["uid"]][0] * R_AX, pd[r["uid"]][1])}
        for T in TS:
            xm, ym, Tn = af.load_mlmd(f"{a.run}/spec/polar_{L}/{T}/{j}_{T}K.npz")
            mw = {w: af.wint(xm, ym, w) for w in ("3.3", "3.4") + PW}
            for sn, (fs, Is) in sets.items():
                par, dA, phi = arom_par(R, nc, Tn)
                d = dict(f=fs, I=Is, band=np.full(fs.size, "3.3_arom", dtype=object))
                fx = af.model(d, {"3.3_arom": par})["3.3_arom"]
                fw = {w: af.wint(af.G, fx, w) for w in ("3.3", "3.4") + PW}
                W34, W33 = rf.wing(fs / R_AX if sn == "pahdb" else fs, Is, nc, Tn, False)   # v5 tables: PAHdb axis as stored
                rows.append(dict(job=j, uid=r["uid"], NC=nc, role=r["role"], T=T, T_nve=Tn, sticks=sn, I_ch=float(Is.sum()),
                                 **{f"mlmd_{w}": mw[w] for w in mw}, **{f"rule_{w}": fw[w] for w in fw},
                                 **{f"need_{w}": mw[w] - fw[w] for w in ("3.4",) + PW}, **{f"dA_tab_{p}": dA[p] for p in PW},
                                 dA_tab=sum(dA.values()), W=W34, W33=W33, dA92=mw["3.4"] - W34))
    keys = list(rows[0])
    with open(f"{a.out}/arom_dA_{L}.tsv", "w") as fh:
        fh.write("\t".join(keys) + "\n")
        for r in rows:
            fh.write("\t".join(f"{r[k]:.5g}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    R_ = lambda sn, T: [r for r in rows if r["sticks"] == sn and r["T"] == T]
    med = lambda v: float(np.median(v))
    pct = lambda v: f"{np.median(v):.2f} [{np.percentile(v, 16):.2f}, {np.percentile(v, 84):.2f}]"
    P(f"28 aromatic neutrals, {L}; rules {os.path.basename(RULES)} (q0 arom = mean of the CH3 and CH2 3.3_arom rules)")
    P("MLMD bands, medians (km/mol): " + "; ".join(f"{T} K 3.3_b {med([r['mlmd_3.3'] for r in R_('ref', T)]):.0f}, 3.4_b "
                                                    f"{med([r['mlmd_3.4'] for r in R_('ref', T)]):.1f}" for T in TS))
    for sn in ("ref", "pahdb"):
        P(f"===== sticks: {sn}")
        P("A. rules space. closure forward/MLMD median [16, 84 pct]: 3.3_b; 3.4_b with dA; 3.4_b without dA; 3.4/3.3 (with dA)")
        for T in TS:
            v = R_(sn, T)
            c33 = [r["rule_3.3"] / r["mlmd_3.3"] for r in v]
            c34 = [(r["rule_3.4"] + r["dA_tab"]) / r["mlmd_3.4"] for r in v]
            c34n = [r["rule_3.4"] / r["mlmd_3.4"] for r in v]
            cr = [((r["rule_3.4"] + r["dA_tab"]) / r["rule_3.3"]) / (r["mlmd_3.4"] / r["mlmd_3.3"]) for r in v]
            P(f"  {T} K: 3.3_b {pct(c33)}; 3.4_b {pct(c34)}; no dA {pct(c34n)}; 3.4/3.3 {pct(cr)}")
        P("A. dA needed (MLMD - forward arom lines, 3.4_b window) against the table's dA (d0 + d1 N_C):")
        for T in TS:
            v = R_(sn, T); nc = np.array([r["NC"] for r in v], float); y = np.array([r["need_3.4"] for r in v])
            c, res, sg = huber(np.c_[np.ones_like(nc), nc], y)
            tab = np.array([r["dA_tab"] for r in v])
            P(f"  {T} K: need {med(y):+.1f} (median), table {med(tab):+.1f}; need - table median {med(y - tab):+.1f}, robust sigma "
              f"{1.4826 * med(np.abs(y - tab - med(y - tab))):.1f}; Huber fit need = {c[0]:+.1f} + {c[1]:.3f} N_C (robust sigma {sg:.1f}); "
              f"table d0, d1 = {R[(0, 'all', 'dA_3.4', 'd0')][f'v{T}']:+.1f}, {R[(0, 'all', 'dA_3.4', 'd1')][f'v{T}']:.3f}")
        P("A. window shape of dA needed (sum over species, P1/P2/P3 fractions) against the table's phi (D1 cation shape):")
        _, _, phi = arom_par(R, 50, 300.0)
        for T in TS:
            v = R_(sn, T); s = np.array([sum(r[f"need_{p}"] for r in v) for p in PW]); fr = s / s.sum()
            P(f"  {T} K: need {'/'.join(f'{x:.2f}' for x in fr)} (sum {s.sum() / len(v):+.1f} per species); phi {'/'.join(f'{x:.2f}' for x in phi[T])}")
        P("B. Section 9.2 space: dA = 3.4_b - W (v5-table 3.3 wing), Huber d0 + d1 N_C, against the 39-methyl fit:")
        for T in TS:
            v = R_(sn, T); nc = np.array([r["NC"] for r in v], float); y = np.array([r["dA92"] for r in v])
            c, res, sg = huber(np.c_[np.ones_like(nc), nc], y)
            m = M92[T][0] + M92[T][1] * nc
            P(f"  {T} K: W median {med([r['W'] for r in v]):.1f}; dA median {med(y):+.1f}; fit {c[0]:+.1f} + {c[1]:.3f} N_C (robust sigma "
              f"{sg:.1f}); methyl-fit prediction median {med(m):+.1f}, aromatic - methyl-fit median {med(y - m):+.1f}")
    # s_CH3 of the 39 gap-fill methyl neutrals with dA pinned by the aromatic neutrals (ref sticks, Section 9.2 space)
    P("===== s_CH3 (Section 9.2 space, tagged I_aliph) of the 39 gap-fill methyl neutrals, dA from the aromatic fit")
    wf = rd(os.path.join(REPO, f"reports/spherex_s1_phase1/results/refit_wing_{L}.tsv"))
    for T in TS:
        v = R_("ref", T); nc = np.array([r["NC"] for r in v], float)
        c, _, _ = huber(np.c_[np.ones_like(nc), nc], np.array([r["dA92"] for r in v]))
        me = [r for r in wf if r["set"] == "neu" and r["kind"] == "polar" and r["cls"] == "CH3" and r["src"] == "gapfill" and r["T"] == T]
        y = np.array([float(r["3.4_b"]) - float(r["W"]) - (c[0] + c[1] * float(r["NC"])) for r in me]); Ia = np.array([float(r["I_aliph"]) for r in me])
        s = float(np.sum(y * Ia) / np.sum(Ia * Ia)); sm = np.median(y / Ia)
        P(f"  {T} K: n={len(me)}, s_CH3 (LSQ through 0) {s:.3f}, per-species median {sm:.3f}; Section 9.2 joint fit {S92[T]:.2f}")
    open(f"{a.out}/arom_dA_summary_{L}.txt", "w").write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
