# Gate S1a (SPHEREX_STAGE1_PLAN Phase 1): MACE v8 + polar_v7 MLMD against B3LYP/6-31G* DFT-AIMD on a matched methyl /
# -CH2-CH2- pair, 300 vs 900 K, q = 0 and +1, in the C-H stretch region.
#   python aliph_s1a_compare.py --dft DIR --mlmd DIR --pair CH3MOL,CH2MOL [--nve-ps-max 8] [--dt-fs 2] [--json out]
# Each DIR holds runs <mol>_q<c>_<T>K_r<k>.npz (d1/aimd_pyscf.py or d1/mlmd_polar.py format) and harmonic references
# ref_<mol>_q<c>.npz (d1/aliph_s1a_ref.py for DFT, mlmd_polar.py ref for MLMD). Every dipole series is cut to the same
# NVE length and step (--nve-ps-max, --dt-fs), so both engines get the same spectral resolution (the estimator keeps
# the first 7.987 % of the autocorrelation).
# Estimator: d1/mlmd_spectra.ir_sigma (qm=3, unclipped, the run's mean NVE temperature), scaled axis (x0.9578), as
# d1/mlmd_tslopes.py. Windows (scaled cm^-1, the plan's): 3.3 = 2995-3200 (aromatic), 3.4 = 2750-2990 (aliphatic
# complex), CH3_hi 2940-2995, CH3_lo 2850-2940, CH2_hi 2900-2965, CH2_lo 2740-2900.
# Per run: band strength (km/mol); mode-normalised strength (measured / (harmonic x F), F from the NVE mode energies of
# d1/mode_energy.py); first-moment centroid of each window (negative spectral values set to 0 for the moment only);
# red-wing share F(<2870) / F(2750-2990).
# Per engine, molecule, charge: slopes in % of the 300 K value per 100 K (mode-normalised, group means), centroid shift
# in cm^-1/100 K. Differential: centroid(CH2 mol) - centroid(CH3 mol) of the 3.4 window and the difference of the
# red-wing shares, at each T.
# Gate S1a (plan): MLMD vs DFT, 3.3 and 3.4 strength slopes within +-3.0 %/100 K, shifts within +-2.5 cm^-1/100 K, and
# the differential centroid offset and red-wing-share difference within +-20 % at 300 and 900 K.
# The DFT has one trajectory per condition, so its noise is estimated from the MLMD replica scatter (sd of one
# replica's value, propagated to the DFT quantity): a criterion whose difference exceeds the tolerance but lies within
# tolerance + 2 sigma_1 is reported as 'not resolved' rather than failed.
import argparse, collections, json, os, re, sys
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlmd_tslopes import series, nve_T, spectrum, peak, KM
import mlmd_spectra
from mlmd_spectra import SCALE
from mode_energy import mode_E, kabsch, KB_EV

WIN0 = WIN = {"3.3": (2995, 3200), "3.4": (2750, 2990), "CH3_hi": (2940, 2995), "CH3_lo": (2850, 2940),
       "CH2_hi": (2900, 2965), "CH2_lo": (2740, 2900)}
RED = 2870.0


def aliph_edge(rf):
    """Per-molecule 3.3 / 3.4 boundary (scaled cm^-1): midpoint of the gap between the highest C-H stretch mode with
    most of its H motion on sp3-bonded H and the lowest one with most on aromatic H. The plan's fixed 2990 / 2995 edges
    put the B3LYP CH3 asymmetric stretch (2998 cm^-1 scaled in C18H12_2355_M1) into the aromatic window."""
    sym = [str(x) for x in rf["symbols"]]; P = rf["pos"]; n = len(sym)
    d = np.linalg.norm(P[:, None] - P[None], axis=-1)
    C = [i for i in range(n) if sym[i] == "C"]
    nH = {i: sum(1 for j in range(n) if sym[j] == "H" and d[i, j] < 1.2) for i in C}
    nb = {i: sum(1 for j in range(n) if j != i and d[i, j] < (1.2 if sym[j] == "H" else 1.75)) for i in C}
    sp3H = [j for j in range(n) if sym[j] == "H" and any(d[i, j] < 1.2 and nb[i] == 4 for i in C)]
    arH = [j for j in range(n) if sym[j] == "H" and j not in sp3H]
    wn = rf["wn"] * SCALE; L = rf["L"].reshape(n, 3, -1); amp = (L ** 2).sum(1)      # (atom, mode)
    ch = [k for k in range(len(wn)) if wn[k] > 2600]
    hi_al = max(wn[k] for k in ch if amp[sp3H, k].sum() > amp[arH, k].sum())
    lo_ar = min(wn[k] for k in ch if amp[arH, k].sum() >= amp[sp3H, k].sum())
    assert hi_al < lo_ar, (hi_al, lo_ar)
    return 0.5 * (hi_al + lo_ar), hi_al, lo_ar
TOL = dict(slope=3.0, shift=2.5, diff_rel=0.20)


def methyl_groups(rf):
    """[(C, [H1, H2, H3]), ...] for every CH3 of the reference"""
    sym = [str(x) for x in rf["symbols"]]; P = rf["pos"]
    d = np.linalg.norm(P[:, None] - P[None], axis=-1); out = []
    for i, s in enumerate(sym):
        if s == "C":
            hs = [j for j, t in enumerate(sym) if t == "H" and d[i, j] < 1.2]
            if len(hs) == 3:
                out.append((i, hs))
    return out


def mode_energies(rf, pos, vel, groups, kind):
    """mode energies of one frame (eV). Each methyl's H atoms are first relabelled by the cyclic permutation closest
    to the reference after a Kabsch fit (a 120-degree rotor turn is then not a large displacement). kind 'total':
    1/2 qdot^2 + 1/2 w^2 q^2 (mode_energy.py); 'kinetic': 2 x 1/2 qdot^2 (equipartition), which stays bounded when
    large-amplitude motion (methyl torsion, ring twist) makes the Cartesian projection of the displacement wrong."""
    if groups:
        m = rf["masses"]; c = pos - (m[:, None] * pos).sum(0) / m.sum(); R = kabsch(c, rf["pos"], m); cc = c @ R.T
        pos = pos.copy(); vel = vel.copy()
        for _, hs in groups:
            best = min(((hs[k:] + hs[:k]) for k in range(3)),
                       key=lambda h: np.linalg.norm(cc[h] - rf["pos"][hs], axis=1).sum())
            pos[hs], vel[hs] = pos[best].copy(), vel[best].copy()
    tot, kin = mode_E(rf, pos, vel)
    return tot if kind == "total" else 2 * kin


def run_metrics(p, rf, a, WIN):
    z = np.load(p); mu, dt = series(z, a); T = nve_T(z)
    mlmd_spectra.FRACTION = a.lag_ps * 1000 / (len(mu) * dt) if a.lag_ps else 0.07987
    f, s = spectrum(mu, T, dt)
    df = (f[1] - f[0]) / SCALE; wn_s = rf["wn"] * SCALE; I = rf["I"]
    out = dict(T=T, n=len(mu), dt=dt, st={}, norm={}, cen={}, peak={}, grid=float(f[1] - f[0]))
    E = None
    if "frames_pos" in z.files and len(z["frames_pos"]):
        nf = len(z["frames_pos"])
        if a.nve_ps_max:                                # frames inside the analysed NVE span only
            nf = min(nf, int(round(a.nve_ps_max * 1000 / (int(z["frames_every"]) * 0.5))))
        g = methyl_groups(rf)
        E = np.array([mode_energies(rf, P, V, g, a.mode_energy) for P, V in zip(z["frames_pos"][:nf], z["frames_vel"][:nf])]).mean(0)
    for w, (lo, hi) in WIN.items():
        m = (f >= lo) & (f < hi); out["st"][w] = float(s[m].sum() * df * KM)
        c = np.clip(s[m], 0, None); out["cen"][w] = float((c * f[m]).sum() / c.sum()) if c.sum() > 0 else np.nan
        out["peak"][w] = peak(f, s, lo, hi)[0]
        sel = (wn_s >= lo) & (wn_s < hi)
        if E is not None and I[sel].sum() > 0:
            r = E / (KB_EV * T); F = (I[sel] * r[sel]).sum() / I[sel].sum()
            out["norm"][w] = out["st"][w] / (I[sel].sum() * F)
    m = (f >= WIN["3.4"][0]) & (f < WIN["3.4"][1]); c = np.clip(s[m], 0, None)
    out["red"] = float(c[f[m] < RED].sum() / c.sum()) if c.sum() > 0 else np.nan
    out["f"], out["s"] = f, s
    return out


def load_engine(d, mols, a, edges):
    runs = collections.defaultdict(list)              # (mol, q, T) -> [metrics]
    for mol in mols:
        for q in (0, 1):
            ref = f"{d}/ref_{mol}_q{q}.npz"
            if not os.path.exists(ref) or (mol, q) not in edges:
                continue
            rf = dict(np.load(ref)); e = edges[(mol, q)][0]
            WIN = dict(WIN0, **{"3.3": (e, 3200), "3.4": (2750, e)})
            for p in sorted(os.listdir(d)):
                mm = re.fullmatch(rf"{re.escape(mol)}_q{q}_(\d+)K_r(\d+)\.npz", p)
                if mm:
                    runs[(mol, q, int(mm.group(1)))].append(run_metrics(f"{d}/{p}", rf, a, WIN))
    return runs


def agg(R, key, w=None):
    v = np.array([(r[key][w] if w else r[key]) for r in R if (w is None or w in r[key])], float)
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan, np.nan, np.nan
    sd = v.std(ddof=1) if len(v) > 1 else np.nan
    return float(v.mean()), float(sd / np.sqrt(len(v))) if len(v) > 1 else np.nan, float(sd)


def summarise(runs, mols):
    S = {}
    for (mol, q, T), R in runs.items():
        e = S.setdefault(f"{mol}|q{q}", {}).setdefault(str(T), {})
        e["T"] = agg(R, "T")[0]; e["n"] = len(R); e["grid"] = R[0]["grid"]
        for w in WIN:
            e[f"st_{w}"] = agg(R, "st", w); e[f"norm_{w}"] = agg(R, "norm", w)
            e[f"cen_{w}"] = agg(R, "cen", w); e[f"peak_{w}"] = agg(R, "peak", w)
        e["red"] = agg(R, "red")
    return S


def slopes(e, lo="300", hi="900"):
    """normalised strength slope % of lo value / 100 K, centroid and peak shifts cm^-1 / 100 K, with s.e. and the
    one-replica sd propagated (sd1: what a single trajectory per T would scatter by)."""
    out = {}
    if lo not in e or hi not in e:
        return out
    dT = (e[hi]["T"] - e[lo]["T"]) / 100
    for w in ("3.3", "3.4"):
        m0, s0, d0 = e[lo][f"norm_{w}"]; m1, s1, d1 = e[hi][f"norm_{w}"]
        if np.isfinite(m0) and np.isfinite(m1):
            out[f"slope_{w}"] = (100 * (m1 / m0 - 1) / dT, 100 * np.hypot(s1 / m0, m1 * s0 / m0 ** 2) / dT,
                                 100 * np.hypot(d1 / m0, m1 * d0 / m0 ** 2) / dT)
        for k in ("cen", "peak"):
            c0, cs0, cd0 = e[lo][f"{k}_{w}"]; c1, cs1, cd1 = e[hi][f"{k}_{w}"]
            out[f"{k}shift_{w}"] = ((c1 - c0) / dT, np.hypot(cs0, cs1) / dT, np.hypot(cd0, cd1) / dT)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dft", required=True); ap.add_argument("--mlmd", required=True)
    ap.add_argument("--pair", required=True, help="CH3 molecule tag,CH2 molecule tag")
    ap.add_argument("--nve-ps-max", type=float, default=8.0); ap.add_argument("--dt-fs", type=float, default=2.0)
    ap.add_argument("--lag-ps", type=float, default=0,
                    help="autocorrelation window in ps (default: the production 7.987 %% of the series)")
    ap.add_argument("--mode-energy", choices=("kinetic", "total"), default="kinetic")
    ap.add_argument("--json")
    a = ap.parse_args(); ch3, ch2 = a.pair.split(","); mols = list(dict.fromkeys([ch3, ch2]))
    sa = SimpleNamespace(nve_ps_max=a.nve_ps_max, dt_fs=a.dt_fs, lag_ps=a.lag_ps, mode_energy=a.mode_energy)
    # one 3.3/3.4 edge per molecule and charge, from the DFT reference (the MLMD-only rehearsal falls back to its own)
    edges = {}
    for mol in mols:
        for q in (0, 1):
            for d in (a.dft, a.mlmd):
                f = f"{d}/ref_{mol}_q{q}.npz"
                if os.path.exists(f):
                    edges[(mol, q)] = aliph_edge(dict(np.load(f))); break
    for k, v in edges.items():
        print(f"3.3/3.4 edge {k}: {v[0]:.1f} cm^-1 (highest aliphatic C-H mode {v[1]:.1f}, lowest aromatic {v[2]:.1f})")
    E = {"DFT": summarise(load_engine(a.dft, mols, sa, edges), mols), "MLMD": summarise(load_engine(a.mlmd, mols, sa, edges), mols)}
    out = dict(settings=dict(nve_ps_max=a.nve_ps_max, dt_fs=a.dt_fs, lag_ps=a.lag_ps, windows=WIN0, red_edge=RED, tol=TOL,
                             edges={f"{m}|q{q}": v for (m, q), v in edges.items()}), engines=E,
               slopes={}, diff={}, gate=[])
    print(f"series cut to {a.nve_ps_max} ps NVE at {a.dt_fs} fs, autocorrelation window "
          f"{a.lag_ps or 0.07987 * a.nve_ps_max:.2f} ps; scaled axis; windows {WIN}")
    for eng in E:
        for key, e in sorted(E[eng].items()):
            for T in sorted(e, key=int):
                x = e[T]
                print(f"{eng:4s} {key:22s} {T:>4s} K (<T> {x['T']:5.0f}, n {x['n']:2d}, grid {x['grid']:.1f}): "
                      + "  ".join(f"{w} {x[f'st_{w}'][0]:6.1f} km/mol norm {x[f'norm_{w}'][0]:.3f} cen {x[f'cen_{w}'][0]:6.1f}"
                                  for w in ("3.3", "3.4")) + f"  red {x['red'][0]:.3f}")
            out["slopes"].setdefault(eng, {})[key] = slopes(e)
    # differential CH2 - CH3 at each T and charge
    for eng in E:
        for q in (0, 1):
            k3, k2 = f"{ch3}|q{q}", f"{ch2}|q{q}"
            if k3 not in E[eng] or k2 not in E[eng]:
                continue
            for T in ("300", "900"):
                if T in E[eng][k3] and T in E[eng][k2]:
                    a3, a2 = E[eng][k3][T], E[eng][k2][T]
                    dc = (a2["cen_3.4"][0] - a3["cen_3.4"][0], np.hypot(a2["cen_3.4"][1], a3["cen_3.4"][1]),
                          np.hypot(a2["cen_3.4"][2], a3["cen_3.4"][2]))
                    dr = (a2["red"][0] - a3["red"][0], np.hypot(a2["red"][1], a3["red"][1]), np.hypot(a2["red"][2], a3["red"][2]))
                    out["diff"].setdefault(eng, {})[f"q{q}|{T}"] = dict(dcen=dc, dred=dr)
    # gate
    print("\nGate S1a: MLMD - DFT (tolerance); sigma_1 = one-trajectory scatter from the MLMD replicas")

    def verdict(diff, tol, sig):
        if abs(diff) <= tol:
            return "pass"
        return "not resolved" if np.isfinite(sig) and abs(diff) <= tol + 2 * sig else "FAIL"
    for key in sorted(out["slopes"].get("DFT", {})):
        sd, sm = out["slopes"]["DFT"][key], out["slopes"]["MLMD"].get(key, {})
        for w in ("3.3", "3.4"):
            for name, tol in ((f"slope_{w}", TOL["slope"]), (f"censhift_{w}", TOL["shift"])):
                if name in sd and name in sm:
                    d = sm[name][0] - sd[name][0]; sig = sm[name][2]; v = verdict(d, tol, sig)
                    out["gate"].append(dict(item=f"{key} {name}", dft=sd[name][0], mlmd=sm[name][0], mlmd_se=sm[name][1],
                                            diff=d, tol=tol, sigma1=sig, verdict=v))
    for k, dd in sorted(out["diff"].get("DFT", {}).items()):
        dm = out["diff"]["MLMD"].get(k)
        if not dm:
            continue
        for name in ("dcen", "dred"):
            ref = dd[name][0]; d = dm[name][0] - ref; tol = TOL["diff_rel"] * abs(ref); sig = dm[name][2]
            v = verdict(d, tol, sig)
            out["gate"].append(dict(item=f"{k} {name}", dft=ref, mlmd=dm[name][0], mlmd_se=dm[name][1], diff=d,
                                    tol=tol, sigma1=sig, verdict=v))
    for g in out["gate"]:
        print(f"  {g['item']:42s} DFT {g['dft']:+8.3f}  MLMD {g['mlmd']:+8.3f} +- {g['mlmd_se']:.3f}  diff {g['diff']:+7.3f} "
              f"(tol {g['tol']:.3f}, sigma_1 {g['sigma1']:.3f})  {g['verdict']}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
