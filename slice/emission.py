# Emission spectra per absorbed photon for the species pool (prototype stage 2; plan 5.3 with the D1 rules).
#   python slice/emission.py <species csv> <pahdb xml or xml.gz> <out h5> [--jobs 32] [--energies 3,4,5,6,8,10,12]
# Species rows with status = use are computed; source = pahdb takes the PAHdb v4.00 line list of `uid`, source = own
# takes d1/own_spectra/ (our high-spin recomputations, PAHdb frequency scaling).
#
# Cascade (thermal approximation, as d1/b4_impact.py and docs/plan/intensity_convention.md): a photon of energy E
# heats the molecule to T_max with U(T_max) = E (harmonic heat capacity of all modes). While it cools by
# dU = C(T) dT, that energy leaves in line i in proportion to sigma_i(T) nu_i^3 / (exp(h c nu_i / k T) - 1).
# Two variants are written:
#   tdep   D1 temperature rules (d1/tdep_rules_v1.md): at each temperature step every line is shifted by its
#          feature's position rule, scaled by its feature's strength rule and broadened by a Lorentzian of its line
#          family's width (d1/perline_widths_v2.csv); a flat background in 1700-2800 cm^-1 holds 1.6 % of the total
#          intensity at 300 K and +0.9 % per 100 K (--ped-ext R extends it past 2800 cm^-1; see PED_EXT). Size terms are used where they exceed 2 standard errors, as in
#          the rules page. The rules are valid for 300-900 K: below 300 K the 300 K values are used, above 1200 K the
#          1200 K values (linear extrapolation in between), and strength factors are kept within [0.5, 2].
#   harm   the PAHdb-style reference: fixed harmonic lines, no shift, Gaussian of FWHM 15 cm^-1 (plan 5.3).
# --clamps adds two variants that bound the extrapolation of the rules above 900 K (small molecules reach
# 1,000-1,600 K): tdep900 holds the rules at their 900 K values; tdeplin extrapolates them linearly without an upper
# limit (strength factors within [0.05, 20] only). tdep itself is the middle case.
# --rules <csv> takes another rules table (d1/tdep_rules_v1_clean.csv: the refit on spin-consistent closed-shell
# singlets); the default is d1/tdep_rules_v1.csv.
# --widths <csv> takes another per-line width table (d1/perline_widths_v2_clean.csv); the default is
# d1/perline_widths_v2.csv.
# --rules-cation <csv> [--widths-cation <csv>] gives the charged species their own tables (d1/tdep_rules_cation_v1.csv
# once the cation MLMD profile fits exist; same columns as the neutral tables). A (band, quantity) row or a line
# family missing from a cation table is taken from the neutral table, and the log says which. Without these
# options charged species take the neutral tables (the Gate B4 assumption).
# --alt name:band:value[,name:band:value] adds variants in which the strength slope of one feature of the charged
# species is replaced (fraction of 300 K per 100 K at every size; neutrals keep tdep): the sensitivity check of version 5,
# s112:11.2:-0.004 (the cation 11.2 um slope at L = 5.1 ps instead of -0.047 at 16 ps; d1/tdep_rules_cation_v1.md).
# --b4 adds variants in which only the rules of charged species are changed (Gate B4 step b; neutrals keep tdep, and
# so does every species in a table without charged rows):
#   cc17, cc30     strength slope of the lines of the 6.2, 7.7 and 8.6 um features lower by 1.7 and 3.0 % of the
#                  300 K value per 100 K (the cloud-aimd cation - neutral difference: central value and 95 % bound)
#   shp30, shm30   position slopes of every feature times 1.3 and 0.7
#   wdp30, wdm30   width growth of every line family times 1.3 and 0.7
# --aliph-rules <csv> [--aliph-variants ...] [--gapfill-sticks <npz>] [--no-da-scatter] (SPHEREx Stage 1 Phase 2): the C-H
# stretch lines take the carrier-split rules (see ALIPH below); --grid-max extends GRID (SPHEREx Phase 3 uses 3,950 cm^-1).
# Output (HDF5): grid (cm^-1), energies (eV), species, tmax[species, E] (K), tdep and harm[species, E, grid] in eV
# per cm^-1 per absorbed photon, in_grid[species, E, variant] = share of E emitted inside the grid.
import argparse, csv, gzip, os, sys
import xml.etree.ElementTree as ET
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); D1 = os.path.join(HERE, "..", "d1")
sys.path.insert(0, D1)
from own_spectra import load_own_sticks  # noqa: E402

NS = "{http://www.astrochemistry.org/pahdb/theoretical}"
HC_K = 1.438776877           # h c / k, cm K
EV_CM = 8065.543937          # cm^-1 per eV
GRID = np.arange(450.0, 3400.25, 0.5)
T_LO, T_HI, T_START, DT = 300.0, 1200.0, 30.0, 15.0
FEATURES = [("3.3", 2800, 3300), ("6.2", 1540, 1700), ("7.7", 1220, 1470), ("8.6", 1100, 1220), ("11.2", 860, 925),
            ("12.0", 815, 860), ("12.7", 765, 815), ("13.5", 650, 765)]            # tdep_rules_v1.md, table 1
# line families of perline_widths_v2.csv; lines outside every family take the nearest family's width
WIDTH_FALLBACK = [(0, 650, 650), (1000, 1100, 1100), (1700, 2800, 1470), (3300, 1e9, 2800)]   # lo, hi, family lo
PED = (1700.0, 2800.0, 0.016, 0.009)                                                # range, share at 300 K, per 100 K
# --ped-ext R (SPHEREx Stage 1 Phase 2, coordinator 2026-12-12 item 5): the default pedestal stops abruptly at 2800
# cm^-1 (3.571 um), inside the 3.4 um window [2750, 2990] and between the 3.4 um baseline anchors (2620-2700,
# 3230-3310). With --ped-ext its density (the 1700-2800 density of the default) is kept to 2660 cm^-1 (centre of the
# low anchor), falls linearly to R times that density at 3270 (centre of the high anchor) and stays at R to the end of
# GRID. Between the anchor centres it is exactly linear, so the local-baseline band integrals of the 3.3/3.4 um
# rules (d1/aliph_rules_fit.py, dA) do not see it. R = 0.35: the MLMD floor at 3230-3450 over the floor at 2000-2200
# (0.39-0.44 for the 104 v8 neutrals, 0.23-0.33 for the 100 D1 cations, 300-900 K; L = 16 ps). The per-cm^-1 density
# of 1700-2660 is unchanged (the share of 1700-2800 drops by 2 % at R = 0.35), so the total pedestal share grows.
# Without the option the output is unchanged.
PED_EXT = None                                                                       # R, or None (default pedestal)
PED_RAMP = (2660.0, 3270.0)


def ped_shape():
    """Pedestal density shape on GRID (1 = the default 1700-2800 density)."""
    if PED_EXT is None:
        return ((GRID >= PED[0]) & (GRID < PED[1])).astype(float)
    w = np.where(GRID >= PED[0], 1.0, 0.0)
    r = (GRID - PED_RAMP[0]) / (PED_RAMP[1] - PED_RAMP[0])
    return np.where(GRID < PED_RAMP[0], w, np.where(GRID < PED_RAMP[1], 1.0 - (1.0 - PED_EXT) * r, PED_EXT))
# upper T of the rules, strength clip (lo, hi); for charged species only: CC strength-slope offset, position-slope
# factor, width-growth factor
VARIANTS = {"tdep": (T_HI, 0.5, 2.0, 0.0, 1.0, 1.0), "tdep900": (900.0, 0.5, 2.0, 0.0, 1.0, 1.0), "tdeplin": (np.inf, 0.05, 20.0, 0.0, 1.0, 1.0),
            "cc17": (T_HI, 0.5, 2.0, -0.017, 1.0, 1.0), "cc30": (T_HI, 0.5, 2.0, -0.030, 1.0, 1.0),
            "shp30": (T_HI, 0.5, 2.0, 0.0, 1.3, 1.0), "shm30": (T_HI, 0.5, 2.0, 0.0, 0.7, 1.0),
            "wdp30": (T_HI, 0.5, 2.0, 0.0, 1.0, 1.3), "wdm30": (T_HI, 0.5, 2.0, 0.0, 1.0, 0.7)}
CLAMPS = ["tdep900", "tdeplin"]; B4 = ["cc17", "cc30", "shp30", "shm30", "wdp30", "wdm30"]
CC_FEATURES = ("6.2", "7.7", "8.6")
ALT = {}                                                                            # variant: (feature, strength slope); charged only


def load_rules(path=None, wpath=None, base=None, log=None):
    """Rules per feature and per-line widths. base = (rules, widths) fills what the tables at path/wpath lack."""
    R = {(r["band"], r["quantity"]): r for r in csv.DictReader(open(path or os.path.join(D1, "tdep_rules_v1.csv")))}

    def rule(band, q):
        r = R[(band, q)]; a, b, sb = float(r["at_Nc50"]), float(r["per_decade_Nc"]), float(r["se_decade"])
        return a, (b if abs(b) > 2 * sb else 0.0)
    if base is None:
        W = [(float(r["lo_cm1"]), float(r["hi_cm1"]), float(r["fwhm_300K"]), float(r["fwhm_slope_per_100K"]))
             for r in csv.DictReader(open(wpath or os.path.join(D1, "perline_widths_v2.csv"))) if r["fwhm_300K"]]
        return {b: dict(pos=rule(b, "position"), strength=rule(b, "strength")) for b, *_ in FEATURES}, W
    out = {}; miss = []
    for b, *_ in FEATURES:
        out[b] = {}
        for k, q in (("pos", "position"), ("strength", "strength")):
            out[b][k] = rule(b, q) if (b, q) in R else base[0][b][k]
            if (b, q) not in R:
                miss.append(f"{b} {q}")
    own = {float(r["lo_cm1"]): (float(r["lo_cm1"]), float(r["hi_cm1"]), float(r["fwhm_300K"]), float(r["fwhm_slope_per_100K"]))
           for r in csv.DictReader(open(wpath)) if r["fwhm_300K"]} if wpath else {}
    W = [own.get(w[0], w) for w in base[1]]
    miss += [f"width {w[0]:.0f}-{w[1]:.0f}" for w in base[1] if w[0] not in own]
    if log is not None:
        log.append("charged species: own rules for " + (", ".join(f"{b} {q}" for b, q in sorted(R) if q in ("position", "strength")) or "nothing")
                   + f"; own widths for {len(own)} line families; from the neutral tables: " + (", ".join(miss) or "nothing"))
    return out, W


RULES, WIDTHS = load_rules()
RULES_Q = WIDTHS_Q = None                                                           # charged species; None = as neutral

# ---------------------------------------------------------------------------------------------------------------------
# --aliph-rules <csv> (SPHEREx Stage 1 Phase 2): the C-H stretch lines (above CH_MIN after the species' ch_scale) take
# the carrier-split rules of d1/tdep_rules_aliph_v1.csv instead of the Stage-0 3.3 um rule; every other line keeps the
# Stage-0 tables. Needs the species columns carrier (arom, CH3, CH2) and ch_scale (slice/species_aliph_v1.csv).
#   routing   as d1/aliph_rules_fit.route: arom carrier -> 3.3_arom; CH3 -> 3.3_arom (f >= FA), CH3_hi (2940 <= f < FA),
#             CH3_lo (f < 2940); CH2 -> 3.3_arom, CH2_hi (2900 <= f < FA), CH2_lo (f < 2900); FA = 3025 cm^-1
#   rules     per (charge, carrier, band): position p = f + pos300 + position dTe, FWHM width300 + width dTe (dTe as the
#             Stage-0 rules: (T - 300)/100 within [300, 1200] K); size terms where > 2 s.e., with Nc held within the
#             fitted 20-120 C. Neutral aromatic species have no fitted rule: they take the mean of the q0 CH3 and CH2
#             3.3_arom rules (both carriers fitted on v8 sticks; the two differ by < 0.5 cm^-1/100 K).
#   strength  3.3_arom: clip(1 + strength dTe, 0.5, 2). Sub-bands: scale300_b / scale300_arom x g(T)/g(300), with the
#             tabulated v600/v900 (linear in T between 300, T600 and T900, held at the 900 K value above, as the closure
#             does) and >= 0. The 3.3_arom scale300 (MLMD over sticks at 300 K, 0.98-1.18) is divided out of every
#             C-H band and of dA, so the 3.3 um band keeps the DFT/PAHdb stick intensity at 300 K (the Stage-0
#             convention of the 6-17 um bands) and the 3.4/3.3 ratios stay those of the MLMD.
#   dA        the residual 3.4 um background of the rules fit, (d0 + d1 min(Nc, 120)) phi_P(T) in P1 2750-2850,
#             P2 2850-2940, P3 2940-2990 cm^-1, plus a per-species term eps = z sigma(T) (z ~ N(0, 1) seeded by the
#             species name, sigma = DA_SIGMA, split by phi) unless --no-da-scatter; held at 300/900 K outside 300-900 K;
#             clipped at >= 0 per window; the three boxes are smoothed by a Gaussian of FWHM DA_FWHM (coordinator
#             2026-12-13 guardrail 2.2: no steps) and emitted like the pedestal, density x Planck factor. On every
#             species, aromatic ones included (Gate S2 sees the 2 nu(CC) bleed).
# Variants (--aliph-variants, comma-separated; tdep is always written):
#   noda     without dA
#   hb343    + a v = 2 -> 1 hot band of every 3.3_arom line, at p - 110 cm^-1, FWHM 32 cm^-1, strength 2 exp(-h c p / k T)
#            times the line's (the harmonic-oscillator population ratio; 0.03-0.08 of the 3.3 um band at 1,100-1,400 K)
#   mai33    the 3.3_arom lines take the Stage-0 3.3 um rule and widths (Mai et al.: -9.15 cm^-1/100 K for neutrals;
#            the cation tables for cations), no pos300; sub-bands and dA unchanged (coordinator --alt-33-mai)
#   ch2p15   neutral sub-band strengths: CH2 x 1.15, CH3 x 0.85 (coordinator decision 3: +-15 % neutral CH2/CH3 scale)
#   ch2m15   CH2 x 0.85, CH3 x 1.15
#   da_p25   dA x 1.25 (all of it: mean + per-species scatter, after the clip; both charges; coordinator 2026-12-14 11:18:
#            the MLMD-pinned 1 sigma of dA once both charges' zero points are pinned)
#   da_m25   dA x 0.75
# tdep_rules_aliph_v2.csv (two-stage, coordinator 2026-12-14 11:18) fits the q0 dA_P1..P3 independently on the 28
# aromatic neutrals, so its q0 d1_P / d1_3.4 is no window shape (at 300 K d1_3.4 = -0.03 and the ratios are unbounded).
# For q0 on a two-stage table the scatter eps is split by the species' own clipped window means, max(dA_P, 0) / sum
# (window widths / 240 where that sum is < 0.5 km/mol); q1 and v1 tables keep phi = d1_P / d1_3.4 (unchanged).
# DA_SIGMA is the robust s.d. of the 3.4_b residual of each table's own closure (same definition: q0 CH3 neutrals,
# q1 D1 aromatic cations), so it depends on the table: v2 q0 10.6/10.4/15.4 (v1 9.9/11.7/25.1); q1 is the same.
ALIPH = None
CH_MIN, FA = 2500.0, 3025.0
ALIPH_VARIANTS = ["noda", "hb343", "mai33", "ch2p15", "ch2m15", "da_p25", "da_m25"]
DA_SCALE = {"da_p25": 1.25, "da_m25": 0.75}
DA_FWHM = 38.0
DA_WIN = {"P1": (2750.0, 2850.0), "P2": (2850.0, 2940.0), "P3": (2940.0, 2990.0)}
# residual scatter of the 3.4_b window, robust s.d. of MLMD - rules over species (rules_aliph_closure_L16.tsv), km/mol
# at 300/600/900 K: q0 from the CH3 neutrals (the cleanest q0 carrier), q1 from the 99 D1 aromatic cations
DA_SIGMA = {0: (9.9, 11.7, 25.1), 1: (8.7, 12.1, 21.6)}
DA_SIGMA_V2 = {0: (10.6, 10.4, 15.4), 1: (8.7, 12.1, 21.6)}                           # tdep_rules_aliph_v2.csv closure
TWO_STAGE = False                                                                     # set by load_aliph
HB_SHIFT, HB_FWHM = -110.0, 32.0
NC_RANGE = (20.0, 120.0)
DA_SCATTER = True
GAPFILL = {}


def load_aliph(path):
    R = {}
    for r in csv.DictReader(open(path)):
        R[(int(r["charge"]), r["carrier"], r["band"], r["quantity"])] = {k: (float(v) if v not in ("", "nan") else np.nan) if k not in (
            "charge", "carrier", "band", "quantity", "unit", "note") else v for k, v in r.items()}
    return R


def aliph_params(q, car, nc):
    """Per band: dict(pos300, pos, w300, w, g300, s, tab=(T600, T900, v600, v900)); 3.3_arom g300 = 1 (see above)."""
    R = ALIPH; x = np.log10(min(max(nc, NC_RANGE[0]), NC_RANGE[1]) / 50.0)

    def rv(cr, b, qty):
        r = R[(q, cr, b, qty)]
        bb = r["per_decade_Nc"] if np.isfinite(r["se_decade"]) and abs(r["per_decade_Nc"]) > 2 * r["se_decade"] else 0.0
        return r["at_Nc50"] + bb * x
    cars = ("CH3", "CH2") if (q == 0 and car == "arom") else (car,)
    ar = {k: np.mean([rv(c, "3.3_arom", k) for c in cars]) for k in ("pos300", "position", "width300", "width", "scale300", "strength")}
    out = {"3.3_arom": dict(pos300=ar["pos300"], pos=ar["position"], w300=ar["width300"], w=ar["width"], g300=1.0, s=ar["strength"], tab=None)}
    if car != "arom":
        for b in (f"{car}_hi", f"{car}_lo"):
            rs = R[(q, car, b, "strength")]
            out[b] = dict(pos300=rv(car, b, "pos300"), pos=rv(car, b, "position"), w300=rv(car, b, "width300"), w=rv(car, b, "width"),
                          g300=rv(car, b, "scale300") / ar["scale300"], s=0.0, tab=(rs["T600"], rs["T900"], rs["v600"], rs["v900"]))
    da = {}
    for P in DA_WIN:
        d0 = [R[(q, "all", f"dA_{P}", "d0")][f"v{t}"] for t in (300, 600, 900)]
        d1 = [R[(q, "all", f"dA_{P}", "d1")][f"v{t}"] for t in (300, 600, 900)]
        da[P] = np.array([a + b * min(nc, NC_RANGE[1]) for a, b in zip(d0, d1)]) / ar["scale300"]
    if TWO_STAGE and q == 0:
        pos = np.array([np.maximum(da[P], 0.0) for P in DA_WIN]); tot = pos.sum(0)
        wid = np.array([hi - lo for lo, hi in DA_WIN.values()]) / 240.0
        sh = np.where(tot[None, :] >= 0.5, pos / np.maximum(tot, 1e-12)[None, :], wid[:, None])
        phi = {P: sh[i] for i, P in enumerate(DA_WIN)}
    else:
        phi = {P: np.array([R[(q, "all", f"dA_{P}", "d1")][f"v{t}"] / R[(q, "all", "dA_3.4", "d1")][f"v{t}"] for t in (300, 600, 900)]) for P in DA_WIN}
    return out, da, phi


def route(f, car):
    b = np.full(f.size, "3.3_arom", dtype=object)
    if car == "CH3":
        b[(f < FA) & (f >= 2940)] = "CH3_hi"; b[f < 2940] = "CH3_lo"
    elif car == "CH2":
        b[(f < FA) & (f >= 2900)] = "CH2_hi"; b[f < 2900] = "CH2_lo"
    return b


def da_boxes():
    """P1/P2/P3 boxes on GRID smoothed by a Gaussian of FWHM DA_FWHM, each with unit integral over 2750-2990 cm^-1 (the
    3.4_b window of the rules fit; coordinator guardrail 2.2), so the tails outside the window add 1-6 % more."""
    s = DA_FWHM / 2.3548; out = {}
    from scipy.special import erf
    for P, (lo, hi) in DA_WIN.items():
        out[P] = 0.5 * (erf((GRID - lo) / (s * np.sqrt(2))) - erf((GRID - hi) / (s * np.sqrt(2)))) / (hi - lo)
        w = (GRID >= 2750.0) & (GRID <= 2990.0)
        out[P] /= out[P][w].sum() * (GRID[1] - GRID[0])          # renormalised: the box's integral over the 3.4_b window is 1
    return out


def cascade_aliph(args):
    """cascade() with the C-H stretch lines on the carrier-split rules (see ALIPH above). Variants: tdep + ALIPH_VARIANTS
    requested; the lines below CH_MIN and the harmonic reference are as in cascade() (Stage-0 tdep)."""
    name, nc, nu, A, energies, variants, charge, car = args
    import zlib
    keep = nu > 0; nu, A = nu[keep], A[keep]
    Tg = np.geomspace(10.0, 6000.0, 4000)
    x = HC_K * nu[None, :] / Tg[:, None]; ex = np.exp(-x)
    C = (x ** 2 * ex / (1 - ex) ** 2).sum(1) / HC_K
    U = np.concatenate([[0.0], np.cumsum(0.5 * (C[1:] + C[:-1]) * np.diff(Tg))])
    tmax = np.interp(np.array(energies) * EV_CM, U, Tg)
    edges = np.unique(np.concatenate([np.arange(T_START, tmax.max(), DT), tmax]))
    ps, ss, w0, ws = line_rules(nu, nc, charge)
    act = A > 1e-6 * A.sum()
    nua, Aa, psa, ssa, w0a, wsa = nu[act], A[act], ps[act], ss[act], w0[act], ws[act]
    ch = nua >= CH_MIN; nb_, Ab_, psb, ssb, w0b, wsb = nua[~ch], Aa[~ch], psa[~ch], ssa[~ch], w0a[~ch], wsa[~ch]
    fc, Ac = nua[ch], Aa[ch]; band = route(fc, car); par, da, phi = aliph_params(charge, car, nc)
    p300 = np.array([par[b]["pos300"] for b in band]); pslo = np.array([par[b]["pos"] for b in band])
    wd300 = np.array([par[b]["w300"] for b in band]); wdslo = np.array([par[b]["w"] for b in band])
    ar = band == "3.3_arom"; ssc = np.array([par[b]["s"] for b in band])
    q0scale = {"ch2p15": {"CH2": 1.15, "CH3": 0.85}, "ch2m15": {"CH2": 0.85, "CH3": 1.15}}
    z = np.random.default_rng(zlib.crc32(name.encode())).standard_normal() if DA_SCATTER else 0.0
    sig = np.array((DA_SIGMA_V2 if TWO_STAGE else DA_SIGMA)[1 if charge else 0])
    boxes = da_boxes(); dg = GRID[1] - GRID[0]
    pshape = ped_shape(); ped = pshape > 0
    harm = np.zeros((len(energies), GRID.size), np.float32); tdep = {v: np.zeros_like(harm) for v in variants}
    acc = {v: np.zeros(GRID.size) for v in variants}; eline = np.zeros(nua.size); done = 0
    gsig = 15.0 / 2.3548
    Tk = np.array([300.0, 600.0, 900.0])

    def gsub(b, T):
        if par[b]["tab"] is None:
            return None
        T6, T9, v6, v9 = par[b]["tab"]
        return max(par[b]["g300"] * np.interp(T, [300.0, T6, T9], [1.0, v6, v9]), 0.0)
    for lo, hi in zip(edges[:-1], edges[1:]):
        T = 0.5 * (lo + hi); dU = np.interp(hi, Tg, U) - np.interp(lo, Tg, U)
        w = Aa * nua ** 3 / np.expm1(HC_K * nua / T)
        eline += dU * w / w.sum()
        dTe = (min(max(T, T_LO), T_HI) - 300.0) / 100.0
        # lines below CH_MIN: Stage-0 tdep, shared by every variant
        pb = nb_ + psb * dTe; gb = np.clip(1 + ssb * dTe, 0.5, 2.0); gamb = 0.5 * (w0b + wsb * dTe)
        wb = Ab_ * gb * pb ** 3 / np.expm1(HC_K * pb / T)
        # C-H lines, base rules
        pc = fc + p300 + pslo * dTe; gamc = 0.5 * (wd300 + wdslo * dTe)
        gc = np.where(ar, np.clip(1 + ssc * dTe, 0.5, 2.0), 0.0)
        for b in set(band) - {"3.3_arom"}:
            gc[band == b] = gsub(b, T)
        dA = np.array([max(np.interp(T, Tk, da[P] + z * sig * phi[P]), 0.0) for P in DA_WIN])
        Lb_cache = None
        for v in variants:
            pcv, gamv, gcv = pc, gamc, gc.copy(); extra = None
            if v == "mai33":
                pcv = pc.copy(); gamv = gamc.copy()
                pcv[ar] = fc[ar] + psa[ch][ar] * dTe; gamv[ar] = 0.5 * (w0a[ch][ar] + wsa[ch][ar] * dTe)
                gcv[ar] = np.clip(1 + ssa[ch][ar] * dTe, 0.5, 2.0)
            if v in q0scale and charge == 0 and car in q0scale[v]:
                gcv[~ar] *= q0scale[v][car]
            if v == "hb343":
                f2 = 2.0 * np.exp(-HC_K * pc[ar] / T)
                extra = (pc[ar] + HB_SHIFT, np.full(ar.sum(), 0.5 * HB_FWHM), Ac[ar] * gcv[ar] * f2)
            wc = Ac * gcv * pcv ** 3 / np.expm1(HC_K * pcv / T)
            P_, G_, W_ = [pb, pcv], [gamb, gamv], [wb, wc]
            if extra is not None:
                P_.append(extra[0]); G_.append(extra[1]); W_.append(extra[2] * extra[0] ** 3 / np.expm1(HC_K * extra[0] / T))
            Atot = (Ab_ * gb).sum() + (Ac * gcv).sum()
            wped = np.zeros(GRID.size)
            wped[ped] = (PED[2] + PED[3] * dTe) * Atot / (PED[1] - PED[0]) * pshape[ped] * GRID[ped] ** 3 / np.expm1(HC_K * GRID[ped] / T)
            if v != "noda":
                dens = sum(dA[i] * boxes[P] for i, P in enumerate(DA_WIN))
                if v in DA_SCALE:
                    dens = dens * DA_SCALE[v]
                wped = wped + dens * GRID ** 3 / np.expm1(HC_K * GRID / T)
            norm = sum(x_.sum() for x_ in W_) + wped.sum() * dg
            spec = wped.copy()
            for k_, (pp, gg, ww) in enumerate(zip(P_, G_, W_)):
                big = ww > 1e-7 * norm
                if k_ == 0:                                                           # the shared lines: one evaluation per step
                    if Lb_cache is None:
                        Lb_cache = ((ww[big, None] * (gg[big, None] / np.pi) / ((GRID[None, :] - pp[big, None]) ** 2 + gg[big, None] ** 2)).sum(0), big)
                    spec += Lb_cache[0]
                else:
                    spec += (ww[big, None] * (gg[big, None] / np.pi) / ((GRID[None, :] - pp[big, None]) ** 2 + gg[big, None] ** 2)).sum(0)
            acc[v] += dU / norm * spec
        while done < len(energies) and hi >= tmax[done] - 1e-9:
            for v in variants:
                tdep[v][done] = acc[v] / EV_CM
            Gs = np.exp(-0.5 * ((GRID[None, :] - nua[:, None]) / gsig) ** 2) / (gsig * np.sqrt(2 * np.pi))
            harm[done] = (eline[:, None] * Gs).sum(0) / EV_CM
            done += 1
    ing = np.stack([tdep["tdep"].sum(1) * dg / np.array(energies), harm.sum(1) * dg / np.array(energies)], 1)
    return name, tmax, tdep, harm, ing


def line_rules(nu, nc, charge=0):
    """Per line: position slope (cm^-1 per 100 K), strength slope (fraction per 100 K), FWHM at 300 K and its slope."""
    RULES, WIDTHS = (RULES_Q, WIDTHS_Q) if charge and RULES_Q is not None else (globals()["RULES"], globals()["WIDTHS"])
    x = np.log10(nc / 50.0)
    ps = np.zeros_like(nu); ss = np.zeros_like(nu); w0 = np.zeros_like(nu); ws = np.zeros_like(nu)
    for b, lo, hi in FEATURES:
        m = (nu >= lo) & (nu < hi)
        ps[m] = RULES[b]["pos"][0] + RULES[b]["pos"][1] * x
        ss[m] = RULES[b]["strength"][0] + RULES[b]["strength"][1] * x
    fam = {lo: (a, s) for lo, hi, a, s in WIDTHS}
    for lo, hi, a, s in WIDTHS:
        m = (nu >= lo) & (nu < hi); w0[m] = a; ws[m] = s
    for lo, hi, f in WIDTH_FALLBACK:
        m = (nu >= lo) & (nu < hi); w0[m], ws[m] = fam[f]
    assert (w0 > 0).all()
    return ps, ss, w0, ws


def cascade(args):
    name, nc, nu, A, energies, variants, charge = args
    keep = nu > 0; nu, A = nu[keep], A[keep]
    Tg = np.geomspace(10.0, 6000.0, 4000)
    x = HC_K * nu[None, :] / Tg[:, None]; ex = np.exp(-x)
    C = (x ** 2 * ex / (1 - ex) ** 2).sum(1) / HC_K                                  # cm^-1 per K
    U = np.concatenate([[0.0], np.cumsum(0.5 * (C[1:] + C[:-1]) * np.diff(Tg))])
    tmax = np.interp(np.array(energies) * EV_CM, U, Tg)
    edges = np.unique(np.concatenate([np.arange(T_START, tmax.max(), DT), tmax]))
    ps, ss, w0, ws = line_rules(nu, nc, charge)
    act = A > 1e-6 * A.sum()                                                          # lines that can emit
    nua, Aa, psa, ssa, w0a, wsa = nu[act], A[act], ps[act], ss[act], w0[act], ws[act]
    cc = np.zeros(nua.size, bool)
    for b, lo, hi in FEATURES:
        if b in CC_FEATURES:
            cc |= (nua >= lo) & (nua < hi)
    ssalt = {}
    for v, (b, val) in (ALT.items() if charge else ()):
        lo, hi = next((lo, hi) for f, lo, hi in FEATURES if f == b)
        ssalt[v] = np.where((nua >= lo) & (nua < hi), val, ssa)
    pshape = ped_shape(); ped = pshape > 0; dg = GRID[1] - GRID[0]
    harm = np.zeros((len(energies), GRID.size), np.float32); tdep = {v: np.zeros_like(harm) for v in variants}
    acc = {v: np.zeros(GRID.size) for v in variants}; eline = np.zeros(nua.size); done = 0
    sig = 15.0 / 2.3548
    for lo, hi in zip(edges[:-1], edges[1:]):
        T = 0.5 * (lo + hi); dU = np.interp(hi, Tg, U) - np.interp(lo, Tg, U)
        # harmonic reference
        w = Aa * nua ** 3 / np.expm1(HC_K * nua / T)
        eline += dU * w / w.sum()
        # temperature rules (variants that share the rule temperature and the clip share the step)
        step = {}; key = {}
        for v in variants:
            V = VARIANTS.get(v, VARIANTS["tdep"])
            thi, c0, c1, dcc, fsh, fwd = V if charge else V[:3] + (0.0, 1.0, 1.0)
            sv = ssalt.get(v, ssa)
            dTe = (min(max(T, T_LO), thi) - 300.0) / 100.0; key[v] = (dTe, c0, c1, dcc, fsh, fwd, v if v in ssalt else "")
            if key[v] not in step:
                p = nua + psa * fsh * dTe; g = np.clip(1 + (sv + dcc * cc) * dTe, c0, c1); gam = 0.5 * (w0a + wsa * fwd * dTe)
                w = Aa * g * p ** 3 / np.expm1(HC_K * p / T)
                wped = np.zeros(GRID.size)
                wped[ped] = (PED[2] + PED[3] * dTe) * (Aa * g).sum() / (PED[1] - PED[0]) * pshape[ped] * GRID[ped] ** 3 / np.expm1(HC_K * GRID[ped] / T)
                norm = w.sum() + wped.sum() * dg
                big = w > 1e-7 * norm
                L = (gam[big, None] / np.pi) / ((GRID[None, :] - p[big, None]) ** 2 + gam[big, None] ** 2)
                step[key[v]] = dU / norm * ((w[big, None] * L).sum(0) + wped)
            acc[v] += step[key[v]]
        while done < len(energies) and hi >= tmax[done] - 1e-9:                      # snapshot when T_max(E) is reached
            for v in variants:
                tdep[v][done] = acc[v] / EV_CM
            G = np.exp(-0.5 * ((GRID[None, :] - nua[:, None]) / sig) ** 2) / (sig * np.sqrt(2 * np.pi))
            harm[done] = (eline[:, None] * G).sum(0) / EV_CM
            done += 1
    ing = np.stack([tdep["tdep"].sum(1) * dg / np.array(energies), harm.sum(1) * dg / np.array(energies)], 1)
    return name, tmax, tdep, harm, ing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("species"); ap.add_argument("xml"); ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=32); ap.add_argument("--energies", default="3,4,5,6,8,10,12")
    ap.add_argument("--clamps", action="store_true"); ap.add_argument("--b4", action="store_true"); ap.add_argument("--rules")
    ap.add_argument("--widths"); ap.add_argument("--rules-cation"); ap.add_argument("--widths-cation")
    ap.add_argument("--alt", default=""); ap.add_argument("--ped-ext", type=float, default=None)
    ap.add_argument("--aliph-rules"); ap.add_argument("--aliph-variants", default=",".join(ALIPH_VARIANTS))
    ap.add_argument("--gapfill-sticks"); ap.add_argument("--grid-max", type=float, default=None)
    ap.add_argument("--no-da-scatter", action="store_true")
    a = ap.parse_args()
    global RULES, WIDTHS, RULES_Q, WIDTHS_Q, PED_EXT, ALIPH, GRID, DA_SCATTER, TWO_STAGE
    PED_EXT = a.ped_ext                                                               # before the pool forks
    if a.grid_max:                                                                    # SPHEREx Phase 3 needs 2.6-3.9 um: GRID to ~3,950 cm^-1
        GRID = np.arange(450.0, a.grid_max + 0.25, 0.5)
    if a.aliph_rules:
        ALIPH = load_aliph(a.aliph_rules); DA_SCATTER = not a.no_da_scatter
        TWO_STAGE = "two-stage" in ALIPH[(0, "all", "dA_3.4", "d0")]["note"]
        assert not (a.clamps or a.b4 or a.alt), "--aliph-rules does not combine with --clamps, --b4 or --alt"
    if a.gapfill_sticks:
        z = np.load(a.gapfill_sticks)
        for n in z["names"]:
            GAPFILL[str(n)] = (z[f"f_{n}"], z[f"I_{n}"])
    for x in filter(None, a.alt.split(",")):
        n, b, val = x.split(":"); assert n not in VARIANTS and n != "harm" and b in [f[0] for f in FEATURES]; ALT[n] = (b, float(val))
    if a.rules or a.widths:
        RULES, WIDTHS = load_rules(a.rules, a.widths)                                 # before the pool forks
    if a.rules_cation or a.widths_cation:
        log = []
        RULES_Q, WIDTHS_Q = load_rules(a.rules_cation or os.devnull, a.widths_cation, base=(RULES, WIDTHS), log=log)
        print(log[0], flush=True)
    import h5py
    energies = [float(x) for x in a.energies.split(",")]
    rows = [r for r in csv.DictReader(open(a.species)) if r["status"] == "use"]
    own = load_own_sticks() if any(r["source"] == "own" for r in rows) else {}
    want = {int(r["uid"]) for r in rows if r["source"] == "pahdb"}; sticks = {}
    with (gzip.open(a.xml) if a.xml.endswith(".gz") else open(a.xml, "rb")) as f:
        for ev, el in ET.iterparse(f, events=("end",)):
            if el.tag != NS + "specie":
                continue
            if int(el.get("uid")) in want:
                ms = el.find(NS + "transitions").findall(NS + "mode")
                sticks[int(el.get("uid"))] = (np.array([float(m.find(NS + "frequency").text) for m in ms]),
                                              np.array([float(m.find(NS + "intensity").text) for m in ms]))
            el.clear()
    tasks = []; variants = ["tdep"] + (CLAMPS if a.clamps else []) + (B4 if a.b4 else []) + list(ALT)
    if ALIPH is not None:
        variants = ["tdep"] + [v for v in a.aliph_variants.split(",") if v]
        assert all(v in ALIPH_VARIANTS for v in variants[1:]), variants
    for r in rows:
        if r["source"] == "gapfill":
            nu, A = GAPFILL[r["species"]]
        else:
            nu, A = own[r["species"]] if r["source"] == "own" else sticks[int(r["uid"])]
        if ALIPH is not None:                                                         # C-H stretches onto the axis of their rule
            nu = np.where(nu >= CH_MIN, nu * float(r["ch_scale"]), nu)
            tasks.append((r["species"], int(r["nC"]), nu, A, energies, variants, int(r["charge"]), r["carrier"]))
        else:
            tasks.append((r["species"], int(r["nC"]), nu, A, energies, variants, int(r["charge"])))
    print(f"{len(tasks)} species, {len(energies)} photon energies, grid {GRID[0]:.0f}-{GRID[-1]:.0f} cm^-1 ({GRID.size} points)", flush=True)
    with Pool(a.jobs) as pool, h5py.File(a.out, "w") as h:
        h["grid"] = GRID; h["energies"] = energies
        h["species"] = np.array([t[0] for t in tasks], dtype="S")
        dt = {v: h.create_dataset(v, (len(tasks), len(energies), GRID.size), "f4") for v in variants}
        dh = h.create_dataset("harm", (len(tasks), len(energies), GRID.size), "f4")
        tm = np.zeros((len(tasks), len(energies))); ing = np.zeros((len(tasks), len(energies), 2))
        idx = {t[0]: i for i, t in enumerate(tasks)}
        for k, (name, tmax, td, hm, ig) in enumerate(pool.imap_unordered(cascade_aliph if ALIPH is not None else cascade, tasks, chunksize=2)):
            i = idx[name]; dh[i] = hm; tm[i] = tmax; ing[i] = ig
            for v in variants:
                dt[v][i] = td[v]
            if (k + 1) % 100 == 0:
                print(f"  {k + 1}/{len(tasks)}", flush=True)
        h["tmax"] = tm; h["in_grid"] = ing
        h.attrs["rules"] = os.path.basename(a.rules or "tdep_rules_v1.csv")
        h.attrs["widths"] = os.path.basename(a.widths or "perline_widths_v2.csv")
        h.attrs["rules_cation"] = os.path.basename(a.rules_cation or "") or "as neutral"
        h.attrs["widths_cation"] = os.path.basename(a.widths_cation or "") or "as neutral"
        h.attrs["alt"] = a.alt
        h.attrs["ped_ext"] = "none (1700-2800 cm^-1)" if PED_EXT is None else f"R = {PED_EXT} (ramp {PED_RAMP[0]:.0f}-{PED_RAMP[1]:.0f} cm^-1)"
        if ALIPH is not None:
            h.attrs["aliph_rules"] = os.path.basename(a.aliph_rules)
            h.attrs["aliph"] = (f"C-H lines >= {CH_MIN:.0f} cm^-1 on {os.path.basename(a.aliph_rules)} (FA {FA:.0f}); dA smoothed FWHM {DA_FWHM}, "
                                f"scatter {'on' if DA_SCATTER else 'off'} sigma {DA_SIGMA_V2 if TWO_STAGE else DA_SIGMA}"
                                f"{' (two-stage table: q0 eps split by own window means)' if TWO_STAGE else ''}; Nc held in {NC_RANGE}; hot band {HB_SHIFT}/{HB_FWHM}")
        h.attrs["variants"] = (f"tdep: {h.attrs['rules']} + {h.attrs['widths']} (charged species: {h.attrs['rules_cation']}, "
                               f"{h.attrs['widths_cation']}); harm: fixed lines, Gaussian FWHM 15 cm^-1")
    nc = np.array([t[1] for t in tasks])
    for j, E in enumerate(energies):
        print(f"  {E:4.0f} eV: T_max median {np.median(tm[:, j]):5.0f} K (Nc<40: {np.median(tm[nc < 40, j]):5.0f}, Nc>=100: "
              f"{np.median(tm[nc >= 100, j]):5.0f}); share of E inside the grid tdep {np.median(ing[:, j, 0]):.3f}, harm {np.median(ing[:, j, 1]):.3f}")


if __name__ == "__main__":
    main()
