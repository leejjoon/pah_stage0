# JWST PDRs4All Orion Bar (HII, APDR, DF1, DF2, DF3) measurement through slice/measure_spherex.py (v2b),
# at native NIRSpec R = 2700 and convolved to SPHEREx Band 4 (R = 35) + Band 5 (R = 110) (Phase 5, SPHEREX_STAGE1_PLAN.md).
#   python slice/orion_spherex.py <template_v2b.json> <out dir> [--pdrs4all /var/tmp/jjlee-pah/data/pdrs4all] [--nmc 30]
# Outputs in <out dir>:
#   feat_orion_spherex.csv       measure_spherex.py v2b columns + template, line_mode (clean/raw/bra_sub), mc, IW3_tot,
#                                I685, I725 (MIRI aliphatic bends)
#   orion_subbands_miri.json     Peeters+ (2024) published PAHG/PAHFIT 3.29-3.56 um sub-bands (tableb1.tsv), our own
#                                R = 2700 5-sub-band (3.40/3.43/3.46/3.51/3.56 um) decomposition, and MIRI 6.85/7.25 um bends
import argparse, csv, json, os, sys
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import median_filter
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure_spherex as MS  # noqa: E402

REGIONS = ["HII", "APDR", "DF1", "DF2", "DF3"]
# Case B H I recombination ratios relative to Br-alpha 4.0523 um (T_e = 10^4 K, n_e = 10^4 cm^-3; Hummer & Storey 1987)
CASEB_BRA = [
    (2.6259, 0.570),   # Br-beta 4-6
    (2.7583, 0.0456),  # Pf-12
    (2.8730, 0.0542),  # Pf-11
    (3.0392, 0.0659),  # Pf-epsilon 5-10
    (3.2970, 0.0922),  # Pf-delta 5-9
    (3.7406, 0.1355),  # Pf-gamma 5-8
    (3.7494, 0.0165),  # Hu-16
    (3.8195, 0.0195),  # Hu-15
    (3.9075, 0.0235),  # Hu-14
    (4.0209, 0.0287),  # Hu-13
    (4.0523, 1.0000),  # Br-alpha 4-5
    (4.1708, 0.0357),  # Hu-12
    (4.3765, 0.0455),  # Hu-11
]


def read_tcomb(path):
    """Read Peeters+ 2024 combined NIRSpec templates (0.97-5.27 um, MJy/sr)."""
    rows = []
    for raw in open(path):
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith(("recno", "um", "---")):
            continue
        p = s.split()
        if len(p) == 12 and p[0].isdigit():
            rows.append([float(x) for x in p[1:]])
    d = np.array(rows)
    d = d[(d[:, 0] >= 2.40) & (d[:, 0] <= 4.50)]
    out = {}
    for i, t in enumerate(REGIONS):
        f, e = d[:, 1 + 2 * i], d[:, 2 + 2 * i]
        g = (f != 0) | (e != 0)
        out[t] = (d[g, 0], f[g], np.where(e[g] > 0, e[g], np.median(e[g][e[g] > 0])))
    return out


def read_tableb1(path):
    """Read narrow gas lines (excluding PAH* entries) and published PAH sub-bands from Peeters+ 2024 tableb1.tsv."""
    gas = {t: [] for t in REGIONS}
    pah = {t: {} for t in REGIONS}
    # Columns after split("\t"): 0 recno, 1 Line, 2 n_Line, 3 NLine, 4 Wave,
    # then for i in 0..4 (HII, APDR, DF1, DF2, DF3): 5+3*i wavefit, 6+3*i Int, 7+3*i e_Int
    for raw in open(path):
        if not raw.strip() or raw.startswith("#") or raw.lstrip().startswith(("recno", "um", "---")):
            continue
        p = raw.rstrip("\n").split("\t")
        if len(p) < 8 or not p[0].strip().isdigit():
            continue
        name = p[1].strip()
        w0 = float(p[4].strip()) if p[4].strip() else None
        for i, t in enumerate(REGIONS):
            wf = float(p[5 + 3 * i].strip()) if len(p) > 5 + 3 * i and p[5 + 3 * i].strip() else w0
            iv = float(p[6 + 3 * i].strip()) if len(p) > 6 + 3 * i and p[6 + 3 * i].strip() else None
            ev = float(p[7 + 3 * i].strip()) if len(p) > 7 + 3 * i and p[7 + 3 * i].strip() else None
            if name.startswith("PAH"):
                if iv is not None:
                    pah[t][name] = dict(wave=wf, flux_mWm2sr=iv, err_mWm2sr=ev)
            elif wf is not None and 2.40 <= wf <= 4.50:
                # Mask if detected in this template, or if a strong HI / H2 / HeI / Fe line anywhere
                if iv is not None or name.startswith(("HI ", "H2 ", "HeI", "[Fe")):
                    hw = 0.0045 if wf in (3.2970, 3.7406, 4.0523, 2.6259) or name in ("HI 4-5", "HI 5-9", "HI 5-8", "HI 4-6") else 0.0030
                    gas[t].append((wf, hw, name))
    return gas, pah


def clean_nirspec(wav, fnu, enu, gas_lines):
    """Interpolate across narrow atomic/H2 gas lines (FWHM ~ 1.2 nm at R=2700, vs >=15-40 nm for PAH sub-bands)."""
    mask = np.zeros(wav.size, bool)
    for wc, hw, _ in gas_lines:
        mask |= np.abs(wav - wc) <= hw
    good = ~mask
    fc = np.interp(wav, wav[good], fnu[good])
    ec = np.interp(wav, wav[good], enu[good])
    # Despike any residual single-pixel >6-sigma narrow cosmic/line spike against a 7-px running median
    med = median_filter(fc, 7, mode="nearest")
    mad = median_filter(np.abs(fc - med), 21, mode="nearest") * 1.4826
    spike = np.abs(fc - med) > 6.0 * np.maximum(mad, ec)
    if spike.any() and (~spike).sum() > 10:
        fc = np.interp(wav, wav[~spike], fc[~spike])
    return fc, ec, int((mask | spike).sum())


def subtract_caseb_from_bra(fine_lam, fl_raw):
    """Estimate Br-alpha 4.0523 um integrated flux in F_lambda units and subtract Case B H I lines on FINE."""
    # Local continuum around Br-alpha (4.01-4.035 and 4.07-4.10 um, avoiding Hu-13 at 4.021)
    c_mask = ((fine_lam >= 3.98) & (fine_lam <= 4.005)) | ((fine_lam >= 4.075) & (fine_lam <= 4.105))
    l_mask = (fine_lam >= 4.040) & (fine_lam <= 4.065)
    c_fit = np.polyval(np.polyfit(fine_lam[c_mask], fl_raw[c_mask], 1), fine_lam)
    f_bra = max(float(np.trapezoid(np.maximum(fl_raw[l_mask] - c_fit[l_mask], 0.0), fine_lam[l_mask])), 0.0)
    out = fl_raw.copy()
    for wc, rat in CASEB_BRA:
        # Subtract unresolved narrow Gaussian (FWHM = wc / 2700) of integral f_bra * rat
        sig = (wc / 2700.0) / 2.3548
        out -= (f_bra * rat) * np.exp(-0.5 * ((fine_lam - wc) / sig) ** 2) / (sig * np.sqrt(2 * np.pi))
    return out, f_bra


def miri_integrals(sptemp_path):
    """Compute I62..I127, IW3 (PAH-only), IW3_tot (with continuum), and 6.85/7.25 um aliphatic bends on sptemp.tsv.
    Surface brightness I_nu (MJy/sr) is integrated as int (I_nu / lam^2) d lam, matching f_lambda = I_nu / lam^2."""
    rows = []
    for raw in open(sptemp_path):
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith(("recno", "um", "---")):
            continue
        p = s.split()
        if len(p) == 7 and p[0].isdigit():
            rows.append([float(x) for x in p[1:]])
    d = np.array(rows)
    d = d[(d[:, 0] >= 5.0) & (d[:, 0] <= 20.5)]
    # sptemp column order: lambda, HII, APDR, DF3, DF2, DF1
    col_order = ["HII", "APDR", "DF3", "DF2", "DF1"]
    wav = d[:, 0]
    out = {}
    for i, t in enumerate(col_order):
        # 4x block average + 11-px median filter, exactly as slice/measure.py
        n4 = (len(wav) // 4) * 4
        w4 = wav[:n4].reshape(-1, 4).mean(1)
        f4 = median_filter(d[:n4, i + 1].reshape(-1, 4).mean(1), 11, mode="nearest")
        xa = np.array([0.5 * (a + b) for a, b in MS.MIRA])
        ya = np.array([np.median(f4[(w4 >= a) & (w4 <= b)]) for a, b in MS.MIRA])
        cont = PchipInterpolator(xa, ya, extrapolate=True)(w4)
        res = f4 - cont
        d_t = {}
        for nm, (lo, hi) in MS.MIRW.items():
            k = (w4 >= lo) & (w4 <= hi)
            d_t[f"I{nm}"] = float(np.trapezoid(res[k] / w4[k] ** 2, w4[k]))
        kw3 = (w4 >= MS.W3[0]) & (w4 <= MS.W3[1])
        d_t["IW3"] = float(np.trapezoid(np.maximum(res[kw3], 0.0) / w4[kw3] ** 2, w4[kw3]))      # PAH-only (matches synthetic IW3)
        d_t["IW3_tot"] = float(np.trapezoid(f4[kw3] / w4[kw3] ** 2, w4[kw3]))                     # total sky W3 (PAH + dust continuum)
        # Narrow aliphatic C-H bends at 6.855 um (CH2+CH3) and 7.243 um (CH3 umbrella) on unbinned gas-masked sptemp:
        # mask narrow lines HI 6-12 6.772, H2 0-0 S(5) 6.9095, [Ar II] 6.9853, [Na III] 7.3177
        ku = (wav >= 6.72) & (wav <= 7.36)
        wu, fu = wav[ku], d[ku, i + 1]
        gm = np.zeros(wu.size, bool)
        for lc, hw in ((6.7720, 0.007), (6.9095, 0.010), (6.9853, 0.012), (7.3177, 0.008)):
            gm |= np.abs(wu - lc) <= hw
        fi = np.interp(wu, wu[~gm], fu[~gm])
        # Local linear shoulders tightly bracketing each narrow bend on top of the 6.2/7.7 wing:
        for nm, a1, a2, bw in (("I685", (6.785, 6.810), (6.890, 6.900), (6.815, 6.890)),
                               ("I725", (7.185, 7.210), (7.285, 7.305), (7.215, 7.280))):
            x1, x2 = 0.5 * sum(a1), 0.5 * sum(a2)
            y1 = float(np.median(fi[(wu >= a1[0]) & (wu <= a1[1])]))
            y2 = float(np.median(fi[(wu >= a2[0]) & (wu <= a2[1])]))
            kb = (wu >= bw[0]) & (wu <= bw[1])
            cb = y1 + (y2 - y1) * (wu[kb] - x1) / (x2 - x1)
            d_t[nm] = float(np.trapezoid(np.maximum(fi[kb] - cb, 0.0) / wu[kb] ** 2, wu[kb]))
        out[t] = d_t
    return out


def fit_nirspec_subbands(wav, fl, el, tmpl_nir):
    """Decompose the R = 2700 continuum- and 3.3-wing-subtracted 3.35-3.62 um excess into the 5 classical sub-bands:
    3.403 (CH3/CH2 asym), 3.425 (hot-band / CH), 3.465 (CH3 sym / plateau), 3.516 (CH2 sym), 3.561 um (CH2/tert-CH)
    plus a broad 3.45 um plateau component."""
    # Run Slin on FINE to get continuum- and 3.3-wing-subtracted residual r_al and raw residual r_raw
    M = MS.MODES["nirspec"]
    y = np.interp(M["lam"], wav, fl)
    sig = np.interp(M["lam"], wav, el)
    o, r_raw = MS.measure(M, y, sig, tmpl_nir)
    r_al = r_raw - o["Slin_33"] * tmpl_nir
    k = (MS.FINE >= 3.35) & (MS.FINE <= 3.62)
    L, Y = MS.FINE[k], r_al[k]
    centres = [3.403, 3.428, 3.465, 3.516, 3.561]
    fwhms = [0.018, 0.018, 0.026, 0.026, 0.026]

    def mod(p):
        # 5 narrow Gaussians + optional broad plateau (3.46 um, FWHM 0.11 um)
        out = p[5] * MS.gauss(L, 3.460, 0.110, 0.0012)
        for j in range(5):
            out = out + p[j] * MS.gauss(L, centres[j] + p[6 + j], fwhms[j], 0.0012)
        return out

    pk = max(Y.max(), 1e-6)
    p0 = [pk * 0.01] * 6 + [0.0] * 5
    lo = [0.0] * 6 + [-0.005] * 5
    hi = [np.inf] * 6 + [0.005] * 5
    res = least_squares(lambda p: mod(p) - Y, p0, bounds=(lo, hi), max_nfev=4000)
    amps = res.x[:5]
    plat = float(res.x[5])
    tot_narrow = float(amps.sum())
    # Conversion factor from int (MJy/sr / um^2) d um to mW / m^2 / sr:
    # 1 MJy = 1e-20 W m^-2 Hz^-1; d nu = (c / lam^2) d lam = (2.99792458e14 / lam_um^2) d lam_um
    # -> int I_nu d nu = 2.99792458e-6 W m^-2 sr^-1 * int (I_nu_MJy / lam_um^2) d lam_um = 2.99792458e-3 mW m^-2 sr^-1 * wint!
    CONV = 2.99792458e-3
    names = ["3.40", "3.43", "3.46", "3.51", "3.56"]
    return dict(
        subbands_mWm2sr={names[j]: float(amps[j] * CONV) for j in range(5)},
        plateau_mWm2sr=float(plat * CONV),
        I33_Slin_mWm2sr=float(o["Slin_33"] * CONV),
        I34_Slin_mWm2sr=float(o["Slin_34"] * CONV),
        red_share_narrow=float((amps[3] + amps[4]) / tot_narrow) if tot_narrow > 0 else np.nan,
        red_share_with_plat=float((amps[3] + amps[4] + 0.35 * plat) / (tot_narrow + plat)) if (tot_narrow + plat) > 0 else np.nan,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("template_json")
    ap.add_argument("out_dir")
    ap.add_argument("--pdrs4all", default="/var/tmp/jjlee-pah/data/pdrs4all")
    ap.add_argument("--nmc", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    MS.setup(["single", "dither", "nirspec"])
    tj = json.load(open(a.template_json))
    tmpl = {m: np.array(tj[m]) for m in ("single", "dither", "nirspec")}

    tcomb = read_tcomb(os.path.join(a.pdrs4all, "J_A+A_685_A74/t-comb.tsv"))
    gas, pah_pub = read_tableb1(os.path.join(a.pdrs4all, "J_A+A_685_A74/tableb1.tsv"))
    miri = miri_integrals(os.path.join(a.pdrs4all, "J_A+A_685_A75/sptemp.tsv"))

    rows = []
    sub_report = {}
    spectra_dump = {"fine_um": MS.FINE.tolist(), "regions": {}}

    for idx_t, reg in enumerate(REGIONS):
        wav, fnu_raw, enu_raw = tcomb[reg]
        fnu_cln, enu_cln, n_masked = clean_nirspec(wav, fnu_raw, enu_raw, gas[reg])

        # Surface brightness per unit wavelength (up to c): f_lam = I_nu / lam^2
        fl_raw_w = fnu_raw / wav ** 2
        fl_cln_w = fnu_cln / wav ** 2
        el_cln_w = enu_cln / wav ** 2

        fl_fine_cln = np.interp(MS.FINE, wav, fl_cln_w)
        fl_fine_raw = np.interp(MS.FINE, wav, fl_raw_w)
        fl_fine_bra, f_bra = subtract_caseb_from_bra(MS.FINE, fl_fine_raw)

        sub_fit = fit_nirspec_subbands(wav, fl_cln_w, el_cln_w, tmpl["nirspec"])
        # Summarise Peeters+ 2024 published PAHG & PAHFIT ratios
        pp = pah_pub[reg]
        g_keys = ["PAHG 3.40", "PAHG 3.42", "PAHG 3.46", "PAHG 3.51", "PAHG 3.56"]
        f_keys = ["PAHFIT 3.39", "PAHFIT 3.40", "PAHFIT 3.42", "PAHFIT 3.46", "PAHFIT 3.51", "PAHFIT 3.56"]
        g_sum = sum(pp[k]["flux_mWm2sr"] for k in g_keys if k in pp)
        f_sum = sum(pp[k]["flux_mWm2sr"] for k in f_keys if k in pp)
        g_red = sum(pp[k]["flux_mWm2sr"] for k in ("PAHG 3.51", "PAHG 3.56") if k in pp)
        f_red = sum(pp[k]["flux_mWm2sr"] for k in ("PAHFIT 3.51", "PAHFIT 3.56") if k in pp)
        sub_report[reg] = dict(
            n_pixels_masked=n_masked,
            bra_flux_mWm2sr=float(f_bra * 2.99792458e-3),
            miri_mWm2sr={k: float(v * 2.99792458e-3) for k, v in miri[reg].items()},
            miri_ratios=dict(
                I685_I112=miri[reg]["I685"] / miri[reg]["I112"],
                I725_I112=miri[reg]["I725"] / miri[reg]["I112"],
                I725_I685=miri[reg]["I725"] / miri[reg]["I685"] if miri[reg]["I685"] > 0 else np.nan,
                IW3_pah_frac=miri[reg]["IW3"] / miri[reg]["IW3_tot"],
            ),
            our_r2700_subbands=sub_fit,
            peeters2024=dict(
                raw=pp,
                PAHG_34_over_33=(g_sum + pp.get("PAHG plateau", {}).get("flux_mWm2sr", 0.0)) / pp["PAHG 3.29"]["flux_mWm2sr"] if "PAHG 3.29" in pp else np.nan,
                PAHG_narrow_34_over_33=g_sum / pp["PAHG 3.29"]["flux_mWm2sr"] if "PAHG 3.29" in pp else np.nan,
                PAHG_red_share=g_red / g_sum if g_sum > 0 else np.nan,
                PAHFIT_34_over_33=f_sum / pp["PAHFIT 3.29"]["flux_mWm2sr"] if "PAHFIT 3.29" in pp else np.nan,
                PAHFIT_red_share=f_red / f_sum if f_sum > 0 else np.nan,
            ),
        )

        # Save sampled spectra for Phase 5 plotting
        M_s = MS.MODES["single"]
        M_n = MS.MODES["nirspec"]
        spectra_dump["regions"][reg] = dict(
            nirspec_lam=M_n["lam"].tolist(),
            nirspec_clean=(M_n["K"] @ fl_fine_cln).tolist(),
            nirspec_raw=np.interp(M_n["lam"], wav, fl_raw_w).tolist(),
            single_lam=M_s["lam"].tolist(),
            single_clean=(M_s["K"] @ fl_fine_cln).tolist(),
            single_raw=(M_s["K"] @ fl_fine_raw).tolist(),
            single_bra=(M_s["K"] @ fl_fine_bra).tolist(),
        )

        # 1. Line-cleaned measurements across modes (nirspec, single, dither) and S/N tiers (0=native/clean, 30, 80, 200)
        for m in ("nirspec", "single", "dither"):
            M = MS.MODES[m]
            if m == "nirspec":
                y0 = np.interp(M["lam"], wav, fl_cln_w)
                sig_nat = np.interp(M["lam"], wav, el_cln_w)
            else:
                y0 = M["K"] @ fl_fine_cln
                sig_nat = None
            pk = y0[(M["lam"] > 3.25) & (M["lam"] < 3.32)].max()

            # Native / noise-free + MC draws
            snr_list = [0.0, 30.0, 80.0, 200.0] + ([-1.0] if m == "nirspec" else [])  # snr=-1: native JWST error bars
            for snr in snr_list:
                n_draws = (a.nmc + 1) if snr != 0.0 else 1
                for kmc in range(n_draws):
                    rng = np.random.default_rng([a.seed, idx_t, ["nirspec", "single", "dither"].index(m), int(snr) + 10, kmc])
                    if snr == 0.0:
                        sig = sig_nat if sig_nat is not None else np.full(y0.size, pk * 1e-4)
                        y = y0
                    elif snr == -1.0:
                        sig = sig_nat
                        y = y0 + (rng.standard_normal(y0.size) * sig if kmc > 0 else 0.0)
                    else:
                        s_val = pk / snr * M["nfac"]
                        sig = np.full(y0.size, s_val)
                        y = y0 + (rng.standard_normal(y0.size) * s_val if kmc > 0 else 0.0)
                    o, _ = MS.measure(M, y, sig, tmpl[m])
                    # Perturb MIRI by 1% on MC draws > 0 (as slice/measure.py)
                    mo = dict(miri[reg])
                    if kmc > 0:
                        rm = np.random.default_rng([a.seed + 77, idx_t, kmc])
                        for mk in list(mo):
                            mo[mk] = float(mo[mk] * (1.0 + 0.01 * rm.standard_normal()))
                    rows.append(dict(template=reg, line_mode="clean", mode=m, snr=snr, mc=kmc, **o, **mo))

        # 2. SPHEREx single-pointing gas-line contamination tests: raw (unmasked) vs Br-alpha Case B subtracted
        M = MS.MODES["single"]
        for lmode, fl_f in (("raw", fl_fine_raw), ("bra_sub", fl_fine_bra)):
            y0 = M["K"] @ fl_f
            pk = y0[(M["lam"] > 3.25) & (M["lam"] < 3.32)].max()
            for snr in (0.0, 80.0, 200.0):
                n_draws = (a.nmc + 1) if snr > 0 else 1
                for kmc in range(n_draws):
                    rng = np.random.default_rng([a.seed + 500, idx_t, 0 if lmode == "raw" else 1, int(snr), kmc])
                    s_val = pk / snr * M["nfac"] if snr > 0 else pk * 1e-4
                    y = y0 + (rng.standard_normal(y0.size) * s_val if (snr > 0 and kmc > 0) else 0.0)
                    o, _ = MS.measure(M, y, np.full(y0.size, s_val), tmpl["single"])
                    rows.append(dict(template=reg, line_mode=lmode, mode="single", snr=snr, mc=kmc, **o, **miri[reg]))

    cols = list(rows[0].keys())
    out_csv = os.path.join(a.out_dir, "feat_orion_spherex.csv")
    with open(out_csv, "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.6g}" if isinstance(r[k], (float, np.floating)) else r[k]) for k in cols})
    json.dump(sub_report, open(os.path.join(a.out_dir, "orion_subbands_miri.json"), "w"), indent=2)
    json.dump(spectra_dump, open(os.path.join(a.out_dir, "orion_spectra_sampled.json"), "w"))
    print(f"Wrote {len(rows)} rows to {out_csv}", flush=True)
    for reg in REGIONS:
        r_nir = [x for x in rows if x["template"] == reg and x["line_mode"] == "clean" and x["mode"] == "nirspec" and x["snr"] == 0.0][0]
        r_sph = [x for x in rows if x["template"] == reg and x["line_mode"] == "clean" and x["mode"] == "single" and x["snr"] == 0.0][0]
        r_raw = [x for x in rows if x["template"] == reg and x["line_mode"] == "raw" and x["mode"] == "single" and x["snr"] == 0.0][0]
        r_bra = [x for x in rows if x["template"] == reg and x["line_mode"] == "bra_sub" and x["mode"] == "single" and x["snr"] == 0.0][0]
        sr = sub_report[reg]
        print(f"  {reg:4s} | NIRSpec(clean): rl={r_nir['Slin_34']/r_nir['Slin_33']:+.3f} rf={r_nir['Sfit_34']/r_nir['Sfit_33']:.3f} "
              f"W351={r_nir['W351']:.3f} A34={r_nir['A34']:.3f} lam34={r_nir['lam34']:.4f} c33={r_nir['c33']:.4f} | "
              f"SPHEREx(clean): rl={r_sph['Slin_34']/r_sph['Slin_33']:+.3f} W351={r_sph['W351']:.3f} A34={r_sph['A34']:.3f} lam34={r_sph['lam34']:.4f} | "
              f"SPHEREx(raw/bra): rl={r_raw['Slin_34']/r_raw['Slin_33']:+.3f}/{r_bra['Slin_34']/r_bra['Slin_33']:+.3f} | "
              f"MIRI 7.25/6.85={sr['miri_ratios']['I725_I685']:.3f}", flush=True)


if __name__ == "__main__":
    main()
