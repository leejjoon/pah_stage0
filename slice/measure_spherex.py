# SPHEREx 3.3 / 3.4-3.6 um measurement of the Phase 2 populations (SPHEREx Stage 1 Phase 3, SPHEREX_STAGE1_PLAN.md).
#   python slice/measure_spherex.py <pop h5> <out csv> [--variants tdep,hb343,...] [--snr 20,30,50,80,200]
#                                   [--modes single,dither,nirspec] [--nreal 1] [--template <json>] [--jobs 48] [--seed 0]
# Instrument (SPHEREx: Crill et al. 2020; Bock et al. 2025; Hui et al. 2026, arXiv 2602.09139): the 3-4 um range lies in
#   Band 4, 2.42-3.82 um at R = 35 (not "Band 3 at R = 41" as the plan has it), and Band 5, 3.82-4.42 um at R = 110;
#   each band has 17 channels (log-spaced centres). Each sample is the spectrum (F_lambda) convolved with a Gaussian of
#   FWHM lambda / R.
#   single   the 17 + 17 channel centres (one pointing)
#   dither   4x as many samples at the same R (Deep Fields: many pointings put the LVF at intermediate wavelengths);
#            per-sample noise x 2 (S/N per channel-equivalent fixed)
#   nirspec  R = 2700, Nyquist sampled (lambda / 5400), 2.87-4.20 um (G395H), the plan's ceiling; S/N per pixel
# Scene: population spectrum (eV per cm^-1 per photon -> F_lambda) + continuum (from the labels: cont_type orion = 10^4 K
#   stellar Rayleigh-Jeans + 800 K modified blackbody (beta 1) with stellar share cont_par at 3.29 um; pl = power law
#   lambda^(-4 + 6 par); mbb = modified blackbody, T = 500 + 700 par), scaled to cont_level x the 3.3 um peak of the R = 35
#   spectrum at 3.29 um; a 3.05 um H2O ice screen exp(-tau phi), phi Gaussian of FWHM 0.30 um, tau = 0 for half of the
#   populations and U(0, 0.5) for the other half (seeded by pop). Noise: Gaussian, sigma = (peak of the sampled spectrum
#   at 3.25-3.32 um) / S/N, the same for every sample of the mode.
# Extractors:
#   Slin     PCHIP continuum through the means of the anchor windows 2.75-2.90, 3.08-3.15, 3.64-3.71, 3.78-3.95 um (the
#            nearest sample where a window holds none); residual r interpolated linearly onto a 0.5 nm grid. I33 = int r
#            over 3.20-3.36 um. The 3.29 um red wing is removed with the template T(lambda) = median over the
#            pure-aromatic training controls (noise-free, same mode, variant tdep) of r / I33 (Gate S2 calibration;
#            written to / read from --template): r_al = r - I33 T. Slin_34 = int r_al over 3.36-3.60; lam34 = its
#            flux-weighted centroid; A34 = int_{3.47}^{3.60} r_al / Slin_34. Raw versions (no wing removal): *_raw.
#   Sfit     least squares over 2.60-3.80 um (nirspec: 2.87-3.80): quadratic continuum x ice screen (tau free) + three
#            Gaussians: 3.29 um (centre free in 3.26-3.31, intrinsic FWHM 0.040 um), 3.40 um (fixed, FWHM 0.035) and
#            3.51 um (fixed, FWHM 0.050), each convolved with the instrument; amplitudes >= 0. Sfit_33, Sfit_34 = I340 +
#            I351, W351 = I351 / (I340 + I351), lam33.
# Output: one row per (pop, variant, mode, snr, realisation); snr 0 = noise-free. Column split: train / held (seeded
# permutation of the populations, last 30 % held out, as regress_v2).
# Version 2 (2026-12-14, coordinator review of e8295af; --v1 restores version 1 exactly):
#   order    Sfit first; Slin then works on y / exp(-tau_fit phi) (ice divided out; the 3.08-3.15 um anchor sits at
#            phi = 0.88), sigma scaled alike. The wing template is built through the same path.
#   anchors  each Slin anchor value is the mean of the samples in its window, or of the nfac^2 samples nearest the window
#            centre when the window holds fewer (dither: 4 samples at 2x noise = single's anchor noise).
#   Sfit     3.29 um band = Lorentzian (FWHM free in 0.015-0.080 um) convolved with the instrument Gaussian (Voigt);
#            centre free in 3.25-3.33 um. New column fw33 (Lorentzian FWHM). v2b (2026-12-14, default): the Voigt only
#            for NIRSpec; at R = 35 the Lorentzian width is unconstrained and the Voigt cost the CH2/CH3 AUC (ablation:
#            0.89 -> 0.78 at f 0.10, S/N 80), so R = 35 keeps v1's Gaussian (--voigt-r35 restores the first v2 run).
#            Ablation switches --no-ice, --no-anchors, --no-voigt.
#   clip     lam34 (+ _raw) clipped to [3.30, 3.65] um and A34 (+ _raw) to [-0.5, 1.5]: when Slin_34 ~ 0 (f_aliph ~ 0)
#            the moments are 0/0 (v1 had lam34 from -162 to +115 um). A moment that is undefined (Slin_34 = 0 exactly)
#            is set to the lower bound.
#   new      c33, w33: flux-weighted centroid and RMS width of the continuum-subtracted residual over 3.20-3.36 um.
#            Mid-IR columns, from the population spectrum alone (PAH emission only, no continuum, no noise, no
#            instrument; the same for every mode / S/N row of a population): I62, I77, I86, I112, I127 = integrals
#            over the Stage-0 windows (slice/measure.py WINDOWS) above a PCHIP local continuum through the Stage-0
#            anchors (LANCH); IW3 = integral over a top-hat 7.6-16.4 um (WISE W3 half-power range), no continuum
#            subtracted. Units of all integrals, here and Slin_33 / Slin_34: eV per absorbed photon (int F_lambda d lambda
#            of the scene = int of the cascade spectrum d wavenumber). On the sky W3 is continuum-dominated: IW3 here is
#            the PAH part only, so Mode 2 results are an optimistic bound.
import argparse, csv, json, os
from multiprocessing import Pool
import numpy as np
import h5py
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.special import voigt_profile

FINE = np.arange(2.45, 4.45, 0.0005)
B4, B5 = (2.42, 3.82, 35.0), (3.82, 4.42, 110.0)
ANCH = [(2.75, 2.90), (3.08, 3.15), (3.64, 3.71), (3.78, 3.95)]
W33, W34, WRED = (3.20, 3.36), (3.36, 3.60), (3.47, 3.60)
FIT = (2.60, 3.80)
G33, G340, G351 = (3.29, 0.040), (3.40, 0.035), (3.51, 0.050)
HC_K = 1.438776877
CLIP = {"lam34": (3.30, 3.65), "A34": (-0.5, 1.5)}
MIRW = {"62": (6.0, 6.6), "77": (7.0, 8.15), "86": (8.4, 8.9), "112": (10.9, 11.7), "127": (12.3, 13.1)}   # slice/measure.py
MIRA = [(5.45, 5.55), (5.88, 5.95), (9.55, 9.9), (9.9, 10.1), (14.6, 14.9), (15.0, 15.4), (18.5, 19.2), (19.2, 20.0)]
W3 = (7.6, 16.4)
V1 = False
OPT = dict(ice=True, anchors=True, voigt=True)                                   # v2 parts (ablation: --no-*)
VOIGT_R35 = False                                                                # v2: Voigt at R = 35 too (v2b: NIRSpec only)


def channels(lo, hi, R, n=17, sub=1):
    e = np.geomspace(lo, hi, n * sub + 1); c = np.sqrt(e[1:] * e[:-1]); return c, c / R


def sampling(mode):
    if mode == "nirspec":
        lam = [2.87]
        while lam[-1] < 4.20:
            lam.append(lam[-1] * (1 + 1 / 5400.0))
        lam = np.array(lam); return lam, lam / 2700.0, 1.0
    sub = 4 if mode == "dither" else 1
    c4, f4 = channels(*B4, sub=sub); c5, f5 = channels(*B5, sub=sub)
    return np.concatenate([c4, c5]), np.concatenate([f4, f5]), np.sqrt(sub)


def kernel(lam, fwhm):
    s = fwhm / 2.3548
    K = np.exp(-0.5 * ((FINE[None, :] - lam[:, None]) / s[:, None]) ** 2); return K / K.sum(1, keepdims=True)


MODES = {}


def setup(modes):
    for m in modes:
        lam, fw, nf = sampling(m); MODES[m] = dict(lam=lam, fwhm=fw, K=kernel(lam, fw), nfac=nf)
    lam35, fw35 = np.array([3.29]), np.array([3.29 / 35.0]); MODES["_ref"] = dict(K=kernel(lam35, fw35))


def to_flambda(grid, spec):
    lam_g = 1e4 / grid[::-1]; fl = spec[::-1] * grid[::-1] ** 2 / 1e4               # per cm^-1 -> per um
    return np.interp(FINE, lam_g, fl)


def bb(lam, T):
    return lam ** -5 / np.expm1(HC_K * 1e4 / (lam * T))


def continuum(lab):
    t, p = lab["cont_type"], float(lab["cont_par"])
    if t == "orion":
        st = FINE ** -4; hd = bb(FINE, 800.0) / FINE                                   # RJ stellar; MBB beta 1 (x nu)
        st /= np.interp(3.29, FINE, st); hd /= np.interp(3.29, FINE, hd); return p * st + (1 - p) * hd
    if t == "pl":
        c = FINE ** (-4 + 6 * p)
    else:
        c = bb(FINE, 500 + 700 * p) / FINE
    return c / np.interp(3.29, FINE, c)


def ice_phi(lam):
    return np.exp(-0.5 * ((lam - 3.05) / (0.30 / 2.3548)) ** 2)


def gauss(lam, mu, fwhm, fw_inst):
    s = np.sqrt((fwhm / 2.3548) ** 2 + (fw_inst / 2.3548) ** 2); return np.exp(-0.5 * ((lam - mu) / s) ** 2) / (s * np.sqrt(2 * np.pi))


def wint(f, w):
    k = (FINE >= w[0]) & (FINE <= w[1]); return float(np.trapezoid(f[k], FINE[k]))


def slin(lam, y, tmpl, nmin=1):
    xs, ys = [], []
    for lo, hi in ANCH:
        k = (lam >= lo) & (lam <= hi)
        nm = nmin if (not V1 and OPT["anchors"]) else 1
        if k.sum() < nm:
            k = np.zeros(lam.size, bool); k[np.argsort(np.abs(lam - 0.5 * (lo + hi)))[:nm]] = True
        xs.append(lam[k].mean()); ys.append(y[k].mean())
    cont = PchipInterpolator(xs, ys, extrapolate=True)(lam)
    r = np.interp(FINE, lam, y - cont)
    I33 = wint(r, W33); out = dict(Slin_33=I33)
    if not V1:
        k3 = (FINE >= W33[0]) & (FINE <= W33[1]); w = r[k3]; S = w.sum()
        out["c33"] = float((FINE[k3] * w).sum() / S) if S > 0 else np.nan
        out["w33"] = float(np.sqrt(max(((FINE[k3] - out["c33"]) ** 2 * w).sum() / S, 0))) if S > 0 else np.nan
    for tag, rr in (("_raw", r), ("", r - I33 * tmpl if tmpl is not None else None)):
        if rr is None:
            continue
        S = wint(rr, W34); k = (FINE >= W34[0]) & (FINE <= W34[1])
        out[f"Slin_34{tag}"] = S
        out[f"lam34{tag}"] = float(np.trapezoid(FINE[k] * rr[k], FINE[k]) / S) if abs(S) > 0 else np.nan
        out[f"A34{tag}"] = wint(rr, WRED) / S if abs(S) > 0 else np.nan
        if not V1:
            for c, (a, b) in CLIP.items():
                out[f"{c}{tag}"] = float(np.clip(out[f"{c}{tag}"], a, b)) if np.isfinite(out[f"{c}{tag}"]) else a
    return out, r


def sfit(lam, y, fw, sig, voigt=None):
    k = (lam >= FIT[0]) & (lam <= FIT[1]); L, Y, F, sig = lam[k], y[k], fw[k], sig[k]; x = L - 3.3
    vo = (not V1) and OPT["voigt"] and (voigt if voigt is not None else True)

    def model(p):
        c0, c1, c2, tau, a33, l33, a340, a351 = p[:8]
        b33 = voigt_profile(L - l33, F / 2.3548, p[8] / 2) if vo else gauss(L, l33, G33[1], F)
        lines = a33 * b33 + a340 * gauss(L, G340[0], G340[1], F) + a351 * gauss(L, G351[0], G351[1], F)
        return (c0 + c1 * x + c2 * x ** 2 + lines) * np.exp(-tau * ice_phi(L))
    pk = max(Y[(L > 3.25) & (L < 3.32)].max() if ((L > 3.25) & (L < 3.32)).any() else Y.max(), 1e-30)
    c0 = np.median(Y[(L < 2.9) | (L > 3.65)]) if ((L < 2.9) | (L > 3.65)).any() else 0.0
    p0 = [c0, 0, 0, 0.05, (pk - c0) * 0.1, 3.29, (pk - c0) * 0.02, (pk - c0) * 0.02]
    lo = [-np.inf, -np.inf, -np.inf, 0, 0, 3.26, 0, 0]; hi = [np.inf, np.inf, np.inf, 2, np.inf, 3.31, np.inf, np.inf]
    if not V1:
        lo[5], hi[5] = 3.25, 3.33
        if vo:
            p0 += [0.035]; lo += [0.015]; hi += [0.080]
    p0 = np.clip(p0, np.array(lo) + 1e-12, np.array(hi) - 1e-12)
    r = least_squares(lambda p: (model(p) - Y) / sig, p0, bounds=(lo, hi), x_scale="jac", max_nfev=4000)
    c0, c1, c2, tau, a33, l33, a340, a351 = r.x[:8]
    o = dict(Sfit_33=a33, Sfit_34=a340 + a351, W351=a351 / (a340 + a351) if a340 + a351 > 0 else np.nan, lam33=l33,
             tau_fit=tau, chi2r=float((r.fun ** 2).sum() / max(k.sum() - len(r.x), 1)))
    if not V1:
        o["fw33"] = float(r.x[8]) if vo else np.nan
    return o


def measure(M, y, sig, tmpl):
    """Sfit, then (v2) Slin on the ice-corrected samples."""
    o = sfit(M["lam"], y, M["fwhm"], sig, voigt=VOIGT_R35 or bool(M["fwhm"].max() < 0.01))   # NIRSpec: FWHM ~1 nm
    if not V1 and OPT["ice"]:
        y = y / np.exp(-o["tau_fit"] * ice_phi(M["lam"]))
    s, r = slin(M["lam"], y, tmpl, int(round(M["nfac"] ** 2)))
    o.update(s); return o, r


def mir(grid, spec):
    """Mid-IR band integrals of the population spectrum (eV per absorbed photon)."""
    lam = 1e4 / grid[::-1]; f = spec[::-1].astype(float); nu = grid[::-1]
    x = np.array([0.5 * (a + b) for a, b in MIRA]); y = np.array([np.median(f[(lam >= a) & (lam <= b)]) for a, b in MIRA])
    c = PchipInterpolator(x, y, extrapolate=True)(lam); out = {}
    for n, (a, b) in MIRW.items():
        k = (lam >= a) & (lam <= b); out[f"I{n}"] = float(-np.trapezoid((f - c)[k], nu[k]))
    k = (lam >= W3[0]) & (lam <= W3[1]); out["IW3"] = float(-np.trapezoid(f[k], nu[k]))
    return out


TEMPL = {}


def job(args):
    pid, specs, lab, snrs, modes, nreal, seed, grid = args
    rows = []; rng0 = np.random.default_rng([seed, pid])
    tau = 0.0 if rng0.random() < 0.5 else 0.5 * rng0.random()
    for v, spec in specs.items():
        fl = to_flambda(grid, spec); mo = {} if V1 else mir(grid, spec)
        pk35 = float((MODES["_ref"]["K"] @ fl)[0])
        cont = continuum(lab) * float(lab["cont_level"]) * pk35
        scene = (fl + cont) * np.exp(-tau * ice_phi(FINE))
        for m in modes:
            M = MODES[m]; y0 = M["K"] @ scene
            pk = y0[(M["lam"] > 3.25) & (M["lam"] < 3.32)].max()
            for snr in snrs:
                for kr in range(nreal if snr else 1):
                    sig = pk / snr * M["nfac"] if snr else pk * 1e-4
                    y = y0 + (np.random.default_rng([seed, pid, kr, int(snr), modes.index(m), list(specs).index(v)]).standard_normal(y0.size) * sig if snr else 0)
                    if V1:
                        o, _ = slin(M["lam"], y, TEMPL.get(m))
                        o.update(sfit(M["lam"], y, M["fwhm"], np.full(y.size, sig)))
                    else:
                        o, _ = measure(M, y, np.full(y.size, sig), TEMPL.get(m))
                    rows.append(dict(pop=pid, variant=v, mode=m, snr=snr, real=kr, tau_ice=tau, **o, **mo))
    return rows


def template(h, labels, train, modes, grid):
    """Median r / I33 of the noise-free pure-aromatic training controls (variant tdep), per mode."""
    ctrl = [i for i in train if float(labels[i].get("f_aliph_target", 1)) == 0.0]
    out = {}
    for m in modes:
        M = MODES[m]; acc = []
        for i in ctrl:
            fl = to_flambda(grid, h["tdep"][i]); pk35 = float((MODES["_ref"]["K"] @ fl)[0])
            scene = fl + continuum(labels[i]) * float(labels[i]["cont_level"]) * pk35
            y = M["K"] @ scene
            o, r = slin(M["lam"], y, None) if V1 else measure(M, y, np.full(y.size, y.max() * 1e-4), None)
            acc.append(r / o["Slin_33"])
        t = np.median(np.array(acc), 0); k = (FINE >= W34[0]) & (FINE <= W34[1]); t[~k] = 0.0
        out[m] = t
    print(f"template from {len(ctrl)} training controls: " + ", ".join(f"{m}: int over 3.36-3.60 = {wint(out[m], W34):.4f} I33" for m in modes), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pop"); ap.add_argument("out"); ap.add_argument("--variants", default="tdep")
    ap.add_argument("--snr", default="0,20,30,50,80,200"); ap.add_argument("--modes", default="single,dither,nirspec")
    ap.add_argument("--nreal", type=int, default=1); ap.add_argument("--template"); ap.add_argument("--jobs", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--pick", default="all")
    ap.add_argument("--v1", action="store_true", help="version 1 extractors (e8295af)")
    ap.add_argument("--voigt-r35", action="store_true", help="v2 as first run: Voigt 3.29 um at R = 35 too (v2b default: NIRSpec only)")
    for k in OPT:
        ap.add_argument(f"--no-{k}", action="store_true", help=f"v2 without its {k} change (ablation)")
    a = ap.parse_args()
    global V1
    V1 = a.v1
    global VOIGT_R35
    VOIGT_R35 = a.voigt_r35
    for k in OPT:
        OPT[k] = not getattr(a, f"no_{k}")
    modes = a.modes.split(","); setup(modes)
    labels = list(csv.DictReader(open(a.pop.replace(".h5", "_labels.csv"))))
    h = h5py.File(a.pop, "r"); grid = h["grid"][:]; n = h["tdep"].shape[0]
    perm = np.random.default_rng(0).permutation(n); ntr = int(round(0.7 * n)); train = sorted(perm[:ntr].tolist()); split = np.full(n, "held", object); split[train] = "train"
    if a.template and os.path.exists(a.template):
        T = json.load(open(a.template)); TEMPL.update({m: np.array(T[m]) for m in modes})
        print(f"template read from {a.template}", flush=True)
    else:
        TEMPL.update(template(h, labels, train, modes, grid))
        if a.template:
            json.dump({m: TEMPL[m].tolist() for m in modes}, open(a.template, "w"))
    vs = a.variants.split(","); snrs = [float(x) for x in a.snr.split(",")]
    pids = list(range(n)) if a.pick == "all" else None
    if a.pick.startswith("first"):
        pids = list(range(int(a.pick[5:])))
    pids = pids if pids is not None else ([i for i in range(n) if float(labels[i]["f_aliph_target"]) == 0.0] if a.pick == "ctrl" else [i for i in range(n) if split[i] == "held"])
    _unused = range(n) if a.pick == "all" else ([i for i in range(n) if float(labels[i]["f_aliph_target"]) == 0.0] if a.pick == "ctrl" else
                                             [i for i in range(n) if split[i] == "held"])
    tasks = ((i, {v: h[v][i] for v in vs}, labels[i], snrs, modes, a.nreal, a.seed, grid) for i in pids)
    rows = []
    with Pool(a.jobs) as p:
        for k, r in enumerate(p.imap(job, tasks, chunksize=4)):
            rows.extend(r)
            if (k + 1) % 500 == 0:
                print(f"  {k + 1} populations", flush=True)
    for r in rows:
        r["split"] = split[r["pop"]]
    cols = list(rows[0])
    with open(a.out, "w", newline="") as fo:
        w = csv.DictWriter(fo, cols); w.writeheader()
        w.writerows({c: (r[c] if isinstance(r[c], str) else f"{r[c]:.6g}") for c in cols} for r in rows)
    print(f"{len(rows)} rows -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
