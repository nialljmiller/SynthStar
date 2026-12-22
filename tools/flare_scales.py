#!/usr/bin/env python3
"""Where the flare library's rate edges and widths come from, on the code's energy scale (tools/flare_library.py).

    python tools/flare_scales.py

The code's flare energy is the flat-patch one, E = pi R^2 sigma int X T^4 dt (synthstar/flares.py). Papers give energies
in other ways; for the same flare light their energy is r x E_code, with r computed here for the code's own flare
(Tovar Mendoza shape, temperature falling linearly with light from T_peak to T_end 8000 K) at T_peak 10,426 K, the
median peak temperature of a 1e33 erg code flare (14,000 K x 0.1^0.128). Bands are top-hat boxes (an approximation):
g' (Evryscope) 4000-5500 A, Kepler 4200-9000 A, TESS 6000-10000 A, NGTS 5200-8900 A. Methods:
- isotropic, in band: 4 pi d^2 x band flux (Medina et al. 2020); Howard et al. 2019 divide that by 0.19 (g', 9000 K);
- area (Shibayama et al. 2013): the band light read as a T_ass blackbody patch, E = sigma T_ass^4 int A dt (Jackman et
  al. 2021 and Guenther et al. 2020 at 9000 K; Shibayama 2013, Maehara et al. 2015, Okamoto et al. 2021 at 10,000 K).
r falls as T_peak rises with energy (Howard r = 3.7 at a 1e34 erg code flare), so power laws in published energy are
slightly shallower in code energy (alpha - 1 and width slopes about 15% smaller); not applied.

Rate edges: a published cumulative rate R(>E0) with slope alpha (dN/dE ~ E^-alpha) is R(>E0) (r x 1e33 / E0)^(1 - alpha)
above a code energy of 1e33 erg.
Widths: Howard et al. 2019 Table 1 (VizieR J/ApJ/881/9, data/howard2019_table1.tsv; 575 Evryscope flares; FWHM = 2 min
plus the time between the first and last 2-min points at or above half maximum, so 2.0 min is a floor: values there
are treated as 'at most 2 min', a censored (Tobit) fit), log FWHM = a_type + b (log E_code - 33) + N(0, s), E_code =
E_Howard / r_Howard. Sun-like stars: Maehara et al. 2015 eq. 7, e-folding decay time ~ E^0.39, 4.7 min at 1e33 erg
(their Fig. 6 as digitised 2026-12-22, not re-checked; the paper prints no intercept), turned into a FWHM with the
code's template (decay to 1/e of peak = 1.067 FWHM).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from synthstar import flares as F  # noqa: E402
from synthstar.transients import SIGMA_SB, planck  # noqa: E402

LAM = np.arange(1000.0, 60000.0, 5.0)
BANDS = {"g'": (4000, 5500), "Kepler": (4200, 9000), "TESS": (6000, 10000), "NGTS": (5200, 8900)}
T_REF = 14000.0 * 0.1 ** 0.128  # K: median peak temperature of a 1e33 erg code flare


def band(t, b):
    sel = (LAM >= BANDS[b][0]) & (LAM <= BANDS[b][1])
    return np.trapezoid(np.pi * planck(LAM[sel], t), LAM[sel])


def ratios(tp=T_REF, te=8000.0):
    """E_source / E_code for the same light, per energy method."""
    s, x = F._S[::25], F._X[::25]
    temp = F.temperature(s, tp, te)
    e_code = np.trapezoid(s * SIGMA_SB * temp ** 4, x)
    light = {b: np.trapezoid(s * np.array([band(t, b) for t in temp]), x) for b in BANDS}
    area = lambda b, ta: SIGMA_SB * ta ** 4 * light[b] / band(ta, b) / e_code
    return {"Howard 2019": 4 * light["g'"] / 0.19 / e_code, "Medina 2020": 4 * light["TESS"] / e_code,
            "Jackman 2021": area("NGTS", 9000.0), "Guenther 2020": area("TESS", 9000.0),
            "Shibayama 2013": area("Kepler", 10000.0)}


def tobit_shared(x, y, cens, grp, ngrp):
    def nll(p):
        mu = p[:ngrp][grp] + p[ngrp] * x
        s = np.exp(p[ngrp + 1])
        return -(norm.logpdf(y[~cens], mu[~cens], s).sum() + norm.logcdf((y[cens] - mu[cens]) / s).sum())
    p0 = minimize(nll, [0.5] * ngrp + [0.15, np.log(0.33)], method="Nelder-Mead",
                  options=dict(maxiter=40000, xatol=1e-7, fatol=1e-9)).x
    h, n = 1e-4, len(p0)
    hess = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            def f(di, dj):
                p = p0.copy(); p[i] += di; p[j] += dj
                return nll(p)
            hess[i, j] = (f(h, h) - f(h, -h) - f(-h, h) + f(-h, -h)) / (4 * h * h)
    return p0, np.sqrt(np.diag(np.linalg.inv(hess)))


def howard_widths(r_howard):
    rows = [l.rstrip("\n").split("\t") for l in open(ROOT / "data/howard2019_table1.tsv")
            if not l.startswith("#") and l.strip()]
    hdr, data = rows[0], rows[3:]
    ie, i_f, it = hdr.index("logE"), hdr.index("FWHM"), hdr.index("SpT")
    e, w, spt = (np.array([float(r[ie]) for r in data]), np.array([float(r[i_f]) for r in data]),
                 np.array([r[it].strip() for r in data]))
    types = (("K", np.char.startswith(spt, "K")), ("early_M", np.isin(spt, ["M0", "M1", "M2"])),
             ("mid_late_M", np.isin(spt, ["M3", "M4", "M5"])))
    x, y, cens = e - np.log10(r_howard) - 33.0, np.log10(w), w <= w.min() + 1e-9
    grp = np.zeros(len(e), int)
    for g, (_, sel) in enumerate(types):
        grp[sel] = g
    p, err = tobit_shared(x, y, cens, grp, len(types))
    print(f"\nHoward 2019 Table 1: {len(e)} flares, {cens.mean():.1%} at the 2.0 min floor; shared slope "
          f"{p[3]:.3f} +- {err[3]:.3f}, scatter {np.exp(p[4]):.3f} dex; FWHM at 1e33 erg code:")
    for g, (name, sel) in enumerate(types):
        pg, eg = tobit_shared(x[sel], y[sel], cens[sel], np.zeros(sel.sum(), int), 1)
        print(f"  {name:10s} n {sel.sum():3d}: {10 ** p[g]:.2f} +- {np.log(10) * 10 ** p[g] * err[g]:.2f} min; log E_code 5-95% "
              f"{np.percentile(x[sel] + 33, 5):.1f}-{np.percentile(x[sel] + 33, 95):.1f}; own slope {pg[1]:.3f} +- {eg[1]:.3f}")


if __name__ == "__main__":
    r = ratios()
    print(f"E_source / E_code for the same light, code flare with T_peak {T_REF:.0f} K:")
    for k, v in r.items():
        print(f"  {k:16s} {v:.3f}")
    print("\nrate edges, flares per day above 1e33 erg code:")
    for name, wait, acum in (("K5-K7", 0.5, -1.34), ("M0", 3.2, -0.96), ("M3", 12.0, -1.25), ("M4", 30.8, -0.97)):
        print(f"  Howard 2019 Table 3 active {name}: 1/{wait} d above 1e33 isotropic, cumulative slope {acum}: "
              f"{1 / wait * r['Howard 2019'] ** acum:.4g}")
    e_t = r["Medina 2020"] * 1e33
    print(f"  Medina 2020 active mid-M, ln R31.5 = -1.30 above 3.16e31 erg TESS, alpha 1.98: "
          f"{np.exp(-1.30) * (e_t / 10 ** 31.5) ** (1 - 1.98):.4g}")
    for name, yr, a in (("M0-M2", 1.6, 2.01), ("M3-M5", 0.5, 2.09), ("K2-K8", 2.2, 1.91)):
        rate = 1 / (yr * 365.25) * r["Jackman 2021"] ** (1 - a)
        print(f"  Jackman 2021 {name}: one per {yr} yr above 1e33, alpha {a}: {rate:.4g}")
    for lo_hi, rate in (("low", 5e-5), ("high", 1e-2)):
        print(f"  Shibayama 2013 Sun-like {lo_hi} {rate:g}, alpha 2.1: {rate * r['Shibayama 2013'] ** (1 - 2.1):.4g}")
    print(f"  largest energy: Guenther 2020 10^36.9 erg -> 10^{36.9 - np.log10(r['Guenther 2020']):.2f} erg code")
    howard_widths(r["Howard 2019"])
    t = np.linspace(0, 30, 3000001)
    decay = t[np.argmax(F.shape(t, 0.0, 1.0) < np.exp(-1))]
    tau = 4.7 * r["Shibayama 2013"] ** 0.39
    print(f"\nSun-like (Maehara 2015): decay to 1/e = {decay:.3f} FWHM; 4.7 min at 1e33 erg (Maehara's scale) = {tau:.2f} min "
          f"at 1e33 erg code; FWHM {tau / decay:.2f} min, slope 0.39")
