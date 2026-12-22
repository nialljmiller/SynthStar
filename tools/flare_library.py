#!/usr/bin/env python3
"""Design of the flare-star library (libin_flare_*): coverage of published flare behaviour, NOT population weights.

    python tools/flare_library.py            # writes data/library/flares_<date>.json and examples/stars/flares_<date>/*.toml

Each design point is one star over DAYS days: a host type, its temperature (radius and mass from Mamajek's dwarf
sequence, log g from them), a flare rate above 1e33 erg and a power-law index drawn log-uniformly / uniformly over the
published ranges of RANGES (widest published values, Niall 2026-12-15: loosest feature space) on the code's energy
scale, widths and temperatures from the published relations. The smallest energy is the host type's floor, raised
where needed so a star has at most MAX_EXPECTED flares in its span (file size). Each point's seed is the first with at
least one flare in the span (a template without a flare is a constant star). How common each kind of star is on the
sky is the image maker's choice.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATE = "20261222"
DAYS = 10.0
MAX_EXPECTED = 50.0
E_MAX = 10 ** 36.92  # erg: largest published flare energy (Guenther et al. 2020, TESS, 10^36.9 erg at 9000 K) on the
#                     code's scale (tools/flare_scales.py)

# Energies here are the code's (flat patch, E = pi R^2 sigma int X T^4 dt, synthstar/flares.py). Published rates are
# converted to it by tools/flare_scales.py: for the same light a paper's energy is r x the code's, r = 4.59 for Howard
# et al. 2019 (isotropic, g'/0.19), 0.80 for Medina et al. 2020 (TESS band), 0.96 for Jackman et al. 2021 (area, 9000 K),
# 1.09 for Shibayama et al. 2013 (area, 10,000 K); a rate above 1e33 erg is the paper's rate above r x 1e33 erg. The
# 2026-12-16 design used the published numbers as they stood, so its upper edges (Howard, Medina) were too high: Howard's
# are rates above a code energy of 2.2e32 erg; Medina's 0.27/d counts flares above 3.16e31 erg in the TESS band.
# Per host type: number of design points; Teff range (K); rate above 1e33 erg (flares/day, log-uniform);
# power-law index alpha of dN/dE (uniform; unchanged by a constant energy factor); smallest energy (erg); sources.
RANGES = {
    "early_M": dict(n=256, teff=(3550, 3900), rate33=(1.78e-3, 0.0724), alpha=(1.52, 2.10), e_floor=1e30,
                    sources="rates: Jackman et al. 2021 (M0-M2: 1.6 yr wait above 1e33), Howard et al. 2019 (active M0: "
                            "3.2 d above 1e33 isotropic), on the code's energy scale (tools/flare_scales.py); alpha: "
                            "Hawley et al. 2014 (1.52-1.83), Howard 2019 (1.84-1.96), Jackman 2021 (2.01 +- 0.10)"),
    "mid_late_M": dict(n=256, teff=(2600, 3450), rate33=(5.72e-3, 0.0124), alpha=(1.67, 2.32), e_floor=1e30,
                       sources="rates: Jackman 2021 (M3-M5: 0.5 yr), Howard 2019 (active M3: 12 d, M4: 30.8 d), Medina et "
                               "al. 2020 (active mid-M: ln R31.5 = -1.30 above 3.16e31 erg TESS), on the code's energy "
                               "scale (tools/flare_scales.py); alpha: Hawley 2014 (1.67-2.32), Medina 2020 (1.98), "
                               "Howard 2019 (1.97-2.25), Jackman 2021 (2.09)"),
    "K": dict(n=128, teff=(3950, 5200), rate33=(1.29e-3, 0.26), alpha=(1.85, 2.34), e_floor=1e31,
              sources="rates: Jackman 2021 (K2-K8: 1.7-2.2 yr), Howard 2019 (active K5-K7: 0.5 d above 1e33 "
                      "isotropic), on the code's energy scale (tools/flare_scales.py); alpha: Jackman 2021 (1.85-1.97), "
                      "Howard 2019 (2.34)"),
    "sun_like": dict(n=64, teff=(5300, 6000), rate33=(4.57e-5, 9.13e-3), alpha=(1.5, 2.7), e_floor=1e33,
                     sources="rates: Shibayama et al. 2013 (1e34 erg once in 800 yr on Sun-like stars; more on young "
                             "fast rotators), on the code's energy scale (tools/flare_scales.py); alpha: Maehara et al. "
                             "2015 (1.5), Shibayama 2013 (2.0-2.2), Okamoto et al. 2021 (to 2.7)"),
}
# Widths: true FWHM (minutes) of a 1e33 erg flare, FWHM ~ E^slope, scatter of log FWHM (dex), per host type
# (tools/flare_scales.py). K and M stars: a censored fit to the per-flare FWHM of Howard et al. 2019 Table 1 (575
# Evryscope flares, 2-min cadence, 14.6% at the 2-min floor), energies on the code's scale, one slope for all types
# (each type's own slope: K 0.28 +- 0.07, M0-M2 0.20 +- 0.03, M3-M5 -0.05 +- 0.05, the last the pattern Jackman et al.
# 2021 put down to selection). Sun-like: Maehara et al. 2015 eq. 7 (e-folding decay time ~ E^0.39 +- 0.03; 4.7 min at
# 1e33 erg digitised from their Fig. 6 (2026-12-22, not re-checked), no intercept printed) as a FWHM for the code's
# flare shape; scatter the 1-sigma band of Tu et al. 2021 (0.17 dex, total durations of TESS superflares, read off
# their Fig. 9a). The 2026-12-16 design used 3.05 min x E^0.39 for every type, from a median of printed rows and
# Howard 2019 Fig. 5, which shows decay durations.
_HOWARD = "Howard et al. 2019 Table 1 FWHM, censored fit on the code's energy scale (tools/flare_scales.py)"
FWHM = {"early_M": dict(fwhm_e33_min=5.06, fwhm_slope=0.161, fwhm_scatter=0.343, sources=_HOWARD + ", M0-M2"),
        "mid_late_M": dict(fwhm_e33_min=5.78, fwhm_slope=0.161, fwhm_scatter=0.343, sources=_HOWARD + ", M3-M5"),
        "K": dict(fwhm_e33_min=3.60, fwhm_slope=0.161, fwhm_scatter=0.343, sources=_HOWARD + ", K5-K7"),
        "sun_like": dict(fwhm_e33_min=4.55, fwhm_slope=0.39, fwhm_scatter=0.17,
                         sources="Maehara et al. 2015 eq. 7 (decay time, as FWHM via the code's flare shape); scatter Tu "
                                 "et al. 2021 (tools/flare_scales.py)")}


def dwarf_sequence():
    """Teff, radius (Rsun), mass (Msun) of Mamajek's dwarf sequence (data/EEM_dwarf_UBVIJHK_colors_Teff.txt)."""
    rows = []
    for line in (ROOT / "data/EEM_dwarf_UBVIJHK_colors_Teff.txt").read_text().splitlines()[23:]:
        if line.startswith("#"):
            break
        f = line.split()
        if "..." in (f[1], f[6], f[-2]):
            continue
        rows.append((float(f[1]), float(f[6]), float(f[-2])))
    return np.array(sorted(rows))


def host(teff, seq):
    r = float(np.exp(np.interp(teff, seq[:, 0], np.log(seq[:, 1]))))
    m = float(np.exp(np.interp(teff, seq[:, 0], np.log(seq[:, 2]))))
    return r, m, float(np.log10(6.674e-8 * m * 1.98847e33 / (r * 6.957e10) ** 2))


def design():
    from synthstar import flares as F

    seq = dwarf_sequence()
    jobs = []
    for k, (host_type, R) in enumerate(RANGES.items()):
        W = FWHM[host_type]
        # the same quasi-random points as the 2026-12-16 design (its date in the seed), so the two compare star by star
        u = qmc.Sobol(3, scramble=True, seed=20261216 + k).random_base2(int(np.ceil(np.log2(R["n"]))))[:R["n"]]
        for row, (ut, ur, ua) in enumerate(u):
            teff = float(R["teff"][0] + ut * (R["teff"][1] - R["teff"][0]))
            rate33 = float(np.exp(np.log(R["rate33"][0]) + ur * np.log(R["rate33"][1] / R["rate33"][0])))
            alpha = float(R["alpha"][0] + ua * (R["alpha"][1] - R["alpha"][0]))
            # smallest energy: the floor, or higher so the expected number of flares is at most MAX_EXPECTED
            e_min = max(R["e_floor"], 1e33 * (MAX_EXPECTED / (rate33 * DAYS)) ** (1 / (1 - alpha)))
            r, m, logg = host(teff, seq)
            keys = dict(generator="flare star", host_type=host_type, teff=round(teff, 1), logg=round(logg, 3), mh=0.0,
                        radius_rsun=round(r, 4), days=DAYS, rate33=float(f"{rate33:.4g}"), alpha=round(alpha, 3),
                        e_min=float(f"{e_min:.4g}"), e_max=E_MAX, fwhm_e33_min=W["fwhm_e33_min"],
                        fwhm_slope=W["fwhm_slope"], fwhm_scatter=W["fwhm_scatter"],
                        sources=R["sources"] + "; widths: " + W["sources"])
            seed = 1_000_000 * (k + 1) + 1000 * row  # a different flare draw for every design point
            while True:
                rng = np.random.default_rng(seed)
                fl = F.draw_flares(rng, keys["rate33"], keys["alpha"], keys["e_min"], keys["e_max"], DAYS,
                                   keys["fwhm_e33_min"], keys["fwhm_slope"], keys["fwhm_scatter"],
                                   14000.0, 0.128, 0.14, 8000.0, 600.0)
                if fl:
                    break
                seed += 1
            keys["seed"] = seed
            name = "libin_flare_" + hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:14]
            jobs.append(dict(family="flare", definition=dict(name=name, **keys), draw=dict(host_type=host_type, row=row)))
    return dict(version=1, created=DATE, jobs=jobs,
                population_warning="Coverage of published flare behaviour per host type, not how common each star is; "
                                   "the image maker sets proportions, distances and dust.")


if __name__ == "__main__":
    from synthstar.tomlfile import table

    m = design()
    out = ROOT / f"data/library/flares_{DATE}.json"
    if out.exists() and json.loads(out.read_text()) != m:
        raise SystemExit(f"refusing to change existing manifest {out}")
    out.write_text(json.dumps(m, indent=1) + "\n")
    folder = ROOT / f"examples/stars/flares_{DATE}"
    folder.mkdir(parents=True, exist_ok=True)
    defs = [j["definition"] for j in m["jobs"]]
    for start in range(0, len(defs), 32):
        text = "# Flare-star coverage templates; not population weights.\n\n" + \
            "\n".join(s for d in defs[start:start + 32] for s in table("[[star]]", d))
        (folder / f"flare_{start // 32:03d}.toml").write_text(text)
    print(out, len(defs), "design points")
