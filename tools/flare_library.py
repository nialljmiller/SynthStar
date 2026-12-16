#!/usr/bin/env python3
"""Design of the flare-star library (libin_flare_*): coverage of published flare behaviour, NOT population weights.

    python tools/flare_library.py            # writes data/library/flares_<date>.json and examples/stars/flares_<date>/*.toml

Each design point is one star over DAYS days: a host type, its temperature (radius and mass from Mamajek's dwarf
sequence, log g from them), a flare rate above 1e33 erg and a power-law index drawn log-uniformly / uniformly over the
published ranges of RANGES (widest published values, Niall 2026-12-15: loosest feature space), widths and temperatures
from the published relations. The smallest energy is the host type's floor, raised where needed so a star has at most
MAX_EXPECTED flares in its span (file size). Each point's seed is the first with at least one flare in the span (a
template without a flare is a constant star). How common each kind of star is on the sky is the image maker's choice.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATE = "20261216"
DAYS = 10.0
MAX_EXPECTED = 50.0
E_MAX = 10 ** 36.9  # erg: largest published bolometric flare energy (Günther et al. 2020, TESS)

# Per host type: number of design points; Teff range (K); rate above 1e33 erg (flares/day, log-uniform);
# power-law index alpha of dN/dE (uniform); smallest energy (erg); sources.
RANGES = {
    "early_M": dict(n=256, teff=(3550, 3900), rate33=(1.7e-3, 0.31), alpha=(1.52, 2.10), e_floor=1e30,
                    sources="rates: Jackman et al. 2021 (M0-M2: 1.6 yr wait above 1e33), Howard et al. 2019 (M0: 3.2 d); "
                            "alpha: Hawley et al. 2014 (1.52-1.83), Howard 2019 (1.84-1.96), Jackman 2021 (2.01 +- 0.10)"),
    "mid_late_M": dict(n=256, teff=(2600, 3450), rate33=(5.5e-3, 0.3), alpha=(1.67, 2.32), e_floor=1e30,
                       sources="rates: Jackman 2021 (M3-M5: 0.5 yr), Howard 2019 (M3: 12 d, M4: 30.8 d), Medina et al. "
                               "2020 (active mid-M); alpha: Hawley 2014 (1.67-2.32), Medina 2020 (1.98), Howard 2019 "
                               "(1.97-2.25), Jackman 2021 (2.09)"),
    "K": dict(n=128, teff=(3950, 5200), rate33=(1.3e-3, 2.0), alpha=(1.85, 2.34), e_floor=1e31,
              sources="rates: Jackman 2021 (K2-K8: 1.7-2.2 yr), Howard 2019 (K5-K7: 0.5 d); alpha: Jackman 2021 "
                      "(1.85-1.97), Howard 2019 (2.34)"),
    "sun_like": dict(n=64, teff=(5300, 6000), rate33=(5e-5, 1e-2), alpha=(1.5, 2.7), e_floor=1e33,
                     sources="rates: Shibayama et al. 2013 (1e34 erg once in 800 yr on Sun-like stars; more on young "
                             "fast rotators); alpha: Maehara et al. 2015 (1.5), Shibayama 2013 (2.0-2.2), Okamoto et al. "
                             "2021 (to 2.7)"),
}
# Widths: true FWHM of a 1e33 erg flare and FWHM ~ E^slope; temperatures: synthstar/flares.py defaults.
# Derived (no published fit has an intercept): FWHM 8.2 min at 10^34.1 erg bolometric (medians of the 95 flares printed
# in Howard et al. 2019 Table 1, Evryscope, 2 min cadence, widths 2.0-46.9 min) scaled with E^0.39 (Howard 2019 Fig. 5,
# M2-M4 decay time; Maehara et al. 2015 Eq. 7 for Sun-like stars): 8.2 x 10^(-1.1 x 0.39) = 3.05 min at 1e33 erg.
# Scatter 0.3 dex covers the printed 2-47 min at similar energies.
FWHM = dict(fwhm_e33_min=3.05, fwhm_slope=0.39, fwhm_scatter=0.3,
            sources="FWHM 8.2 min at 10^34.1 erg (median of Howard et al. 2019 Table 1 rows) x E^0.39 (Howard 2019; "
                    "Maehara et al. 2015), scatter 0.3 dex")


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

    if FWHM["fwhm_e33_min"] is None:
        raise SystemExit("set FWHM from the published width-energy relation first")
    seq = dwarf_sequence()
    jobs = []
    for k, (host_type, R) in enumerate(RANGES.items()):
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
                        e_min=float(f"{e_min:.4g}"), e_max=E_MAX, fwhm_e33_min=FWHM["fwhm_e33_min"],
                        fwhm_slope=FWHM["fwhm_slope"], fwhm_scatter=FWHM["fwhm_scatter"],
                        sources=R["sources"] + "; widths: " + FWHM["sources"])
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
