#!/usr/bin/env python3
"""Design of the contact-binary library (libin_contact_*): 512 W UMa templates (generator "W UMa", PHOEBE) whose
temperature follows the orbital period as measured, replacing for new work libnm_contact_* of the 2026-10-20 design
(tools/nonmesa_grid.py binaries()), which drew temperature and period independently (review R2, 2026-12-20).

    python tools/contact_library.py            # writes data/library/contact_<date>.json, examples/stars/contact_<date>/*.toml

Coverage, not population weights. Per design point (scrambled Sobol, 7 dimensions, as the 2026-10-20 design):
- period: log-uniform 0.22-1.0 d (as before; the short-period cut-off is near 0.22 d, Rucinski 1998).
- primary temperature: the system temperature of Jayasinghe et al. 2020 (MNRAS 493, 4045; ASAS-SN contact binaries
  with LAMOST, GALAH, RAVE and APOGEE spectra), split at 0.5 d as they prefer (log P = -0.30):
    P <= 0.5 d (late type, their eq. 3): Teff = 6598 + 5260 log10(P / 0.5 d)
    P >  0.5 d (early type, their eq. 4): Teff = 7041 - 843 log10(P / 0.5 d)
  with a normal scatter of 300 K ("sigma >~ 300 K"; 274 K about eq. 3 for the 102 LAMOST stars of WUMaCat, Latkovic
  et al. 2021), truncated at 2 sigma and at 4,400-7,500 K (the 2026-10-20 range). Their temperature is the unresolved
  system's; the secondary is a little cooler (below), so the system is about 1% cooler than teff1 (ignored).
- secondary temperature teff1 x 0.88-1.02, mass ratio 0.12-1.0, fill-out 0.02-0.80, inclination: as 2026-10-20.
- kept only where the primary is near the main sequence: its Roche-lobe radius (Eggleton) 0.80-1.35 x the main-sequence
  radius at its mass (Eker et al. 2018 Table 5, R = 0.438 M^2 + 0.479 M + 0.075, M <= 1.5 Msun; above 1.5 Msun the
  Mamajek dwarf sequence), the 5-95% range of primaries with radial-velocity masses (WUMaCat; Gazeas & Stepien 2008;
  Yildiz & Dogan 2013: primaries lie between the zero-age and terminal-age main sequence). The 2026-10-20 design kept
  0.65-2.0 x a Mamajek radius. The cut trims hot primaries at large q (a third of the draws at 0.44 d, q = 1).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import truncnorm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

DATE = "20261222"
N = 512
P_RANGE = (0.22, 1.0)        # d
T_RANGE = (4400.0, 7500.0)   # K
T_SIGMA = 300.0              # K
SIZE = (0.80, 1.35)          # primary Roche-lobe radius / main-sequence radius
SOURCES = ("temperature from period: Jayasinghe et al. 2020 eqs. 3-4 (sigma 300 K); primary near the main sequence: "
           "Eker et al. 2018 Table 5, WUMaCat (Latkovic et al. 2021) radial-velocity systems; see tools/contact_library.py")


def teff_mean(p):
    """Jayasinghe et al. 2020 system temperature (K) at period p (d)."""
    return 6598.0 + 5260.0 * np.log10(p / 0.5) if p <= 0.5 else 7041.0 - 843.0 * np.log10(p / 0.5)


def r_ms(m, at):
    """Main-sequence radius (Rsun) at mass m: Eker et al. 2018 to 1.5 Msun, the Mamajek dwarf sequence above."""
    return 0.438 * m * m + 0.479 * m + 0.075 if m <= 1.5 else at(m)[1]


def design():
    from nonmesa_grid import dwarf_relation, logspan, roche_fraction, samples
    from synthstar.binary import ms_mass, sma_rsun

    at = dwarf_relation()
    jobs, tried = [], 0
    for draw, u in samples(8192, 7, 204):
        tried += 1
        period = logspan(u[3], *P_RANGE)
        mu = teff_mean(period)
        lo, hi = max(mu - 2 * T_SIGMA, T_RANGE[0]), min(mu + 2 * T_SIGMA, T_RANGE[1])
        t1 = float(truncnorm.ppf(u[0], (lo - mu) / T_SIGMA, (hi - mu) / T_SIGMA, loc=mu, scale=T_SIGMA))
        t2 = float(t1 * (0.88 + 0.14 * u[1]))
        q = float(0.12 + 0.88 * u[2])
        m1 = ms_mass(t1)
        rl = sma_rsun(period, m1 * (1 + q)) * roche_fraction(1 / q)
        if not SIZE[0] <= rl / r_ms(m1, at) <= SIZE[1]:
            continue
        incl = float(np.degrees(np.arccos(0.35 * u[4] if u[4] < 0.8 else 0.3 + 0.6 * (u[4] - 0.8) / 0.2)))
        keys = dict(generator="W UMa", period=float(f"{period:.6g}"), q=round(q, 4), incl=round(incl, 3),
                    teff1=round(t1, 1), teff2=round(t2, 1), fillout=round(float(0.02 + 0.78 * u[5]), 4),
                    distance=10.0, mh=0.0, sources=SOURCES)
        name = "libin_contact_" + hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:14]
        jobs.append(dict(family="contact", definition=dict(name=name, **keys), draw=draw,
                         check=dict(teff_relation=round(float(mu), 1), m1=round(m1, 4), r1_over_rms=round(rl / r_ms(m1, at), 4))))
        if len(jobs) == N:
            break
    assert len(jobs) == N, f"only {len(jobs)} of {tried} draws kept"
    return dict(version=1, created=DATE, jobs=jobs, draws_tried=tried,
                population_warning="Coverage of contact binaries whose temperature follows their period, not how common "
                                   "each is; intrinsic light at 10 pc: distance, dust and selection are the image maker's.")


if __name__ == "__main__":
    from synthstar.tomlfile import table

    m = design()
    out = ROOT / f"data/library/contact_{DATE}.json"
    if out.exists() and json.loads(out.read_text()) != m:
        raise SystemExit(f"refusing to change existing manifest {out}")
    out.write_text(json.dumps(m, indent=1) + "\n")
    folder = ROOT / f"examples/stars/contact_{DATE}"
    folder.mkdir(parents=True, exist_ok=True)
    defs = [j["definition"] for j in m["jobs"]]
    for start in range(0, len(defs), 32):
        text = "# Contact-binary coverage templates; not population weights.\n\n" + \
            "\n".join(s for d in defs[start:start + 32] for s in table("[[star]]", d))
        (folder / f"contact_{start // 32:03d}.toml").write_text(text)
    print(out, len(defs), "design points from", m["draws_tried"], "draws")
