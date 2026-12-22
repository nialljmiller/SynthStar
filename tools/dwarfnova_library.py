#!/usr/bin/env python3
"""Design of the dwarf-nova library with realistic outburst cycles (libin_dncycle_*): 512 stretches of 120 days of
dwarf-nova light curves (generator "dwarf nova cycle", synthstar/dwarfnova.py). Replaces libin_dwarf_nova_* (one
outburst each, flat plateaus up to 20 d, no flicker; review of the f247 nights, 2026-12-18). Design of 2026-12-22:
brightness tied to the orbital period (below); the 2026-12-18 design (data/library/dncycle_20261218.json) drew
quiescence and amplitude independently.

    python tools/dwarfnova_library.py [--dry]   # data/library/dncycle_<date>.json, examples/stars/dncycle_<date>/*.toml

Types and how many templates: coverage (COUNTS), with a sky_weight per template so the image maker can draw them in
proportion to the sky. sky_weight = (space-density share of the type) / (templates of the type) x (chance that a
120-d stretch shows this behaviour): 1 for U Gem, Z Cam and SU UMa stars (they outburst every weeks to months); for
WZ Sge stars, whose superoutbursts come every ~11.5 yr (median; Kato 2015), 120 d / their supercycle, since every WZ
Sge template contains its superoutburst. Space densities (x1e-6 pc^-3): U Gem 0.63, SU UMa 1.88, WZ Sge 2.52 (Inight
et al. 2023 Table 4); Z Cam split from U Gem as 5:13 (the Otulakowska-Hypka et al. 2016 catalogue, Table 1).

Per type (P in hours):
- orbital period: WZ Sge 1.30-1.45 (78-87 min, the period-minimum spike of Gaensicke et al. 2009), SU UMa 1.40-2.15
  (to the gap, Knigge 2006 edges), U Gem and Z Cam 3.18-10 (log-uniform; shape not fitted, ASSUMED).
- quiescent absolute G: normal, mean and sigma of Inight et al. 2023 Table 3 (U Gem 7.83, 1.13; SU UMa 9.90, 0.94;
  WZ Sge 11.77, 0.39; Z Cam as U Gem), clipped at 2 sigma.
- peak, tied to the orbital period (2026-12-22; the 2026-12-18 design drew outburst amplitudes from the cycle length
  independently of the quiescence, so peaks scattered widely about the peak-period relation and many outbursts were
  too cool to be blue): the star's mean normal-outburst maximum M_V = 5.70 - 0.287 P (Patterson 2011 eq. 3,
  direction-averaged disc, i.e. at i = 56.7 deg) + N(0, 0.3) per star (ASSUMED between the relation's rms 0.23
  (Warner 1987) and 0.47 (Patterson 2011), which include distance and inclination errors); WZ Sge: superoutburst
  maximum M_V = 4.5 + N(0, 0.3) (Patterson 2011, six stars). The star's own inclination then changes what is seen.
- amplitude: quiescence minus peak (synthstar/dwarfnova.py), each normal outburst scattering about it by 0.25 mag.
  The cycle-length relation 2.31 + 0.64 log T_c (Otulakowska-Hypka et al. 2016 eq. 7, r = 0.23) is then a check:
  with it as the amplitude, SU UMa quiescence came out 1.5 mag brighter than Inight's (test builds, 2026-12-22).
- normal-outburst cycle, log-uniform: U Gem 20-700 d ("10 days to years", Simonsen et al. 2014), Z Cam 10-40 d
  (Simonsen 2011), SU UMa 15-300 d (ER UMa stars excluded). Chosen so the median share of time spent at least 1.5 mag
  above quiescence is near the CRTS median duty cycle of 5.8-8% (Coppejans et al. 2016; with 10-300 / 10-200 d it was
  16%). Supercycle from the cycle (synthstar/dwarfnova.py RELATIONS).
- WZ Sge superoutburst amplitude: quiescence minus peak (above), clipped 6-9.5 (synthstar/dwarfnova.py); the
  2026-12-18 design drew it from Kato 2015 (median 7.7, lower quartile 6.9), now a check.
- white dwarf: mass normal 0.81 +- 0.15 Msun, clipped 0.5-1.2; temperature (K) WZ Sge 10-14k, SU UMa 12-18k, U Gem and Z
  Cam 20-35k (the rise of white-dwarf temperature with period, roughly; ASSUMED ranges, not fitted).
- disc outer radius 0.3 of the binary separation (Kepler's law, donor mass from the period: 0.065 P^1.25 Msun,
  ASSUMED rough), inclination cos-uniform to 80 deg (no eclipses modelled).
- flicker FWHM in quiescence: log-normal about 0.20 mag (Bruch 2021, V), sigma 0.3.
- Z Cam: chance 0.15 that an outburst ends in a standstill (ASSUMED; standstill lengths 5-1000 d log-uniform).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATE = "20261222"
SEED = 20261222
SPAN = 120.0
COUNTS = {"U Gem": 128, "Z Cam": 64, "SU UMa": 224, "WZ Sge": 96}
DENSITY = {"U Gem": 0.63 * 13 / 18, "Z Cam": 0.63 * 5 / 18, "SU UMa": 1.88, "WZ Sge": 2.52}
WZ_SUPERCYCLE_YR = (11.5, 0.5)  # median, lognormal sigma (dex-free, natural log); range 450 d - 33 yr (Kato 2015)
QUIET_G = {"U Gem": (7.83, 1.13), "Z Cam": (7.83, 1.13), "SU UMa": (9.90, 0.94), "WZ Sge": (11.77, 0.39)}
PEAK_SCATTER = 0.3   # mag, star to star about the peak relation (ASSUMED, see above)


def peak_mv(typ, p_h):
    """Mean of the star's outburst maximum (normal; WZ Sge: superoutburst), absolute V at i = 56.7 deg."""
    return 4.5 if typ == "WZ Sge" else 5.70 - 0.287 * p_h
PERIOD = {"WZ Sge": (1.30, 1.45), "SU UMa": (1.40, 2.15), "U Gem": (3.18, 10.0), "Z Cam": (3.18, 10.0)}
CYCLE = {"U Gem": (20, 700), "Z Cam": (10, 40), "SU UMa": (15, 300), "WZ Sge": (1, 1)}
TWD = {"WZ Sge": (10000, 14000), "SU UMa": (12000, 18000), "U Gem": (20000, 35000), "Z Cam": (20000, 35000)}
SOURCES = ("peaks: Patterson 2011 (eq. 3; WZ Sge superoutbursts); types, densities and quiescent G: Inight et al. 2023 "
           "Tables 3-4; "
           "Otulakowska-Hypka et al. 2016 Table 1; periods: "
           "Gaensicke et al. 2009, Knigge 2006 gap; cycles: Simonsen 2011, Cannizzo et al. 2012; WZ Sge: Kato 2015; "
           "flicker: Bruch 2021; outburst shapes: synthstar/dwarfnova.py RELATIONS; see tools/dwarfnova_library.py")


def design():
    rng = np.random.default_rng(SEED)
    total_density = sum(DENSITY.values())
    jobs = []
    for typ, n in COUNTS.items():
        for i in range(n):
            lo, hi = PERIOD[typ]
            p = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            g_mu, g_sig = QUIET_G[typ]
            g = float(np.clip(rng.normal(g_mu, g_sig), g_mu - 2 * g_sig, g_mu + 2 * g_sig))
            c_lo, c_hi = CYCLE[typ]
            tc = float(np.exp(rng.uniform(np.log(c_lo), np.log(c_hi)))) if c_hi > c_lo else 1.0
            m_wd = float(np.clip(rng.normal(0.81, 0.15), 0.5, 1.2))
            t_wd = float(rng.uniform(*TWD[typ]))
            m2 = 0.065 * p ** 1.25
            a_cm = (6.674e-8 * (m_wd + m2) * 1.98847e33 * (p * 3600) ** 2 / (4 * np.pi**2)) ** (1 / 3)
            r_out = 0.3 * a_cm / 6.957e10
            incl = float(np.degrees(np.arccos(1 - rng.random() * (1 - np.cos(np.radians(80))))))
            fw = float(0.20 * np.exp(rng.normal(0, 0.3)))
            weight = DENSITY[typ] / total_density / n
            if typ == "WZ Sge":
                sc_days = 365.25 * WZ_SUPERCYCLE_YR[0] * float(np.exp(rng.normal(0, WZ_SUPERCYCLE_YR[1])))
                weight *= min(1.0, SPAN / sc_days)
            v_peak = float(peak_mv(typ, p) + rng.normal(0, PEAK_SCATTER))
            keys = dict(generator="dwarf nova cycle", dn_type=typ, p_orb_h=round(p, 4), t_cycle_days=round(tc, 3),
                        span_days=SPAN, m_wd=round(m_wd, 3), t_wd=round(t_wd, 0), r_out=round(r_out, 4),
                        incl=round(incl, 2), abs_g_quiet=round(g, 3), abs_v_peak=round(v_peak, 3), fwhm_flicker=round(fw, 4),
                        seed=int(SEED * 10 + len(jobs)),
                        standstill_p=0.15 if typ == "Z Cam" else 0.0, sky_weight=float(f"{weight:.5g}"),
                        sources=SOURCES)
            name = "libin_dncycle_" + hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:14]
            jobs.append(dict(family="dncycle", definition=dict(name=name, **keys)))
    assert len({j["definition"]["name"] for j in jobs}) == sum(COUNTS.values())
    return dict(version=1, created=DATE, jobs=jobs, counts=COUNTS, density_1e6_pc3=DENSITY, span_days=SPAN,
                population_warning="Template counts per type are coverage; draw them in proportion to sky_weight "
                                   "(meta.json and star.toml) for sky numbers. Intrinsic light at 10 pc: distance, "
                                   "dust and when are the image maker's. Flicker: apply 1 + (flicker_factor - 1) x "
                                   "flicker_scale(t), flicker_factor repeating every 2 d.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    m = design()
    print(len(m["jobs"]), "design points")
    if a.dry:
        raise SystemExit
    from synthstar.tomlfile import table

    out = ROOT / f"data/library/dncycle_{DATE}.json"
    if out.exists() and json.loads(out.read_text()) != json.loads(json.dumps(m)):
        raise SystemExit(f"refusing to change existing manifest {out}")
    out.write_text(json.dumps(m, indent=1) + "\n")
    folder = ROOT / f"examples/stars/dncycle_{DATE}"
    folder.mkdir(parents=True, exist_ok=True)
    defs = [j["definition"] for j in m["jobs"]]
    for start in range(0, len(defs), 32):
        text = "# Dwarf novae with outburst cycles (tools/dwarfnova_library.py); weight by sky_weight.\n\n" + \
            "\n".join(s for d in defs[start:start + 32] for s in table("[[star]]", d))
        (folder / f"dncycle_{start // 32:03d}.toml").write_text(text)
    print(out, len(defs))
