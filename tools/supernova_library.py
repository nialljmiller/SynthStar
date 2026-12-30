#!/usr/bin/env python3
"""Design of the supernova library supernovae_20261230 (libin_supernova_*, libin_snia_salt_*): intrinsic supernova
light with no host-galaxy dust, peaks in Vega B from published host-corrected samples (Niall 2026-12-29: options 2 (a),
3-6). It replaces the supernovae of intrinsic_20261215 (libin_sncosmo_*, libin_salt_shape_*), which carry host dust
inside (CCM89 E(B-V) uniform 0-0.7, SALT 0-0.5 on top of an observed colour c) and AB peaks; that manifest is left as
it is. The observation (the image maker) places each supernova and adds its host's dust and the Milky Way's.
supernovae_20261230 is supernovae_20261229 with peak_on 'stored' (the peak set on the light as written; Wren's build of
20261229 had 5 models 0.02-0.52 mag off M: negative flux set to 0 near the peak, or sncosmo's peakphase missing the
maximum); the same models, draws and M.

Every sncosmo model (latest version), except:
- PopIII (whalen-*): high-redshift pair-instability models need an IGM treatment this optical generator does not have.
- the 66 plain v19 templates (v19-<name>): they keep their host's dust (sncosmo registry: "original version (v19-sn-name)
  or ... host dust extinction corrected version (v19-sn-name-corr)"); their -corr twins are used.
- v19-1987a-corr: 87A-like (peak B-V +1.40 in sncosmo Vega, computed; ordinary SN II about 0 to +0.2), and no published
  peak M_B for such objects was found; the SN II class mean would not describe it.
- the five SALT models (salt2, salt2-extended, salt2-extended-h17, salt3, salt3-nir): they are libin_snia_salt_* only.
- snemo2, snemo7, snemo15 and snf-2011fe: their data files (snfactory.lbl.gov) answered "403 Forbidden" on 2026-12-29,
  so they cannot be built; the 2026-12-15 library has them (with host dust). Normal fixed-shape Ia: 5 models, not 9.

libin_supernova_* (12 per model): M = mean + (2u - 1) x 1.73 sigma (uniform with the published standard deviation;
the published spreads still hold distance and extinction errors, so they are upper bounds), u from a Sobol sequence
seeded by the model name. Means and sigmas in Vega B (sncosmo bessellb, magsys 'vega'):
- SN Ia, normal fixed-shape (hsiao, hsiao-subsampled, mlcs2k2, nugent-sn1a, sugar):
  -19.65, sigma 0.50: the mean of the dust-free SALT population below (Niall: one value for every normal Ia, not
  Richardson et al. 2014's -19.25, a mixed-shape sample with model-assigned host extinction); sigma Richardson's.
- nugent-sn91t: -19.90 (normal - 0.25; 91T-like 0.2-0.3 mag brighter, Taubenberger 2017 sec. 2.1), sigma 0.50.
- nugent-sn91bg: -17.2 +- 0.5 (Taubenberger 2017 sec. 3.1: -16.7 to -17.7).
- nugent-sn1superc: -20.0 +- 0.45 (Taubenberger 2017 sec. 7.1: -19.5 to -20.4).
- Richardson et al. 2014 (AJ 147, 118) Table 1, bias- and host-extinction-corrected, H0 70: IIP -16.75 (0.98), IIL -17.98
  (0.86), IIb -16.99 (0.92), Ib -17.45 (1.12), Ic -17.66 (1.18), IIn -18.53 (1.36). SN II (v19 hydrogen-rich) and
  SN IIL/P (s11-2004hx; sncosmo types its snana twin IIP) take IIP; SN II-pec (snana-2007ms, peak B-V +0.15) takes IIP
  too, no published value found (peak_basis says so). nugent-sn1bc (SN Ib/c): -17.57 (1.16), the Ib and Ic means
  weighted by their 38 and 53 supernovae. SN Ic-BL and nugent-hyper (a 1998bw-like hypernova): -17.9, sigma 0.8 (Drout
  et al. 2011 Table 7, M_V -18.3 +- 0.8, plus the -corr templates' median peak B-V +0.43; derived).
  Richardson's B is Vega-based (implied, not stated); Johnson B of Vega is about +0.03, so these may be 0.03 mag faint.
  H0 70 against the image maker's WMAP9 69.32: 0.02 mag, not applied.

libin_snia_salt_* (64 per SALT model): x1 uniform -3..3 (coverage, not a population), intrinsic colour c_int uniform
-0.084 +- 0.073 (Brout & Scolnic 2021 Table 1: mean -0.084, sigma 0.042, as a uniform of that sigma), scatter uniform
+-0.18 (sigma 0.10; JLA's sigma_coh 0.106); M = M_int0 - 0.14 x1 + 1.98 c_int + scatter, with c = c_int in the model
(its colour law then stands for intrinsic colour only). beta_SN 1.98 (Brout & Scolnic), alpha 0.14 (JLA 0.141).
M_int0, the dust-free M at c_int = 0, from the Cepheid zero point: Riess et al. 2022 M0B -19.253 at H0 73.04 is
-19.367 at WMAP9, in sncosmo bessellb Vega -19.398 (salt2 family) and -19.389 (salt3 family: their peaks at x0 = 1
are 0.031 and 0.022 mag brighter than Pantheon+'s m_B = -2.5 log10 x0 + 10.635, computed). That M0B is for an observed
colour c = 0, dust included. With Brout & Scolnic's population (c_obs = c_int + E, Delta m_B = beta_SN c_int + (R_V + 1) E;
mean c_int -0.084, R_V 2.0, E exponential with tau_E 0.10) and the observed standardisation beta 3.1,
M0B = M_int0 + beta_SN mean(c_int) + (R_V + 1) tau_E - beta (mean(c_int) + tau_E) = M_int0 + 0.084 (0.077 at tau_E 0.17),
so M_int0 = M0B - 0.084: -19.482 (salt2 family), -19.473 (salt3 family); the dust-free mean, at mean c_int, is
M_int0 - 0.166 = -19.65 / -19.64 (derived).

Every object: host_ebv 0 (no host dust; meta.json host_dust says the observation adds it), magsys 'vega', band
'bessellb', late_fade 'per colour' (after the template's last step each wavelength fades at its own rate over the
template's last 10 days, at least 0.01 mag/day, for 10 days, then all together at the total light's rate until the
total is 1e-4 of the peak; transients.whole_life). Niall chose a rate per colour (2026-12-29); kept for the whole tail it
drove B-V 1-15 mag from the template's last colour in 64 of 133 models, so it is limited to the 10 days the rates are
measured over: B-V then moves by a median 0.045 mag, at most 0.44 (the templates' own last 10 days: median 0.067).
Not checked: whether the snana-*, s11-* and nugent-* templates were dereddened for their hosts.

    python tools/supernova_library.py --dry    # the design and its checks only
    python tools/supernova_library.py          # also write data/library/supernovae_20261230.json and the star files
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from nonmesa_grid import item, samples  # noqa: E402
from synthstar.tomlfile import table  # noqa: E402
from synthstar.transients import catalogue  # noqa: E402

TAG = "supernovae_20261230"
MANIFEST = REPO / "data/library" / f"{TAG}.json"
STARS = REPO / "examples/stars" / TAG
PER_FILE = 32
WIDTH = 3 ** 0.5  # uniform half-width per standard deviation
NORMAL_IA = -19.65
RICHARDSON = {"SN IIP": (-16.75, 0.98), "SN IIL": (-17.98, 0.86), "SN IIb": (-16.99, 0.92), "SN Ib": (-17.45, 1.12),
              "SN Ic": (-17.66, 1.18), "SN IIn": (-18.53, 1.36)}
FIXED_IA = {"hsiao", "hsiao-subsampled", "mlcs2k2", "nugent-sn1a", "sugar"}
UNREACHABLE = {"snemo2", "snemo7", "snemo15", "snf-2011fe"}  # snfactory.lbl.gov: 403 Forbidden, 2026-12-29
SALT_OFFSET = {"salt2": -0.031, "salt2-extended": -0.031, "salt2-extended-h17": -0.031, "salt3": -0.022, "salt3-nir": -0.022}
M0B_WMAP9 = -19.253 + 5 * np.log10(69.32 / 73.04)  # Riess et al. 2022 at the image maker's cosmology
DUST_FREE_SHIFT = -0.084  # M_int0 - M0B (Brout & Scolnic 2021 population; see the docstring)
ALPHA, BETA_SN, C_INT, C_SIGMA, SIGMA_COH = 0.14, 1.98, -0.084, 0.042, 0.10
HOST_DUST = "none: the observation adds host-galaxy dust"


def peak(name, kind):
    """(mean, half-width of the uniform draw, basis) of a non-SALT model's peak M_B (Vega)."""
    if name == "nugent-sn91bg":
        return -17.2, 0.5, "Taubenberger 2017 sec. 3.1 range -16.7 to -17.7"
    if name == "nugent-sn91t":
        return NORMAL_IA - 0.25, WIDTH * 0.50, "normal Ia - 0.25 (Taubenberger 2017 sec. 2.1); sigma Richardson 2014 Ia"
    if name == "nugent-sn1superc":
        return -20.0, 0.45, "Taubenberger 2017 sec. 7.1 range -19.5 to -20.4"
    if name in FIXED_IA:
        return NORMAL_IA, WIDTH * 0.50, "dust-free SALT population mean (Niall 2026-12-29); sigma Richardson 2014 Ia"
    if name == "nugent-sn1bc":
        return -17.57, WIDTH * 1.16, "Richardson 2014 Table 1 Ib and Ic, weighted by number (derived)"
    if kind == "SN Ic-BL" or name == "nugent-hyper":
        return -17.9, WIDTH * 0.8, "Drout 2011 Table 7 M_V -18.3 +- 0.8 plus template B-V +0.43 (derived)"
    if kind == "SN II-pec":
        m, s = RICHARDSON["SN IIP"]
        return m, WIDTH * s, "no published value found; Richardson 2014 Table 1 IIP used"
    if kind in ("SN II", "SN IIL/P"):
        m, s = RICHARDSON["SN IIP"]
        return m, WIDTH * s, "Richardson 2014 Table 1 IIP"
    m, s = RICHARDSON[kind]
    return m, WIDTH * s, f"Richardson 2014 Table 1 {kind[3:]}"


def design():
    latest = {}
    for name, version, kind, reference in catalogue():
        latest[name] = (version, kind, reference)
    jobs, excluded = [], []
    for name, (version, kind, ref) in sorted(latest.items()):
        if kind == "PopIII":
            excluded.append(dict(model=name, reason="high-z PopIII needs an IGM treatment this optical generator lacks"))
            continue
        if name.startswith("v19-") and not name.endswith("-corr"):
            excluded.append(dict(model=name, reason="plain v19 template: keeps its host's dust; its -corr twin is used"))
            continue
        if name in UNREACHABLE:
            excluded.append(dict(model=name, reason="data file unavailable: snfactory.lbl.gov answered 403 Forbidden "
                                                    "on 2026-12-29"))
            continue
        if name == "v19-1987a-corr":
            excluded.append(dict(model=name, reason="87A-like (peak B-V +1.40); no published peak M_B; the SN II mean "
                                                    "would not describe it"))
            continue
        seed = int(hashlib.sha256(name.encode()).hexdigest()[:7], 16)
        common = dict(generator="supernova", model=name, version=str(version), band="bessellb", magsys="vega",
                      host_ebv=0.0, late_fade="per colour", peak_on="stored")
        if name in SALT_OFFSET:
            m_int0 = M0B_WMAP9 + SALT_OFFSET[name] + DUST_FREE_SHIFT
            for draw, u in samples(64, 3, seed + 1):
                x1, c_int = float(-3 + 6 * u[0]), float(C_INT + WIDTH * C_SIGMA * (2 * u[1] - 1))
                m = float(m_int0 - ALPHA * x1 + BETA_SN * c_int + WIDTH * SIGMA_COH * (2 * u[2] - 1))
                jobs.append(item("snia_salt", draw, dict(common, M=round(m, 4), params=dict(x1=round(x1, 4), c=round(c_int, 4))),
                                 prefix="libin", source_type=kind, reference=ref, host_dust=HOST_DUST,
                                 peak_basis=f"M_int0 {m_int0:.3f} (Riess 2022 M0B at WMAP9, sncosmo offset "
                                            f"{SALT_OFFSET[name]:+.3f}, dust-free shift {DUST_FREE_SHIFT}) - {ALPHA} x1 + "
                                            f"{BETA_SN} c_int + scatter",
                                 physics="SALT shape and intrinsic colour (Brout & Scolnic 2021); x1 coverage, not a population"))
            continue
        mean, half, basis = peak(name, kind)
        for draw, u in samples(16, 1, seed)[:12]:
            jobs.append(item("supernova", draw, dict(common, M=round(float(mean + half * (2 * u[0] - 1)), 4), params={}),
                             prefix="libin", source_type=kind, reference=ref, host_dust=HOST_DUST,
                             peak_basis=f"{basis}: mean {mean:.2f}, uniform +-{half:.2f} (Vega B)"))
    names = [j["definition"]["name"] for j in jobs]
    assert len(set(names)) == len(names)
    return jobs, excluded


def checks(jobs, excluded):
    from synthstar.sources import check

    for j in jobs:
        check(j["definition"])
    d = [j["definition"] for j in jobs]
    assert all(x["host_ebv"] == 0.0 and x["magsys"] == "vega" and x["late_fade"] == "per colour" for x in d)
    assert not any(x["model"].startswith("v19-") and not x["model"].endswith("-corr") for x in d)
    print(f"{len(jobs)} objects: {dict(Counter(j['family'] for j in jobs))}; {len(excluded)} models left out: "
          f"{dict(Counter(e['reason'].split(':')[0].split(' (')[0] for e in excluded))}")
    for model in SALT_OFFSET:
        m = [x["M"] for x in d if x["model"] == model]
        print(f"  {model}: {len(m)}, mean M {np.mean(m):.3f} (Vega B), range {min(m):.2f} to {max(m):.2f}")
    by = {}
    for j in jobs:
        if j["family"] == "supernova":
            by.setdefault(j["source_type"], []).append(j["definition"]["M"])
    for k, m in sorted(by.items()):
        print(f"  {k}: {len(m)} objects, mean M {np.mean(m):.2f}, {min(m):.2f} to {max(m):.2f}")


if __name__ == "__main__":
    jobs, excluded = design()
    checks(jobs, excluded)
    if "--dry" in sys.argv:
        raise SystemExit
    if MANIFEST.exists():
        raise SystemExit(f"{MANIFEST} exists: not changed")
    MANIFEST.write_text(json.dumps(dict(version=1, created="2026-12-29", about=__doc__, jobs=jobs, excluded_sources=excluded,
                                        population_warning="Template coverage, not occurrence rates; intrinsic light at 10 pc, at rest and "
                                                           "with no host-galaxy dust: redshift, distance, host and Milky Way dust, "
                                                           "cadence and selection are the observation's."), indent=1) + "\n")
    STARS.mkdir(parents=True, exist_ok=True)
    for family in ("supernova", "snia_salt"):
        mine = [j["definition"] for j in jobs if j["family"] == family]
        for f in range(0, len(mine), PER_FILE):
            text = f"# Supernova library {TAG} (Niall, 2026-12-29): design in data/library/{TAG}.json (tools/supernova_library.py)\n\n"
            text += "\n".join(line for d in mine[f:f + PER_FILE] for line in table("[[star]]", d))
            (STARS / f"{family}_{f // PER_FILE:03d}.toml").write_text(text + "\n")
    print(f"wrote {MANIFEST.relative_to(REPO)} and the star files in {STARS.relative_to(REPO)}")
