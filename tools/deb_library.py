#!/usr/bin/env python3
"""Design of the detached eclipsing-binary libraries with primaries mixed per unit volume (libin_debms_*,
libin_debevolved_*), replacing for new work the coverage designs libnm_detached_ms and libnm_detached_evolved of
tools/nonmesa_grid.py binaries(), whose primaries were spread evenly in log mass (most above 2 Msun; the evolved ones
all 2.5 Msun or more, many supergiants) and so far too bright when placed at distances drawn from the Galaxy's density.

    python tools/deb_library.py inputs <CMD 3.9 isochrone .dat>   # once: data/library/deb_parsec_constant_sfr.csv
    python tools/deb_library.py            # writes data/library/deb_<date>.json and examples/stars/deb_<date>/*.toml

The image maker draws a distance for each template from the Juric et al. 2008 density, so the number of templates of
each kind is how common that kind of binary is per unit volume:

- Main sequence (libin_debms): primaries are the main-sequence stars of the 20 pc census (A to M, Teff 2300 K or
  more; the same census file as libin_ulens), each weighted by the fraction of stars of its mass that have a companion
  (MULTIPLICITY), drawn by the inverse of that weighted cumulative distribution in Teff; radius and mass from Mamajek's
  dwarf sequence.
- Evolved (libin_debevolved): primaries are the evolved points (subgiant branch to early asymptotic giant branch,
  log g 0 or more) of solar-metallicity PARSEC isochrones from 4 Myr to 10 Gyr, as a population formed at a constant
  rate over the last 10 Gyr: each isochrone counts for the time span it stands for, each stretch of it for the number
  of stars there (its IMF weight), times the companion fraction. This gives mostly 1-2 Msun red giants and red-clump
  stars, with massive giants and supergiants at their real small share.
- Companions: mass ratio uniform between the lowest mass available and 1 (Raghavan et al. 2010; Duchene & Kraus
  2013), the companion on the same dwarf sequence (main sequence) or the same isochrone (evolved: the same age).
- Orbit, inclination and eccentricity: unchanged from nonmesa_grid.orbit() (separation log-uniform 1.15-8 x the
  Roche-limited minimum, 80% eclipsing or grazing): template coverage, not occurrence rates. Evolved systems with
  periods above 3000 d are skipped, as before, and so are those whose primary is more than 60 times the companion's
  radius (PHOEBE's mesh cannot resolve the companion; its eclipses would be under 0.3 mmag deep, so the system is a
  constant giant): about 1.5% of the evolved draws.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from flare_library import dwarf_sequence, host  # noqa: E402  (Mamajek's dwarf sequence)
from nonmesa_grid import orbit  # noqa: E402  (the libnm_detached orbit physics)

DATE = "20261216"
N = 512  # per family, as the libnm_detached designs (512 and 256 design points)
CENSUS_FILE = ROOT / "data/library/ulens_census_20pc.csv"
ISOCHRONE_FILE = ROOT / "data/library/deb_parsec_constant_sfr.csv"
MAX_RADIUS_RATIO = 60  # PHOEBE's mesh check (3000 triangles) fails between 60 and 100; eclipses then < 0.3 mmag deep
COOLEST = 2300.0  # K, as libin_ulens: L, T and Y dwarfs excluded
SFR_YEARS = 1e10  # constant star formation over the last 10 Gyr (the Galactic disc)
MULTIPLICITY = ((0.1, 0.22), (0.3, 0.26), (1.0, 0.44), (3.0, 0.50), (12.0, 0.60), (20.0, 0.80))
STAGES = {0: "pre-main sequence (PARSEC label 0)", 1: "main sequence", 2: "subgiant", 3: "red giant branch",
          4: "core helium burning", 5: "core helium burning (blue loop)", 6: "early asymptotic giant branch"}

CENSUS = ("Kirkpatrick et al. 2024, ApJS 271, 55 (the 20 pc census, arXiv:2312.03639, ancillary table04.csv): main-"
          "sequence stars A-M with mass-derived Teff 2300 K or more")
DWARFS = "Mamajek's dwarf sequence (data/EEM_dwarf_UBVIJHK_colors_Teff.txt, Pecaut & Mamajek 2013): radius, mass"
COMPANIONS = ("companion fraction by primary mass, linear in log mass between (Msun, fraction) "
              + ", ".join(f"({m:g}, {f:g})" for m, f in MULTIPLICITY)
              + " (Duchene & Kraus 2013, ARA&A 51, 269, Table 1; Raghavan et al. 2010); mass ratio uniform "
              "(Raghavan et al. 2010)")
PARSEC = ("PARSEC v1.2S isochrones (Bressan et al. 2012; CMD 3.9, Kroupa IMF), [M/H] 0, log age 6.6-10.0 in steps of "
          "0.02, a constant star-formation rate over the last 10 Gyr (each isochrone weighted by the years it stands "
          "for); evolved = labels 2-6 (subgiant branch to early AGB) with log g 0 or more, weighted by the isochrone's "
          "IMF weight; radius from log L and log Teff")
ORBITS = ("orbits as tools/nonmesa_grid.py orbit() (libnm_detached): separation log-uniform 1.15-8 x the Roche-limited "
          "minimum, eccentricity 0 for half and up to 0.8 otherwise (0 below 3 d), 80% eclipsing or grazing")


def read_csv(path):
    return list(csv.DictReader(line for line in open(path) if not line.startswith("#")))


def multiplicity(mass):
    m, f = np.array(MULTIPLICITY).T
    return float(np.interp(np.log(mass), np.log(m), f))


def make_inputs(dat):
    """The isochrone points needed (labels 0-6) from a CMD 3.9 output file, as a small CSV."""
    keep = ("logAge", "Mini", "int_IMF", "Mass", "logL", "logTe", "logg", "label")
    rows, head = [], None
    for line in open(dat):
        if line.startswith("# Zini"):
            head = line[1:].split()
            continue
        if line.startswith("#") or not line.strip():
            continue
        v = dict(zip(head, line.split()))
        if int(v["label"]) <= 6:
            rows.append([v[k] for k in keep])
    with open(ISOCHRONE_FILE, "w") as f:
        f.write(f"# {PARSEC}. Labels 0-6 of a CMD 3.9 query (Gaia EDR3 YBC, A_V 0, imf_kroupa_orig, log age 6.6-10.0 "
                f"step 0.02, [M/H] 0), made by tools/deb_library.py inputs.\n")
        f.write(",".join(keep) + "\n")
        for r in rows:
            f.write(",".join(r) + "\n")
    print(ISOCHRONE_FILE, len(rows), "points")


def radius(logl, logte):
    return float(np.sqrt(10 ** logl) * (5772.0 / 10 ** logte) ** 2)  # L = R^2 T^4 (IAU nominal solar Teff 5772 K)


def isochrones():
    """{log age: points (dicts of floats) in order of initial mass} and the years each isochrone stands for."""
    iso = {}
    for r in read_csv(ISOCHRONE_FILE):
        iso.setdefault(round(float(r["logAge"]), 2), []).append({k: float(v) for k, v in r.items()})
    ages = np.array(sorted(iso))
    edges = np.concatenate([[ages[0] - 0.01], (ages[1:] + ages[:-1]) / 2, [ages[-1] + 0.01]])
    years = np.clip(10 ** edges[1:], 0, SFR_YEARS) - np.clip(10 ** edges[:-1], 0, SFR_YEARS)
    return iso, dict(zip(ages, years))


def at_mass(points, mini):
    """The isochrone interpolated at initial mass mini: Teff, radius, mass, log g, label (of the lower point)."""
    m = np.array([p["Mini"] for p in points])
    i = int(np.clip(np.searchsorted(m, mini), 1, len(m) - 1))
    a, b = points[i - 1], points[i]
    f = (mini - a["Mini"]) / (b["Mini"] - a["Mini"])
    v = {k: a[k] + f * (b[k] - a[k]) for k in ("logTe", "logL", "Mass", "logg")}
    return 10 ** v["logTe"], radius(v["logL"], v["logTe"]), v["Mass"], v["logg"], int(a["label"])


def keys_of(stage1, stage2, m1, m2, t1, t2, r1, r2, p, src):
    k = dict(generator="detached EB star", stage1=stage1, stage2=stage2, m1=float(f"{m1:.5g}"), m2=float(f"{m2:.5g}"),
             teff1=round(float(t1), 1), teff2=round(float(t2), 1), r1=float(f"{r1:.5g}"), r2=float(f"{r2:.5g}"),
             period=float(f"{p['period']:.8g}"), incl=float(f"{p['incl']:.6g}"), ecc=float(f"{p['ecc']:.5g}"),
             per0=float(f"{p['per0']:.5g}"), distance=10.0, mh=0.0, sources=src)
    return k


def named(family, keys, draw):
    name = f"libin_{family}_" + hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:14]
    return dict(family=family, definition=dict(name=name, **keys), draw=draw)


def main_sequence():
    census = [r for r in read_csv(CENSUS_FILE) if r["category"].startswith("MS_")
              and float(r["teff_from_mass"]) >= COOLEST]
    teff = np.array([float(r["teff_from_mass"]) for r in census])
    w = np.array([multiplicity(float(r["adopted_mass"])) for r in census])
    o = np.argsort(teff)
    teff, cdf = teff[o], (np.cumsum(w[o]) - w[o] / 2) / w.sum()
    seq = dwarf_sequence()
    m_low = host(COOLEST, seq)[1]
    mass_teff = lambda m: float(np.exp(np.interp(np.log(m), np.log(seq[:, 2]), np.log(seq[:, 0]))))  # noqa: E731
    jobs, seed = [], 20261216
    src = f"{CENSUS}; {DWARFS}; {COMPANIONS}; {ORBITS}"
    for row, u in enumerate(qmc.Sobol(6, scramble=True, seed=seed).random_base2(int(np.ceil(np.log2(N))))[:N]):
        t1 = float(np.interp(u[0], cdf, teff))
        r1, m1, _ = host(t1, seq)
        m2 = m1 * (m_low / m1 + u[1] * (1 - m_low / m1))
        t2 = mass_teff(m2)
        r2, m2, _ = host(t2, seq)
        p = orbit(m1, m2, r1, r2, u[2:6])
        jobs.append(named("debms", keys_of("main sequence", "main sequence", m1, m2, t1, t2, r1, r2, p, src),
                          dict(seed=seed, row=row)))
    return jobs


def evolved():
    iso, years = isochrones()
    segs, w = [], []
    for age, pts in iso.items():
        for a, b in zip(pts, pts[1:]):
            if a["label"] == b["label"] and 2 <= a["label"] <= 6 and min(a["logg"], b["logg"]) >= 0:
                segs.append((age, a, b))
                w.append((b["int_IMF"] - a["int_IMF"]) * years[age] * multiplicity(a["Mini"]))
    w = np.array(w)
    cdf = np.cumsum(w) / w.sum()
    jobs, seed = [], 20261217
    src = f"{PARSEC}; {COMPANIONS}; {ORBITS}"
    for row, u in enumerate(qmc.Sobol(7, scramble=True, seed=seed).random_base2(12)):
        i = int(np.searchsorted(cdf, u[0]))
        lo = cdf[i - 1] if i else 0.0
        age, a, b = segs[i]
        f = (u[0] - lo) / (cdf[i] - lo)
        v = {k: a[k] + f * (b[k] - a[k]) for k in ("Mini", "logTe", "logL", "Mass")}
        t1, r1, m1 = 10 ** v["logTe"], radius(v["logL"], v["logTe"]), v["Mass"]
        pts = [p for p in iso[age] if p["Mini"] <= v["Mini"]] + [a, b]
        pts = sorted({p["Mini"]: p for p in pts}.values(), key=lambda p: p["Mini"])
        m_low = pts[0]["Mini"]
        t2, r2, m2, _, label2 = at_mass(pts, v["Mini"] * (m_low / v["Mini"] + u[1] * (1 - m_low / v["Mini"])))
        p = orbit(m1, m2, r1, r2, u[2:6])
        if p["period"] > 3000 or r1 / r2 > MAX_RADIUS_RATIO:
            continue
        jobs.append(named("debevolved", keys_of(STAGES[int(a["label"])], STAGES[label2], m1, m2, t1, t2, r1, r2, p,
                                                src), dict(seed=seed, row=row, log_age=age)))
        if len(jobs) == N:
            break
    assert len(jobs) == N
    return jobs


def summary(jobs):
    out = {}
    for fam in ("debms", "debevolved"):
        d = [j["definition"] for j in jobs if j["family"] == fam]
        m = np.array([x["m1"] for x in d])
        bins = [0, 0.45, 0.8, 1.2, 2, 4, 8, 1e9]
        out[fam] = dict(primary_mass_msun={f"{lo:g}-{hi:g}": int(((m >= lo) & (m < hi)).sum())
                                           for lo, hi in zip(bins, bins[1:])},
                        primary_stage={s: sum(x["stage1"] == s for x in d) for s in sorted({x["stage1"] for x in d})},
                        primary_radius_over_30_rsun=int(sum(x["r1"] > 30 for x in d)),
                        median_primary_mass=float(np.median(m)))
    return out


def design():
    jobs = main_sequence() + evolved()
    assert len({j["definition"]["name"] for j in jobs}) == len(jobs) == 2 * N
    return dict(version=1, created=DATE, jobs=jobs, mix=summary(jobs),
                sources=dict(census=CENSUS, dwarfs=DWARFS, isochrones=PARSEC, companions=COMPANIONS, orbits=ORBITS,
                             star_formation=f"constant over the last {SFR_YEARS / 1e9:g} Gyr"),
                population_warning="Primaries (and so the number of templates of each kind) follow how common such "
                                   "binaries are per unit volume of the solar neighbourhood; orbits and inclinations "
                                   "are coverage (80% eclipsing), not occurrence rates. Intrinsic light at 10 pc: "
                                   "distance, dust and selection are the image maker's.")


if __name__ == "__main__":
    if sys.argv[1:2] == ["inputs"]:
        make_inputs(sys.argv[2])
        raise SystemExit
    from synthstar.tomlfile import table

    m = design()
    if sys.argv[1:2] == ["--dry"]:
        print(json.dumps(m["mix"], indent=1))
        raise SystemExit
    out = ROOT / f"data/library/deb_{DATE}.json"
    if out.exists() and json.loads(out.read_text()) != m:
        raise SystemExit(f"refusing to change existing manifest {out}")
    out.write_text(json.dumps(m, indent=1) + "\n")
    folder = ROOT / f"examples/stars/deb_{DATE}"
    folder.mkdir(parents=True, exist_ok=True)
    for fam in ("debms", "debevolved"):
        defs = [j["definition"] for j in m["jobs"] if j["family"] == fam]
        for start in range(0, len(defs), 16):
            text = "# Detached eclipsing binaries; primaries per unit volume (tools/deb_library.py).\n\n" + \
                "\n".join(s for d in defs[start:start + 16] for s in table("[[star]]", d))
            (folder / f"{fam}_{start // 16:03d}.toml").write_text(text)
    print(out, len(m["jobs"]), "design points", json.dumps(m["mix"]))
