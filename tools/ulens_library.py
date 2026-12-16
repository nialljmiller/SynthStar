#!/usr/bin/env python3
"""Design of the microlensing library with ordinary stars as sources (libin_ulens_*): the mix of source stars is the
population PER UNIT VOLUME (a volume-complete census of the solar neighbourhood), not counts from a magnitude-limited
survey; the event parameters are those of the 2026-12-15 microlensing library (tools/nonmesa_grid.py parametrics()).

    python tools/ulens_library.py inputs <Kirkpatrick table04.csv> <PARSEC isochrone .dat>   # once: the two input files
    python tools/ulens_library.py            # writes data/library/ulens_<date>.json and examples/stars/ulens_<date>/*.toml

Why: the libin_microlensing sources are MESA templates chosen by Gaia BP-RP only (median absolute G about -0.1, mostly
giants), so placed at distances drawn from the Galaxy's star density they come out far too bright. Here each source is
a star from the atmosphere grid of a given type, temperature, log g and radius, at 10 pc (as the flare-star hosts).

The image maker draws a distance for each template from the Juric et al. 2008 density along the line of sight and keeps
it only if the event is detectable, so the number of templates per type follows how common each type is per unit volume
(MIX below). Within a type: main-sequence temperatures follow the census's own temperatures (inverse of their cumulative
distribution, linear between census values, so continuous); subgiants and giants are points along a PARSEC isochrone,
weighted by the number of stars there (the isochrone's IMF weight). Event parameters: a scrambled Sobol sample per type
over the ranges of parametrics() (tE log 0.01-500 d, u0 log 0.001-3, rho 0 for 25% else log 1e-5-0.1, fs log 0.01-1).
"""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from flare_library import dwarf_sequence, host  # noqa: E402  (Mamajek's dwarf sequence: radius, mass, log g)
from nonmesa_grid import logspan  # noqa: E402

DATE = "20261216"
N = 1024  # as the libin_microlensing design (1024 points of parametrics())
CENSUS_FILE = ROOT / "data/library/ulens_census_20pc.csv"
ISOCHRONE_FILE = ROOT / "data/library/ulens_parsec_evolved.csv"

CENSUS = ("Kirkpatrick et al. 2024, ApJS 271, 55 (the 20 pc census, arXiv:2312.03639, ancillary table04.csv): every "
          "object within 20 pc; masses as adopted there, temperatures from those masses on Mamajek's dwarf sequence")
EVOLVED = dict(
    giant=dict(share=20 / (4946 + 20),
               source="Golovin et al. 2023, A&A 670, A19 (CNS5, 25 pc, complete to absolute G 19.7): 20 red giants "
                      "among 4946 main-sequence stars, 264 white dwarfs and 701 brown dwarfs; giants per non-white-dwarf "
                      "star 20 / 4966 = 0.40%; cross-check Reyle et al. 2021 (10 pc): no giant within 10 pc"),
    subgiant=dict(share=4 / 354,
                  source="Reyle et al. 2021, A&A 650, A201 (10 pc): 4 subgiants (beta Hyi, mu Her Aa, delta Pav, "
                         "delta Eri) among 354 stars of types A-M (Table 3: 4 A, 8 F, 18 G, 38 K, 249 M, the Sun, and "
                         "36 possible M companions without a spectral type) = 1.13%"),
)
PARSEC = ("PARSEC v1.2S isochrone (Bressan et al. 2012; CMD 3.9), [M/H] 0, log age 9.5 (3.2 Gyr); subgiants = label 2 "
          "(subgiant branch), giants = labels 3-4 (red giant branch below log g 0 excluded, core helium burning); "
          "weighted by the isochrone's IMF weight (Kroupa); radius from log L and log Teff")
DWARFS = "Mamajek's dwarf sequence (data/EEM_dwarf_UBVIJHK_colors_Teff.txt, Pecaut & Mamajek 2013): radius, mass, log g"
TYPES = ("MS_F", "MS_G", "MS_K", "MS_M", "subgiant", "giant")
COOLEST = 2300.0  # K: below M9.5V (Mamajek 2350 K): L, T, Y dwarfs (brown dwarfs and the lowest-mass stars) excluded


def boundaries(seq_txt=ROOT / "data/EEM_dwarf_UBVIJHK_colors_Teff.txt"):
    """Teff boundaries between spectral classes: halfway between the last subtype of one class and the first of the
    next on Mamajek's sequence (A9.5V/F0V, F9.5V/G0V, G9V/K0V, K9V/M0V)."""
    rows = []
    for line in seq_txt.read_text().splitlines()[23:]:
        if line.startswith("#"):
            break
        f = line.split()
        rows.append((f[0][0], float(f[1])))
    out = {}
    for (c1, t1), (c2, t2) in zip(rows, rows[1:]):
        if c1 != c2 and c2 in "FGKM":
            out[c2] = (t1 + t2) / 2
    return out  # first Teff of a class from above: {'F': upper Teff of F, ...}


def classify(teff, edges):
    if teff >= edges["F"]:
        return "A"
    for c, nxt in (("F", "G"), ("G", "K"), ("K", "M")):
        if teff >= edges[nxt]:
            return c
    return "M"


# ---------------------------------------------------------------- inputs (run once; their output is committed)
def make_inputs(table04, parsec):
    """Write CENSUS_FILE (each 20 pc object: name, spectral type, adopted mass, category) and ISOCHRONE_FILE (the PARSEC
    points used) from the downloaded files."""
    seq = dwarf_sequence()  # Teff, R, M rising in Teff
    m_of = seq[np.argsort(seq[:, 2])]
    edges = boundaries()
    rows = []
    for r in csv.DictReader(open(table04)):
        if r["#CompsOnThisRow"] != "1":  # system rows; their components have their own rows
            continue
        name, sp = r["DefaultName"].lstrip("-"), (r["SpecTypeOpt"].strip() or r["SpecTypeNIR"].strip())
        plx = float(r["Parallax (mas)"]) if r["Parallax (mas)"].strip() else None
        mass = float(r["AdoptedInitialMass (Msun)"])
        note = r["AdoptedInitialMassNote"]
        teff = ""
        if plx is not None and plx < 50:
            cat = "beyond 20 pc"
        elif note.startswith("wd") or sp[:1] == "D" or sp.lower().startswith("wd"):
            cat = "white dwarf"
        elif sp[:1] in ("L", "T", "Y") or mass <= 0:  # mass -999: brown dwarfs whose mass the census gives via Teff
            cat = "L/T/Y dwarf"
        elif "III" in sp or re.search(r"\bII\b|\dII\b", sp):
            cat = "giant (spectral type)"
        elif "IV" in sp and "IV-V" not in sp:
            cat = "subgiant (spectral type)"
        else:
            t = float(np.exp(np.interp(np.log(mass), np.log(m_of[:, 2]), np.log(m_of[:, 0]))))
            teff = round(t, 1)
            cat = "L/T/Y dwarf" if t < COOLEST else "MS_" + classify(t, edges)
        rows.append(dict(name=name, spectral_type=sp, adopted_mass=mass, teff_from_mass=teff, category=cat))
    with open(CENSUS_FILE, "w") as f:
        f.write(f"# {CENSUS}.\n# category: white dwarf, L/T/Y dwarf (or mass-derived Teff below {COOLEST:g} K), giant / "
                "subgiant by luminosity class III (or II) / IV (not IV-V) in the spectral type, beyond 20 pc (parallax "
                "below 50 mas), else main sequence by the mass-derived Teff (classes split halfway between Mamajek's "
                "subtypes). Made by tools/ulens_library.py inputs.\n")
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    head = None
    keep = []
    for line in open(parsec):
        if line.startswith("#"):
            if "Zini" in line:
                head = line[1:].split()
            continue
        v = dict(zip(head, line.split()))
        if abs(float(v["logAge"]) - 9.5) < 1e-6 and int(v["label"]) in (2, 3, 4):
            keep.append({k: v[k] for k in ("MH", "logAge", "Mini", "int_IMF", "Mass", "logL", "logTe", "logg", "label",
                                            "Gmag")})
    with open(ISOCHRONE_FILE, "w") as f:
        f.write(f"# {PARSEC}. Points of labels 2-4 at log age 9.5 from a CMD 3.9 query (Gaia EDR3 magnitudes, A_V 0, "
                "Kroupa IMF), made by tools/ulens_library.py inputs.\n")
        w = csv.DictWriter(f, fieldnames=list(keep[0]))
        w.writeheader()
        w.writerows(keep)
    print(CENSUS_FILE, len(rows), "objects;", ISOCHRONE_FILE, len(keep), "points")


def read_csv(path):
    return list(csv.DictReader(line for line in open(path) if not line.startswith("#")))


# ---------------------------------------------------------------- the mix
def mix():
    """Number of templates per type (exact, largest remainder) and the shares behind them."""
    census = read_csv(CENSUS_FILE)
    counts = {t: sum(r["category"] == t for r in census) for t in ("MS_F", "MS_G", "MS_K", "MS_M")}
    dwarf_share = 1 - sum(e["share"] for e in EVOLVED.values())
    share = {t: dwarf_share * c / sum(counts.values()) for t, c in counts.items()}
    share.update({t: e["share"] for t, e in EVOLVED.items()})
    exact = {t: N * share[t] for t in TYPES}
    n = {t: int(np.floor(v)) for t, v in exact.items()}
    for t in sorted(TYPES, key=lambda t: exact[t] - n[t], reverse=True)[:N - sum(n.values())]:
        n[t] += 1
    every = {}
    for r in census:
        every[r["category"]] = every.get(r["category"], 0) + 1
    return n, share, counts, every


def segments(points):
    """(weights, pairs) of the isochrone segments between neighbouring points of the same label; weight = the number
    of stars between them (difference of int_IMF)."""
    w, pairs = [], []
    for a, b in zip(points, points[1:]):
        if a["label"] == b["label"]:
            w.append(float(b["int_IMF"]) - float(a["int_IMF"]))
            pairs.append((a, b))
    w = np.array(w)
    return np.cumsum(w) / w.sum(), pairs


def on_isochrone(u, cdf, pairs):
    """Star at quantile u of the number of stars along the isochrone: Teff, log g, radius (Rsun), mass, label."""
    i = int(np.searchsorted(cdf, u))
    lo = cdf[i - 1] if i else 0.0
    f = (u - lo) / (cdf[i] - lo)
    a, b = pairs[i]
    v = {k: float(a[k]) + f * (float(b[k]) - float(a[k])) for k in ("logTe", "logg", "logL", "Mass")}
    teff = 10 ** v["logTe"]
    radius = np.sqrt(10 ** v["logL"]) * (5772.0 / teff) ** 2  # L = R^2 T^4 (IAU nominal solar Teff 5772 K)
    return float(teff), float(v["logg"]), float(radius), float(v["Mass"]), int(a["label"])


def design():
    n, share, counts, every = mix()
    census = read_csv(CENSUS_FILE)
    iso = read_csv(ISOCHRONE_FILE)
    seq = dwarf_sequence()
    jobs = []
    for k, t in enumerate(TYPES):
        u = qmc.Sobol(5, scramble=True, seed=20261216 + k).random_base2(int(np.ceil(np.log2(n[t]))))[:n[t]]
        if t.startswith("MS_"):
            teffs = np.sort([float(r["teff_from_mass"]) for r in census if r["category"] == t])
            q = (np.arange(len(teffs)) + 0.5) / len(teffs)
        else:
            pts = [p for p in iso if (p["label"] == "2") == (t == "subgiant") and float(p["logg"]) >= 0]
            cdf, pairs = segments(pts)
        for row, (us, ut, uu, ur, uf) in enumerate(u):
            if t.startswith("MS_"):
                teff = float(np.interp(us, q, teffs))  # inverse of the census's cumulative Teff distribution
                radius, mass, logg = host(teff, seq)
                src = f"{CENSUS}; {DWARFS}"
            else:
                teff, logg, radius, mass, label = on_isochrone(us, cdf, pairs)
                src = PARSEC + "; mix: " + EVOLVED[t]["source"]
            keys = dict(generator="microlensing star", source_type=t, teff=round(teff, 1), logg=round(logg, 3), mh=0.0,
                        radius_rsun=float(f"{radius:.5g}"), tE=float(f"{logspan(ut, 0.01, 500):.6g}"),
                        u0=float(f"{logspan(uu, 0.001, 3):.6g}"),
                        rho=0.0 if ur < 0.25 else float(f"{logspan((ur - 0.25) / 0.75, 1e-5, 0.1):.6g}"),
                        fs=float(f"{logspan(uf, 0.01, 1):.6g}"), sources=src)
            name = "libin_ulens_" + hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:14]
            jobs.append(dict(family="ulens", definition=dict(name=name, **keys),
                             draw=dict(source_type=t, seed=20261216 + k, row=row), source_mass_msun=round(mass, 4)))
    assert len({j["definition"]["name"] for j in jobs}) == len(jobs) == N
    return dict(
        version=1, created=DATE, jobs=jobs,
        mix=dict(templates=n, share_per_unit_volume={t: round(s, 6) for t, s in share.items()},
                 main_sequence_census_counts=counts, census_categories=every, census=CENSUS,
                 evolved={t: e["source"] for t, e in EVOLVED.items()}, isochrone=PARSEC,
                 excluded=dict(
                     white_dwarfs="not ordinary sources (no white-dwarf atmospheres in the grid; 160 of the 20 pc "
                                  "census, 264 of CNS5); excluded",
                     brown_dwarfs="L, T and Y dwarfs (and mass-derived Teff below 2300 K): outside the atmosphere grid "
                                  "(coolest 2000 K) and absolute G 15 or fainter, never detectable at the distances drawn; excluded",
                     A_stars="A-type dwarfs (16 in the 20 pc census, 0.6% of its A-M dwarfs) are not one of the source "
                             "types asked for (MS_F, MS_G, MS_K, MS_M, subgiant, giant); excluded, the other shares "
                             "renormalised",
                     agb="asymptotic giant branch (PARSEC labels 7-8) excluded: long-period variables, not quiet sources")),
        detectability_note="Most M dwarfs are too faint to be seen at the distances the image maker draws from the "
                           "Juric et al. 2008 density, so it will discard many of these templates. ESTIMATE (not the image "
                           "maker's rule): with distances 10 pc-30 kpc weighted by the Juric et al. 2008 density x d^2 "
                           "along l 33.4, b +38.7, no dust, an event counted as detectable when its peak Argus rho is "
                           "brighter than 16 (19) and it brightens by at least 0.1 mag, 4.4% (13%) of draws are "
                           "detectable: MS_M 0.6% (4.6%), MS_K 9% (32%), MS_G 20% (57%), MS_F 33% (66%), subgiants 51% "
                           "(73%), giants 68% (75%); 22% of the templates (those whose blend or impact parameter gives "
                           "less than 0.1 mag) are never detectable.",
        population_warning="The number of templates per type is the share per unit volume of the solar neighbourhood "
                           "(not a magnitude-limited count); event parameters are coverage (the ranges of "
                           "nonmesa_grid.parametrics()), not event rates. Intrinsic light at 10 pc: distance, dust and "
                           "selection are the image maker's.")


if __name__ == "__main__":
    if sys.argv[1:2] == ["inputs"]:
        make_inputs(*sys.argv[2:4])
        raise SystemExit
    from synthstar.tomlfile import table

    m = design()
    out = ROOT / f"data/library/ulens_{DATE}.json"
    if out.exists() and json.loads(out.read_text()) != m:
        raise SystemExit(f"refusing to change existing manifest {out}")
    out.write_text(json.dumps(m, indent=1) + "\n")
    folder = ROOT / f"examples/stars/ulens_{DATE}"
    folder.mkdir(parents=True, exist_ok=True)
    defs = [j["definition"] for j in m["jobs"]]
    for start in range(0, len(defs), 32):
        text = "# Microlensing of ordinary stars; templates per type = share per unit volume.\n\n" + \
            "\n".join(s for d in defs[start:start + 32] for s in table("[[star]]", d))
        (folder / f"ulens_{start // 32:03d}.toml").write_text(text)
    print(out, len(defs), "design points", json.dumps(m["mix"]["templates"]))
