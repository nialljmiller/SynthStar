"""Design of the glint library (libin_glint_*, 1024 glints), 2026-12-17: physical model (synthstar/glints.py).

Physical quantities drawn per object (ranges: widest plausible; most are assumptions, marked):
- orbit class shares among the kept glints: low 0.45, medium 0.45, high 0.10. Vasquez Soto (2024, UNC PhD thesis,
  ch. 2) fitted orbits to 1,176 Evryscope glint tracklets: low (below 2,000 km) 40.3%, medium (2,000-35,786 km) 51.1%,
  geostationary belt and above 8.6%; his 2-minute exposures miss many fast low-orbit objects, and Argus's short
  exposures will not, so low is set above the measured 40%.
- altitude: low 400-2,000 km (log-uniform); medium 75% lower (2,000-8,000 km, log-uniform) and 25% upper
  (20,000-35,000 km), since the thesis finds most medium-orbit glints in lower MEO, few up to ~25,000 km and a second
  group near the top of MEO (split assumed from its text); high 10% in the geostationary belt (35,786 km), 90% above it
  (36,000-100,000 km, log-uniform), since 103 of his 113 high orbits lie above the belt.
- range: slant range from the altitude at an elevation drawn uniform in sin(elevation) between 20 and 90 deg.
- motion: geostationary belt 10-20 arcsec/s eastward against the stars (position angle 90 +- 5 deg; geostationary
  15 arcsec/s, Nir et al. 2021); every other object: transverse speed 0.3-1 x its circular orbital speed at that
  altitude, over the range, any direction.
- Earth's shadow radius around the antisolar point: arcsin(R_earth / (R_earth + altitude)), which gives Corbett et
  al. 2020's 50, 14 and 9 deg for low orbit, 20,000 km and the geostationary belt.
- facet: area 0.001-30 m2 (log-uniform: debris fragment to solar-panel section); specular reflectivity 0.05-0.95
  (cover glass to metal foil); RMS slope error 0.001-0.1 rad (log-uniform: optically flat glass to crinkled foil);
  incidence 0-80 deg.
- tumble: period 0.5-300 s (log-uniform; measured examples 1.83 s and 230 s, Karpov & Peloton 2022, Nir et al. 2021);
  spin axis isotropic (sweep factor = sine of a random angle); phase uniform.
- observer's place in the beam: uniform over the beam's footprint out to 3.72 sigma (where the flash is 7.5 mag down).
- body: cross-section 1-30 x the facet (log-uniform), geometric albedo 0.05-0.3, phase angle 20-160 deg.
Kept: glints whose brightest flash has a 0.5 s-equivalent magnitude (its total light as a 0.5 s exposure; Tanaka et al.
2025's scale) of 17 or brighter (Argus's single-exposure limit is about 14.4 on that scale).

The result is compared with what surveys measured (printed): flash widths 0.001-0.3 s (Karpov & Peloton 2022; Nir et
al. 2021), native peaks 4-16 mag (ZTF, W-FAST, Tomo-e), 70% in multiple-flash sequences (Tanaka et al. 2025), median 9
flashes per 30 s track for tracks of 5 or more (ZTF), steady light 2-6 mag or more below the flash (Karpov & Peloton
2022), counts rising by 0.155 dex per mag in 0.5 s-equivalent magnitude between 11 and 15.5 (Tanaka et al. 2025).

    python tools/glint_library.py --dry    # design and comparison only
    python tools/glint_library.py          # also write data/library/glint_20261217.json and the star files
"""
import json, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from synthstar import glints  # noqa: E402
from synthstar.tomlfile import table  # noqa: E402

N, PER_FILE, SEED = 1024, 32, 20261217
TAG = "glint_20261217"
MANIFEST = REPO / "data/library" / f"{TAG}.json"
STARS = REPO / "examples/stars" / TAG
SOURCES = ("Vasquez Soto 2024 (PhD thesis, UNC); Corbett et al. 2020, 2023; Nir et al. 2021; Karpov & Peloton 2022; Tanaka et al. 2025; Fankhauser et al. "
           "2023; design: tools/glint_library.py")
SHARES = dict(low=0.45, medium=0.45, high=0.10)
R_EARTH, GM_EARTH, GEO_ALT = 6371.0, 398600.4, 35786.0  # km, km3/s2, km
M05_LIMIT = 17.0
FACET_M2, FACET_Q = (0.001, 30.0), float(sys.argv[sys.argv.index("--q") + 1]) if "--q" in sys.argv else 1.0  # N(>area) ~ area^-q; q = 1 reproduces the Tomo-e count slope (printed comparison)
SPIN_S = (float(sys.argv[sys.argv.index("--spin-min") + 1]) if "--spin-min" in sys.argv else 0.5, 300.0)
GLINT_FWHM_S, GLINT_ABOVE_STEADY = 0.5, 2.0  # what surveys count as a glint: a flash this short and this far above the steady light
SUN_G = -26.91  # the Sun's G at 1 AU from the atmosphere grid (synthstar.glints.sun_at_earth)


def logu(rng, lo, hi):
    return float(10 ** rng.uniform(np.log10(lo), np.log10(hi)))


def draw(rng, oc):
    if oc == "low":
        alt = logu(rng, 400, 2000)
    elif oc == "medium":
        alt = logu(rng, 2000, 8000) if rng.uniform() < 0.75 else rng.uniform(20000, 35000)
    else:
        alt = GEO_ALT if rng.uniform() < 0.10 else logu(rng, 36000, 100000)
    el = np.arcsin(rng.uniform(np.sin(np.radians(20)), 1.0))
    r = R_EARTH + alt
    rng_km = float(np.sqrt(r ** 2 - (R_EARTH * np.cos(el)) ** 2) - R_EARTH * np.sin(el))
    if alt == GEO_ALT:
        rate, pa = rng.uniform(10, 20), (90 + rng.normal(0, 5)) % 360
    else:
        v = rng.uniform(0.3, 1.0) * np.sqrt(GM_EARTH / r)
        rate, pa = v / rng_km * 206265.0, rng.uniform(0, 360)
    shadow = float(np.degrees(np.arcsin(R_EARTH / r)))
    lo, hi = FACET_M2
    facet = float((lo ** -FACET_Q - rng.uniform() * (lo ** -FACET_Q - hi ** -FACET_Q)) ** (-1 / FACET_Q))
    return dict(facet_area_m2=facet, reflectivity=rng.uniform(0.05, 0.95), roughness_rad=logu(rng, 0.001, 0.1),
                incidence_deg=rng.uniform(0, 80), offset_sigma=3.72 * np.sqrt(rng.uniform()),
                spin_period_s=logu(rng, *SPIN_S), spin_phase=rng.uniform(), sweep_factor=np.sqrt(1 - rng.uniform() ** 2),
                body_area_m2=facet * logu(rng, 1, 30), albedo=rng.uniform(0.05, 0.3), phase_deg=rng.uniform(20, 160),
                range_km=rng_km, orbit_class=oc, rate_arcsec_s=rate, position_angle_deg=pa, shadow_radius_deg=shadow)


def light_curve(p):
    keys = [k for k in p if k not in ("orbit_class", "position_angle_deg", "shadow_radius_deg")]
    found = glints.derived(**{k: p[k] for k in keys})
    if found is None:
        return None
    t, rel, sig_t, _, peak, steady = found
    peak_g = SUN_G - 2.5 * np.log10(peak + steady)
    m05 = SUN_G - 2.5 * np.log10(peak * np.sqrt(2 * np.pi) * sig_t / 0.5)
    return dict(t=t, rel=rel, fwhm=glints.FWHM_SIGMA * sig_t, peak_G=peak_g, m05=m05,
                steady_below=-2.5 * np.log10(steady / peak))


def design():
    rng = np.random.default_rng(SEED)
    want = {oc: int(round(N * s)) for oc, s in SHARES.items()}
    want["low"] += N - sum(want.values())
    rows, tried = [], {oc: 0 for oc in SHARES}
    for oc in SHARES:
        got = 0
        while got < want[oc]:
            p = draw(rng, oc); tried[oc] += 1
            lc = light_curve(p)
            if lc is None or lc["m05"] > M05_LIMIT or lc["fwhm"] > GLINT_FWHM_S or lc["steady_below"] < GLINT_ABOVE_STEADY:
                # no flash on this pass, too faint, or not a glint (a slow brightening of a satellite)
                continue
            got += 1
            rows.append(dict(p=p, lc=lc))
    out = []
    for i, r in enumerate(rows):
        p = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r["p"].items()}
        out.append(dict(name=f"libin_glint_{i:04d}", generator="glint", **{k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in p.items()},
                        sources=SOURCES))
    return out, rows, tried


def compare(rows, tried):
    lc = [r["lc"] for r in rows]
    a = lambda k: np.array([x[k] for x in lc], float)
    n = np.array([x["t"].size for x in lc])
    in30 = np.array([np.sum(np.abs(x["t"]) <= 15) for x in lc])
    pct = lambda v: " / ".join(f"{x:.3g}" for x in np.percentile(v, [0, 16, 50, 84, 100]))
    print("kept / drawn: " + ", ".join(f"{oc} {sum(r['p']['orbit_class'] == oc for r in rows)} / {tried[oc]}" for oc in tried))
    print(f"flash FWHM (s) min/16/50/84/max: {pct(a('fwhm'))}   [measured 0.001-0.3]")
    print(f"peak G: {pct(a('peak_G'))}   [measured native peaks 4-16]")
    print(f"0.5 s-equivalent mag: {pct(a('m05'))}")
    det = np.array([np.sum((np.abs(x["t"]) <= 30) & (x["rel"] >= 10 ** -0.8)) for x in lc])
    print(f"multiple flashes (all kept): {np.mean(n > 1):.2f}; within 2 mag of the brightest and 60 s: {np.mean(det > 1):.2f}"
          f"   [Tomo-e 0.70]; flashes: {pct(n)}")
    sel = in30 >= 5
    print(f"flashes within a 30 s track, tracks of >= 5: median {np.median(in30[sel]) if sel.any() else float('nan'):.0f}, "
          f"max {in30.max()}   [ZTF median 9, longest 384]")
    print(f"steady light below the peak (mag): {pct(a('steady_below'))}   [measured at least 2-6]")
    m = a("m05")
    lo, hi = np.sum(m <= 11), np.sum(m <= 15.5)
    print(f"N(<15.5) / N(<11) = {hi}/{lo} = {hi / max(lo, 1):.1f}   [Tomo-e about 5, i.e. 0.155 dex per mag]")
    for oc in SHARES:
        sel = np.array([r["p"]["orbit_class"] == oc for r in rows])
        print(f"  {oc}: FWHM median {np.median(a('fwhm')[sel]):.3g} s, peak G median {np.median(a('peak_G')[sel]):.2f}, "
              f"multiple {np.mean(n[sel] > 1):.2f}")
    rows_t = np.array([x["t"].size * 13 for x in lc])
    print(f"time rows: median {np.median(rows_t):.0f}, max {rows_t.max()}; flux about {rows_t.sum() * 1501 * 4 / 1e9:.2f} GB before compression")


if __name__ == "__main__":
    stars, rows, tried = design()
    compare(rows, tried)
    if "--dry" in sys.argv:
        raise SystemExit
    if MANIFEST.exists():
        raise SystemExit(f"{MANIFEST} exists: not changed")
    MANIFEST.write_text(json.dumps(dict(about=__doc__, seed=SEED, n=N, stars=stars), indent=1))
    STARS.mkdir(parents=True, exist_ok=True)
    for f in range(N // PER_FILE):
        text = f"# Glint library {TAG} (Niall, 2026-12-17): design in data/library/{TAG}.json (tools/glint_library.py)\n\n"
        text += "\n".join(line for r in stars[f * PER_FILE:(f + 1) * PER_FILE] for line in table("[[star]]", r))
        (STARS / f"glint_{f:03d}.toml").write_text(text + "\n")
    print(f"wrote {MANIFEST.relative_to(REPO)} and {N // PER_FILE} files in {STARS.relative_to(REPO)}")
