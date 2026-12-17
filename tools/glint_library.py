"""Design of the glint library (libin_glint_*, 1024 glints), 2026-12-17.

Each glint is drawn as it occurs on the sky (per event), over the widest published ranges:
- orbit class: high (geostationary and above 30,000 km) 0.6, medium 0.2, low 0.2. Corbett et al. 2020 (shadow
  statistics) and Tanaka et al. 2025 (59 of 70 identified objects above 30,000 km) find most glints in high orbits;
  Corbett et al. 2023 say most are in low orbit. The shares are an assumption between the two (unresolved).
- angular speed and direction: high 10-20 arcsec/s eastward against the stars (position angle 90 +- 5 deg;
  geostationary 15 arcsec/s, Nir et al. 2021); medium 20-60 arcsec/s, any direction (derived for 20,000 km orbits);
  low 0.3-1 deg/s, any direction (derived for 550 km orbits).
- Earth's shadow radius around the antisolar point: 9, 14, 50 deg for high, medium, low (Corbett et al. 2020).
- flash FWHM: log-uniform 0.001-0.3 s (Karpov & Peloton 2022: 0.001-0.1 s; Nir et al. 2021: 0.1-0.3 s).
- brightness: the 0.5 s-equivalent magnitude (Tanaka et al. 2025's common scale: the flash's total light as a 0.5 s
  exposure) with N(<m) rising by 0.155 dex per mag (their 11-15.5 mag counts), over 6-17 mag; the peak follows from
  the width: peak_G = m_0.5 - 2.5 log10(0.5 s / (1.0645 FWHM)).
- repeats: 70% are tumbling sequences (Tanaka et al. 2025: 1,088 of 1,554); flashes per sequence log-normal with median
  9, 2-384 (Karpov & Peloton 2022: median 9, longest 384); period log-uniform 0.5-300 s (examples 1.83 s and 230 s);
  a sequence lasts at most one hour.
- flash-to-flash peak scatter 0.3 mag (assumption); steady reflected light 2-10 mag below the peak (at least 2-4 mag,
  ZTF; at least 4-6 mag, Mini-MegaTORTORA; Karpov & Peloton 2022).

    python tools/glint_library.py --dry    # print the mix
    python tools/glint_library.py          # write data/library/glint_20261217.json and the star files
"""
import json, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from synthstar.tomlfile import table  # noqa: E402

N, PER_FILE, SEED = 1024, 32, 20261217
TAG = "glint_20261217"
MANIFEST = REPO / "data/library" / f"{TAG}.json"
STARS = REPO / "examples/stars" / TAG
SOURCES = ("Corbett et al. 2020, 2023; Nir et al. 2021; Karpov & Peloton 2022; Tanaka et al. 2025; Tyson et al. 2024; "
           "design: tools/glint_library.py")
ORBITS = dict(high=(0.6, 9.0), medium=(0.2, 14.0), low=(0.2, 50.0))


def design():
    rng = np.random.default_rng(SEED)
    classes = rng.choice(list(ORBITS), N, p=[v[0] for v in ORBITS.values()])
    rows = []
    for i, oc in enumerate(classes):
        if oc == "high":
            rate, pa = rng.uniform(10, 20), (90 + rng.normal(0, 5)) % 360
        elif oc == "medium":
            rate, pa = rng.uniform(20, 60), rng.uniform(0, 360)
        else:
            rate, pa = 3600 * rng.uniform(0.3, 1.0), rng.uniform(0, 360)
        fwhm = 10 ** rng.uniform(-3, np.log10(0.3))
        b = 0.155 * np.log(10)  # N(<m) ~ exp(b m) on 6-17
        m05 = np.log(np.exp(b * 6) + rng.uniform() * (np.exp(b * 17) - np.exp(b * 6))) / b
        peak = m05 - 2.5 * np.log10(0.5 / (1.0645 * fwhm))
        if rng.uniform() < 0.7:
            period = 10 ** rng.uniform(np.log10(0.5), np.log10(300))
            n = int(np.clip(round(9 * np.exp(rng.normal(0, 1.0))), 2, 384))
            n = max(2, min(n, int(3600 // period) + 1))
        else:
            period, n = 0.0, 1
        rows.append(dict(name=f"libin_glint_{i:04d}", generator="glint", seed=SEED + i, peak_G=round(float(peak), 3),
                         fwhm_s=float(f"{fwhm:.4g}"), n_flashes=n, period_s=float(f"{period:.4g}"), flash_scatter_mag=0.3,
                         steady_below_mag=round(float(rng.uniform(2, 10)), 2), orbit_class=str(oc),
                         rate_arcsec_s=float(f"{rate:.4g}"), position_angle_deg=round(float(pa), 1),
                         shadow_radius_deg=ORBITS[oc][1], sources=SOURCES, m_05s_equivalent=round(float(m05), 3)))
    return rows


def summary(rows):
    a = lambda k: np.array([r[k] for r in rows], float)
    oc = [r["orbit_class"] for r in rows]
    n = a("n_flashes")
    print(f"{len(rows)} glints: " + ", ".join(f"{c} {oc.count(c)}" for c in ORBITS))
    print(f"single {int((n == 1).sum())}, sequences {int((n > 1).sum())} (flashes median {np.median(n[n > 1]):.0f}, max {n.max():.0f})")
    for k in ("fwhm_s", "peak_G", "m_05s_equivalent", "steady_below_mag"):
        print(f"{k}: " + " / ".join(f"{x:.3g}" for x in np.percentile(a(k), [0, 16, 50, 84, 100])))
    rows_est = np.where(n > 1, n * 11 + 2, 13)
    print(f"time rows: median {np.median(rows_est):.0f}, max {rows_est.max():.0f}; "
          f"flux about {rows_est.sum() * 1501 * 4 / 1e9:.2f} GB before compression")


if __name__ == "__main__":
    rows = design()
    summary(rows)
    if "--dry" in sys.argv:
        raise SystemExit
    if MANIFEST.exists():
        raise SystemExit(f"{MANIFEST} exists: not changed")
    MANIFEST.write_text(json.dumps(dict(about=__doc__, seed=SEED, n=N, stars=rows), indent=1))
    STARS.mkdir(parents=True, exist_ok=True)
    for f in range(N // PER_FILE):
        part = rows[f * PER_FILE:(f + 1) * PER_FILE]
        text = f"# Glint library {TAG} (Niall, 2026-12-17): design in data/library/{TAG}.json (tools/glint_library.py)\n\n"
        text += "\n".join(line for r in part for line in table("[[star]]", {k: v for k, v in r.items() if k != "m_05s_equivalent"}))
        (STARS / f"glint_{f:03d}.toml").write_text(text + "\n")
    print(f"wrote {MANIFEST.relative_to(REPO)} and {N // PER_FILE} files in {STARS.relative_to(REPO)}")
