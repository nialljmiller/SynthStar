#!/usr/bin/env python3
"""The star library: a grid of model stars covering what Gaia DR3 sees, as star files for make_stars.py.

    python tools/library_grid.py rr_lyrae                # -> queue/rr_lyrae_20261229_000.toml, _001, ... (50 stars each)
    python tools/library_grid.py rr_lyrae --check        # the grid and its counts; write nothing

RR Lyrae: Gaia DR3's RR Lyrae (vari_rrlyrae, I/358/vrrlyr) with G-band Fourier parameters, binned in period (2% wide,
the tolerance a model's period may differ from a star's) and [Fe/H] (0.25 dex), RRab (fundamental period only) and RRc
(first overtone only) apart; double-mode stars are left out. One model per cell with at least --min-stars stars, at
the cell's centre, with mass, X, Z and opacities from the recipe the Gaia variables use (gaia.rr_lyrae_recipe).
Since 2026-12-22 (design rr_lyrae_20261222, names lib_rrab_p*_fe*, lib_rrc_p*_fe*; review A3, A11, A1):
- [Fe/H] from each star's period and phi31 (RRab) or R21 (RRc) (gaia.rr_lyrae_feh), not Gaia DR3's own [M/H], which
  reads RRab ~0.4 dex too metal-rich and long-period RRab ~1 dex too metal-rich.
- RRab luminosity rises with period: the L at which Marconi et al. (2015) eq. 1 (fundamental period from L, M, Teff,
  Z) puts a star of this period, mass and Z at STRIP_FRACTION of the way from the fundamental blue edge (their Table 2)
  to the red edge (their eq. 4), kept between the recipe's L (M_G, the zero-age horizontal-branch level) and 0.2 dex
  above it (Marconi's evolved sequence 'C'). Before, every RRab of one [M/H] had one L, so long periods were reached
  only by cool models at RSP's red edge, which pulsated 2-3x too weakly (docs/ASSUMPTIONS.md). STRIP_FRACTION is
  CALIBRATED, not predicted: chosen so that Mac RSP models at 0.67-0.80 d match Gaia DR3's median G amplitude in their
  cells (mid-strip, 0.5, gave 0.84-0.86 mag against Gaia's 0.46; docs/LIBRARY.md). RRc keep the recipe's L.
Since 2026-12-29 (design rr_lyrae_20261229): RRc get RSP eddy viscosity RRC_EDDY_VISCOSITY (0.30; MESA's default,
kept for the RRab, is 0.25) and the names lib_rrc_am030_p*_fe*, so they cannot be mistaken for the 0.25 RRc of
rr_lyrae_20261222. Also CALIBRATED: built on Wren, the 189 RRc at 0.25 were 1.23x Gaia DR3's median G peak-to-peak in
their cells, and 8 test cells at the recipe L gave model/Gaia medians 1.18, 0.96, 0.80 and 0.57 at 0.25, 0.30, 0.35
and 0.45 (typical cell off by 24%, 18%, 32%, 76%); the spread between cells stays (long periods fall below Gaia), as
no single value can fix it (docs/ASSUMPTIONS.md). The RRab of rr_lyrae_20261229 are those of rr_lyrae_20261222:
same names and keys, so the built ones are reused.
A pilot (queue/rr_lyrae_20261222_000.toml) comes first: for each mode the cells nearest the corners, edge middles and centre of
the grid in period and [M/H], so failures anywhere in the grid show early. Then the rest, most-populated first, so the
stars most needed are built first.

Library stars are intrinsic: their distance is a label (10 pc); an observation gives them a distance and dust.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from synthstar import gaia, rsp  # noqa: E402
from synthstar.tomlfile import table  # noqa: E402

CACHE = REPO / "data" / "library" / "gaia_rrlyrae_fourier.ecsv"  # (was gaia_rrlyrae_all.ecsv, with no Fourier columns)
COLUMNS = ["Source", "PF", "P1O", "[M/H]", "phi31G", "e_phi31G", "R21G", "ptpG", "Gmagavg"]
DESIGN = "rr_lyrae_20261229"
# Marconi et al. 2015 (ApJ 808, 50) Table 2, sequence A (zero-age level): fundamental blue edge (K) against Z
FBE_Z = [0.0001, 0.0003, 0.0006, 0.001, 0.004, 0.008, 0.02]
FBE_T = [6850.0, 6950.0, 6950.0, 7050.0, 7050.0, 7050.0, 6950.0]
STRIP_FRACTION = 0.75  # calibrated on Gaia DR3 amplitudes (see the docstring)
L_ABOVE_FLOOR = 0.2  # dex: Marconi's sequence C (evolved, 0.2 dex above the zero-age level)
RRC_EDDY_VISCOSITY = 0.30  # RSP_alfam for RRc, calibrated on Gaia DR3 amplitudes (see the docstring); RRab keep 0.25
PERIOD_STEP = 1.02  # adjacent cells' periods differ by 2%
MH_STEP = 0.25
PER_FILE = 50


def gaia_rr_lyrae():
    """Gaia DR3's RR Lyrae: period columns, [M/H], amplitude (cached in data/library/)."""
    from astropy.table import Table
    from astroquery.vizier import Vizier

    if not CACHE.exists():
        import requests

        CACHE.parent.mkdir(parents=True, exist_ok=True)
        for server in ("vizier.cds.unistra.fr", "vizier.cfa.harvard.edu"):  # CDS answered 404 on 2026-12-22; CfA mirrors it
            try:
                cat = Vizier(row_limit=-1, columns=COLUMNS, timeout=900, vizier_server=server).get_catalogs("I/358/vrrlyr")
                break
            except requests.HTTPError as e:
                print(f"  VizieR {server}: {e}", flush=True)
        else:
            raise SystemExit("no VizieR server answered")
        cat[0].write(CACHE)
    t = Table.read(CACHE)
    missing = [c for c in COLUMNS if c not in t.colnames]
    if missing:
        raise SystemExit(f"{CACHE} lacks {missing}: move it aside and rerun to fetch them")
    return t


def column(t, name):
    c = t[name]
    return np.asarray(c.filled(np.nan) if hasattr(c, "filled") else c, float)


def rr_lyrae_grid(min_stars):
    """[(count, mode, period, mh)], most-populated cell first."""
    t = gaia_rr_lyrae()
    pf, p1, phi, r21 = column(t, "PF"), column(t, "P1O"), column(t, "phi31G"), column(t, "R21G")
    gaia_mh = column(t, "[M/H]")  # only stars Gaia gave a metallicity (its own check of the Fourier fit), as before
    cells = []
    for mode, period, single in (("RRab", pf, np.isfinite(pf) & ~np.isfinite(p1)),
                                 ("RRc", p1, np.isfinite(p1) & ~np.isfinite(pf))):
        mh = gaia.rr_lyrae_feh(mode, period, phi, r21)  # [Fe/H], Carretta et al. 2009 scale
        use = single & np.isfinite(gaia_mh) & np.isfinite(mh) & (mh >= gaia.FEH_RANGE[0]) & (mh <= gaia.FEH_RANGE[1]) & (period > 0)
        i_p = np.round(np.log(period[use]) / np.log(PERIOD_STEP)).astype(int)  # cell centres at PERIOD_STEP**i
        i_m = np.round(mh[use] / MH_STEP).astype(int)  # cell centres at MH_STEP * i
        cell, count = np.unique(np.c_[i_p, i_m], axis=0, return_counts=True)
        cells += [(int(n), mode, float(PERIOD_STEP ** ip), float(MH_STEP * im)) for (ip, im), n in zip(cell, count)
                  if n >= min_stars]
    return sorted(cells, key=lambda c: -c[0])


def pilot(cells):
    """For each mode, the cells nearest the 9 points (2%, 50%, 98% quantiles of log period) x (same of [M/H])."""
    chosen = []
    for mode in ("RRab", "RRc"):
        mine = [c for c in cells if c[1] == mode]
        log_p, mh = np.log([c[2] for c in mine]), np.array([c[3] for c in mine])
        for qp in (2, 50, 98):
            for qm in (2, 50, 98):
                d = (((log_p - np.percentile(log_p, qp)) / np.ptp(log_p)) ** 2
                     + ((mh - np.percentile(mh, qm)) / np.ptp(mh)) ** 2)
                cell = mine[int(np.argmin(d))]
                if cell not in chosen:
                    chosen.append(cell)
    return chosen


def write(path, cells, what):
    if path.exists():
        raise SystemExit(f"{path} exists: not overwritten")
    head = (f"# star library: RR Lyrae grid (tools/library_grid.py, design {DESIGN}), {what}; '# n' is the cell's Gaia "
            f"DR3 star count, [Fe/H] the cell's (Carretta et al. 2009 scale), L the luminosity rule's steps")
    lines = [head, ""]
    for n, mode, period, mh in cells:
        star, how = rr_lyrae_star(mode, period, mh)
        lines += [f"# n {n}; [Fe/H] {mh:+.2f}; {how}"] + table("[[star]]", star)
    path.write_text("\n".join(lines))


def log_teff_eq1(log_p, log_l, mass, z):
    """Marconi et al. 2015 eq. 1 solved for log Teff: log P_F = 11.347 + 0.860 log L - 0.58 log M - 3.43 log Teff
    + 0.024 log Z (P in d, L and M solar, Z the metal mass fraction)."""
    return (11.347 + 0.860 * log_l - 0.58 * np.log10(mass) + 0.024 * np.log10(z) - log_p) / 3.43


def strip_log_l(period, mass, z, f=STRIP_FRACTION):
    """log L at which a fundamental-mode star of this period, mass and Z sits at fraction f across Marconi et al.'s
    (2015) fundamental strip, Teff = FBE - f (FBE - FRE): blue edge FBE from Table 2 (zero-age level, interpolated in
    log Z), red edge eq. 4, log FRE = -0.084 log L - 0.012 log Z + 3.879. Bisection: eq. 1's Teff rises with L, the
    target Teff falls."""
    fbe = np.interp(np.log10(z), np.log10(FBE_Z), FBE_T)
    gap = lambda ll: log_teff_eq1(np.log10(period), ll, mass, z) - np.log10(  # noqa: E731
        fbe - f * (fbe - 10 ** (-0.084 * ll - 0.012 * np.log10(z) + 3.879)))
    lo, hi = 0.5, 3.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if gap(mid) < 0 else (lo, mid)
    return 0.5 * (lo + hi)


def rr_lyrae_star(mode, period, mh):
    """The star's TOML keys, and how its L was set."""
    r = gaia.rr_lyrae_recipe(mh)
    damping = f"_am{round(RRC_EDDY_VISCOSITY * 100):03d}" if mode == "RRc" else ""
    name = f"lib_{mode.lower()}{damping}_p{period:.4f}_fe{mh:+.2f}".replace(".", "").replace("+", "p").replace("-", "m")
    floor = float(np.log10(rsp.m_bol_to_lsun(r["M_G"])))  # the recipe's L (M_G, bolometric correction ~0)
    log_l, how = floor, f"L {10 ** floor:.1f} Lsun from M_G {r['M_G']:.2f} (RRc: no period term)"
    if mode == "RRab":
        mid = strip_log_l(period, r["mass"], r["z"])
        log_l = float(np.clip(mid, floor, floor + L_ABOVE_FLOOR))
        how = (f"log L at strip fraction {STRIP_FRACTION} {mid:.3f}, floor {floor:.3f} (M_G {r['M_G']:.2f}), cap "
               f"{floor + L_ABOVE_FLOOR:.3f} -> "
               f"{log_l:.3f}" + (" (floor)" if mid < floor else " (cap)" if mid > floor + L_ABOVE_FLOOR else ""))
    star = dict(name=name, generator="RR Lyrae", mode=mode, period=round(period, 5), L=round(10 ** log_l, 3),
                distance=10.0, z=round(r["z"], 7), mass=round(r["mass"], 3), hydrogen=round(r["x"], 5), kap=r["kap"])
    if mode == "RRc":
        star["eddy_viscosity"] = RRC_EDDY_VISCOSITY
    return star, how


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("family", choices=["rr_lyrae"])
    p.add_argument("--min-stars", type=int, default=5, help="Gaia stars a cell needs to get a model")
    p.add_argument("--out", type=Path, default=REPO / "queue", help=f"folder for {DESIGN}_NNN.toml (never overwritten)")
    p.add_argument("--check", action="store_true", help="print the grid; write nothing")
    a = p.parse_args()

    cells = rr_lyrae_grid(a.min_stars)
    n_stars = sum(c[0] for c in cells)
    print(f"{len(cells)} cells ({sum(c[1] == 'RRab' for c in cells)} RRab, {sum(c[1] == 'RRc' for c in cells)} RRc) "
          f"with >= {a.min_stars} Gaia stars each, holding {n_stars} stars")
    for n, mode, period, mh in cells[:10]:
        print(f"  {n:6d}  {mode:4s} P {period:.4f} d  [Fe/H] {mh:+.2f}")
    first = pilot(cells)
    print(f"pilot: {len(first)} cells across the grid: " + ", ".join(f"{m} {p:.3f} d {h:+.2f}" for _, m, p, h in first))
    if a.check:
        return
    a.out.mkdir(parents=True, exist_ok=True)
    write(a.out / f"{DESIGN}_000.toml", first, f"the pilot: {len(first)} cells across the grid")
    rest = [c for c in cells if c not in first]
    for f in range(0, len(rest), PER_FILE):
        write(a.out / f"{DESIGN}_{f // PER_FILE + 1:03d}.toml", rest[f:f + PER_FILE],
              f"cells {f + 1}-{min(f + PER_FILE, len(rest))} of the {len(rest)} after the pilot, most-populated first")
    print(f"wrote the pilot and {(len(rest) + PER_FILE - 1) // PER_FILE} star files to {a.out}")


if __name__ == "__main__":
    main()
