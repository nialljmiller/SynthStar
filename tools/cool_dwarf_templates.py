#!/usr/bin/env python3
"""Constant-star templates for M dwarfs: atmosphere-grid spectra along the main sequence from K7V to M9.5V, so field
stars redder than the MESA tracks reach (BP-RP about 2.46, the end of dust.py's old colour grid) get a dwarf spectrum of
their own colour instead of the reddest track spectrum.

    python tools/cool_dwarf_templates.py            # -> data/cool_dwarf_templates.h5 (read by synthstar.seds.Templates)

Each template: Teff from TEFF_MIN to TEFF_MAX every TEFF_STEP K; radius and mass interpolated (in log) in Teff along
Mamajek's dwarf sequence (data/EEM_dwarf_UBVIJHK_colors_Teff.txt, version 2022.04.16; Pecaut & Mamajek 2013), log g
from them; [M/H] = 0; the surface spectrum from the atmosphere grid of config.toml [colors] stellar_atm
(binary.surface_sed; below 3,500 K it needs the BT-Settl extension, tools/extend_atmosphere_grid.py, and the tool
refuses a grid that does not reach TEFF_MIN), times (R / 10 pc)^2. G, BP and RP are synthetic (binary.vega_mag, as the
MESA tracks' mag/G, mag/Gbp, mag/Grp to 0.004 mag), so a star is matched to the spectrum whose own BP-RP is its colour.
The file has the layout of a track's seds.h5 (wavelength, flux at 10 pc, mag/, model/), minus the Argus and SDSS
magnitudes, and is not named *_sed so the evolved-binary tools that glob runs/*_sed/ do not take it for a track.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from synthstar import binary  # noqa: E402
from synthstar import config as C  # noqa: E402
from synthstar.history import atmosphere_cube  # noqa: E402

TEFF_MIN, TEFF_MAX, TEFF_STEP = 2350.0, 4100.0, 10.0  # K: M9.5V to K7V (the coolest dwarf with a tabulated mass to
#                                                       the first row the MESA solar tracks cover)
OUT = C.DATA / "cool_dwarf_templates.h5"
PC10_CM = 3.0857e19


def dwarf_sequence():
    """(Teff, R/Rsun, M/Msun, Bp-Rp) of Mamajek's dwarf sequence where all four are tabulated, by Teff."""
    rows = []
    for line in (C.DATA / "EEM_dwarf_UBVIJHK_colors_Teff.txt").read_text().splitlines()[23:]:
        if line.startswith("#"):
            break
        f = line.split()
        teff, r, bprp, m = f[1], f[6], f[11], f[-2]
        if "..." in (r, bprp, m) or "....." in (r, bprp, m):
            continue
        rows.append((float(teff), float(r), float(m), float(bprp)))
    return np.array(sorted(rows))


def grid_sha256():
    path = Path(C.colors_path("stellar_atm")) / "flux_cube.bin"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return str(path.parent), h.hexdigest()


def main():
    import h5py

    teff_grid, wave = atmosphere_cube()[0], atmosphere_cube()[3]
    if teff_grid[0] > TEFF_MIN:
        raise SystemExit(f"the atmosphere grid {C.colors_path('stellar_atm')} starts at {teff_grid[0]:.0f} K, above "
                         f"{TEFF_MIN:.0f} K: point config.toml [colors] stellar_atm at a grid extended to cool stars")
    seq = dwarf_sequence()
    teff = np.arange(TEFF_MIN, TEFF_MAX + 1e-6, TEFF_STEP)
    radius = np.exp(np.interp(teff, seq[:, 0], np.log(seq[:, 1])))
    mass = np.exp(np.interp(teff, seq[:, 0], np.log(seq[:, 2])))
    logg = np.log10(binary.G_CGS * mass * binary.MSUN / (radius * binary.RSUN) ** 2)
    flux, mags = [], {b: [] for b in ("G", "Gbp", "Grp")}
    for t, r, g in zip(teff, radius, logg):
        surface = binary.surface_sed(float(t), float(g), 0.0)[1]
        f = surface * (r * binary.RSUN / PC10_CM) ** 2
        flux.append(f)
        for b in mags:
            mags[b].append(binary.vega_mag(wave, f, b))
    flux = np.array(flux)
    grid, sha = grid_sha256()
    with h5py.File(OUT, "w") as h:
        h["wavelength"] = wave
        h["flux"] = flux.astype(np.float32)
        for b, v in mags.items():
            h[f"mag/{b}"] = np.array(v)
        for name, v in (("Teff", teff), ("log_g", logg), ("log_R", np.log10(radius)), ("star_mass", mass),
                        ("mh", np.zeros_like(teff)), ("phase", np.zeros_like(teff))):
            h[f"model/{name}"] = v
        h.attrs.update(dict(
            feh=0.0, distance_pc=10.0, flux_units="erg s^-1 cm^-2 A^-1 (f_lambda at 10 pc)", wavelength_units="Angstrom",
            atmosphere_grid=grid, atmosphere_grid_flux_cube_sha256=sha,
            dwarf_sequence="Mamajek, EEM_dwarf_UBVIJHK_colors_Teff.txt version 2022.04.16 (Pecaut & Mamajek 2013)",
            made_by="tools/cool_dwarf_templates.py", phase_codes="0 main sequence (all rows)",
            why="constant-star templates for M dwarfs redder than the MESA tracks reach (synthstar.seds.Templates)"))
    bprp = np.array(mags["Gbp"]) - np.array(mags["Grp"])
    print(f"{OUT}: {len(teff)} templates, Teff {teff[0]:.0f}-{teff[-1]:.0f} K, synthetic BP-RP {bprp.min():.2f}-"
          f"{bprp.max():.2f}; grid {grid}")
    print("Teff   logg   synthetic BP-RP   Mamajek Bp-Rp (interpolated)")
    for t, g, c in list(zip(teff, logg, bprp))[::7]:
        print(f"{t:5.0f}  {g:5.2f}  {c:6.3f}           {np.interp(t, seq[:, 0], seq[:, 3]):6.3f}")


if __name__ == "__main__":
    main()
