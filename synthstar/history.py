"""Read MESA history files and derive per-point quantities shared by the outputs."""

from functools import cache
from pathlib import Path

import numpy as np

from . import config as C
from .composition import ZX_SUN

PHASES = ("Main sequence", "H-shell burning", "Core He burning")


def read(name):
    return np.genfromtxt(C.RUNS / name / "LOGS" / "history.data", skip_header=5, names=True)


def trim_pre_ms(h):
    """Drop the pre-main sequence: start where hydrogen burning supplies >= 99% of L."""
    frac = 10.0 ** (h["log_LH"] - h["log_L"])
    start = int(np.argmax(frac >= 0.99)) if np.any(frac >= 0.99) else 0
    return h[start:]


def phases(h):
    """0 = main sequence, 1 = H-shell burning (SGB/RGB/Hertzsprung gap), 2 = core He burning."""
    ph = np.zeros(len(h), int)
    post_ms = h["center_h1"] < 1e-4
    he_peak = np.maximum.accumulate(h["center_he4"])
    cheb = np.maximum.accumulate(post_ms & (h["center_he4"] < he_peak - 0.03))
    ph[post_ms] = 1
    ph[cheb] = 2
    return ph


def photospheric_mh(h):
    """[M/H] handed to the atmosphere grid (photospheric Z/X relative to GS98)."""
    return np.log10((10.0 ** h["log_surf_cell_z"] / h["surface_h1"]) / ZX_SUN)


@cache
def atmosphere_cube():
    """The atmosphere grid of config.toml [colors] stellar_atm (the one place its path is set): its flux_cube.bin as
    (Teff, log g, [M/H], wavelength axes, surface F_lambda [nt, ng, nm, nw]), the MESA / SED_Tools format. Grid points
    without a spectrum hold zeros."""
    with open(Path(C.colors_path("stellar_atm")) / "flux_cube.bin", "rb") as f:
        nt, ng, nm, nl = (int(x) for x in np.fromfile(f, np.int32, 4))
        teff, logg, meta, wave = (np.fromfile(f, np.float64, n) for n in (nt, ng, nm, nl))
        flux = np.fromfile(f, np.float64, nt * ng * nm * nl).reshape((nt, ng, nm, nl), order="F")
    return teff, logg, meta, wave, flux


@cache
def _coverage():
    """Per Teff interval i (nodes i, i+1) and [M/H] node k: the log g range both bracketing Teff columns cover (NaN if
    either has no spectrum at that [M/H])."""
    T, Gg, M, _, flux = atmosphere_cube()
    filled = flux.max(axis=3) > 0
    gmin = np.where(filled.any(axis=1), np.where(filled, Gg[None, :, None], np.inf).min(axis=1), np.nan)
    gmax = np.where(filled.any(axis=1), np.where(filled, Gg[None, :, None], -np.inf).max(axis=1), np.nan)
    return T, M, np.maximum(gmin[:-1], gmin[1:]), np.minimum(gmax[:-1], gmax[1:])


def nearest_meta(lo, M, mh):
    """Index of the [M/H] node nearest mh among those with spectra (finite lo) -- the one the spectra are taken at."""
    return np.argmin(np.where(np.isfinite(lo), np.abs(M[None, :] - np.reshape(mh, (-1, 1))), np.inf), axis=1)


def inside_atmosphere_grid(teff, logg, mh):
    """True where (Teff, logg, [M/H]) lies inside the atmosphere grid: Teff within its nodes, [M/H] within the range of
    the [M/H] nodes with spectra at both bracketing Teff, and logg within what both cover at the nearest of those.
    Outside it the spectrum is a clamped edge one, so the magnitudes there are not trustworthy."""
    T, M, lo, hi = _coverage()
    teff, logg, mh = np.broadcast_arrays(*map(np.asarray, (teff, logg, mh)))
    i = np.clip(np.searchsorted(T, teff.ravel()) - 1, 0, len(T) - 2)
    k = nearest_meta(lo[i], M, mh.ravel())
    has = np.isfinite(lo[i])
    mmin = np.where(has, M[None, :], np.inf).min(axis=1)
    mmax = np.where(has, M[None, :], -np.inf).max(axis=1)
    lo_k, hi_k = lo[i, k], hi[i, k]
    ok = ((teff.ravel() >= T[0]) & (teff.ravel() <= T[-1]) & (mh.ravel() >= mmin - 1e-6) & (mh.ravel() <= mmax + 1e-6)
          & (logg.ravel() >= lo_k - 1e-6) & (logg.ravel() <= hi_k + 1e-6))
    return ok.reshape(teff.shape)


def zero_point_offsets():
    """AB - Vega offset per filter (mag), measured from the colors module (data/zp_offsets.json)."""
    import json
    return json.loads((C.DATA / "zp_offsets.json").read_text())["offsets"]


def load_track(name):
    """History trimmed to ZAMS onwards, with phase, photospheric [M/H], grid flag and SDSS in AB."""
    h = trim_pre_ms(read(name))
    zp = zero_point_offsets()
    d = {k: np.asarray(h[k], float) for k in h.dtype.names}
    for b in C.SDSS_BANDS:
        d[b] = d[b] + zp[b]  # SDSS is an AB system; MESA runs are Vega
    d["ph"] = phases(h)
    d["mh"] = photospheric_mh(h)
    d["teff"] = 10.0 ** d["log_Teff"]
    d["ok"] = inside_atmosphere_grid(d["teff"], d["log_g"], d["mh"])
    return d
