#!/usr/bin/env python3
"""Checks of the flare generator (synthstar/flares.py) against its published inputs, as figures.

    python tools/flare_checks.py <out_dir> <built star folder> [<built star folder> ...]

1. shape: synthstar's flare shape against Tovar Mendoza et al. 2022's own code (Flare_model.py, path in FLARE_MODEL_PY
   environment variable), and the stored (thinned) time steps against the exact flare;
2. light curves: each star's beta and rho light averaged over 60 s exposures, as the image maker does
   (models.TransientSource.sed_exposure), over its whole span and around its largest flare;
3. energies: the cumulative flare frequency of all stars given, against the power law each star was drawn from;
4. widths: flare FWHM against energy, against the relation drawn from;
4. temperatures: peak and fading temperatures of all flares drawn, against Howard et al. 2020;
5. colour: beta - rho of the flare light alone against its blackbody temperature.
"""
import json
import os
import sys
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from synthstar import flares as F  # noqa: E402
from synthstar.models import TransientSource  # noqa: E402


def mags(flux):
    return np.array([[F.argus_ab(f, b) for b in ("beta", "rho")] for f in flux])


def check_shape(out):
    import importlib.util
    spec = importlib.util.spec_from_file_location("fm", os.environ["FLARE_MODEL_PY"])
    fm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fm)
    x = np.linspace(-0.8, 40, 40001)
    theirs = fm.flare_eqn(x, 0, 1, 1)
    ours = F._template(x)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(x, theirs, "k-", label="Tovar Mendoza et al. 2022 code")
    ax[0].plot(x, ours, "C1--", label="synthstar")
    ax[0].set_xlim(-1, 6)
    ax[0].set_xlabel("time from peak / their width parameter")
    ax[0].legend()
    ax[0].set_title("flare shape")
    ax[1].semilogy(x, np.abs(ours - theirs) / theirs.max() + 1e-18)
    ax[1].set_title("|synthstar - theirs| / peak")
    ax[1].set_xlabel("time from peak / their width parameter")
    fig.tight_layout()
    fig.savefig(out / "1_shape_vs_published.png", dpi=120)
    plt.close(fig)
    return float(np.max(np.abs(ours - theirs)) / theirs.max())


def check_steps(folders):
    """Worst gap between the stored steps (straight lines) and the exact flare on a 1 s grid, as a share of each flare's
    own peak (a complex flare's peaks together), at a blue and a red wavelength, over every flare of every star given."""
    worst = 0.0
    for folder in folders:
        meta = json.loads((folder / "meta.json").read_text())
        star = tomllike(folder)
        with h5py.File(folder / "sed.h5") as f:
            t, flux = f["time_days"][:], f["flux"][:]
        rng = np.random.default_rng(star["seed"])
        fl = F.draw_flares(rng, star["rate33"], star["alpha"], star["e_min"], star["e_max"], star["days"],
                           star["fwhm_e33_min"], star["fwhm_slope"], star["fwhm_scatter"], star.get("t_peak_k", 14000.0),
                           star.get("t_peak_slope", 0.128), star.get("t_peak_scatter", 0.14), star.get("t_end_k", 8000.0),
                           star.get("t_end_scatter", 600.0))
        r = star["radius_rsun"] * F.RSUN
        comps = F._components(fl, r)
        q = F.quiet_surface(star["teff"], star["logg"], star["mh"])
        cols = np.searchsorted(F.WAVE, [4500.0, 7000.0])
        for i in {c[5] for c in comps}:
            mine = [c for c in comps if c[5] == i]
            a = min(F.span(c[0], c[1])[0] for c in mine)
            b = max(F.span(c[0], c[1])[1] for c in mine)
            g = np.arange(a, b, 1 / F.DAY)
            exact = F.sed_series(g, comps, q, r, cols)
            own = F.sed_series(g, mine, q, r, cols) - F.sed_series(g[:1], [], q, r, cols)
            for j, col in enumerate(cols):
                line = np.interp(g, t, flux[:, col])
                worst = max(worst, float(np.abs(line - exact[:, j]).max() / own[:, j].max()))
        assert meta["n_flares"] == len(fl)
    return worst


def tomllike(folder):
    """The star's definition: meta.json has no keys, so the design manifest entry of that name (DESIGN env var)."""
    for j in json.loads(Path(os.environ["DESIGN"]).read_text())["jobs"]:
        if j["definition"]["name"] == folder.name:
            return j["definition"]
    raise KeyError(folder.name)


def light_curves(out, folders):
    fig, axes = plt.subplots(len(folders), 2, figsize=(13, 2.6 * len(folders)), squeeze=False)
    for (a0, a1), folder in zip(axes, folders):
        meta = json.loads((folder / "meta.json").read_text())
        src = TransientSource(folder / "sed.h5", t0=0.0, ebv=0.0)
        days = src.t[-1]
        grid = np.arange(30 / F.DAY, days, 60 / F.DAY)  # 60 s exposures back to back
        m = mags(np.array([src.sed_exposure(b, 60.0) for b in grid]))
        q = mags(src.flux[:1])[0]
        for k, c in ((0, "C0"), (1, "C3")):
            a0.plot(grid, m[:, k] - q[k], c, lw=0.6, label=("beta" if k == 0 else "rho"))
        a0.invert_yaxis()
        a0.set_ylabel("mag - quiet")
        a0.set_title(f"{folder.name}: {meta['host_type']}, {meta['n_flares']} flares", fontsize=9)
        a0.legend(fontsize=7)
        i = int(np.argmax(meta["flare_energy_erg"])) if meta["n_flares"] else 0
        tp = meta["flare_t_peak_days"][i] if meta["n_flares"] else 0
        fw = meta["flare_fwhm_min"][i] / 1440 if meta["n_flares"] else 0.01
        zoom = np.arange(tp - 3 * fw, tp + 25 * fw, 60 / F.DAY)
        zm = mags(np.array([src.sed_exposure(b, 60.0) for b in zoom]))
        inst = mags(np.array([src.sed_at(b) for b in zoom]))
        for k, c in ((0, "C0"), (1, "C3")):
            a1.plot((zoom - tp) * 1440, zm[:, k] - q[k], c + "o-", ms=2, lw=0.8)
            a1.plot((zoom - tp) * 1440, inst[:, k] - q[k], c + ":", lw=0.6)
        a1.invert_yaxis()
        a1.set_xlabel("minutes from the largest flare's peak (dots: 60 s exposures; dotted: instantaneous)")
        a1.set_title(f"largest flare: {meta['flare_energy_erg'][i]:.2e} erg, FWHM {meta['flare_fwhm_min'][i]:.1f} min",
                     fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "2_light_curves.png", dpi=110)
    plt.close(fig)


def energies_and_widths(out, folders):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, folder in enumerate(folders):
        meta = json.loads((folder / "meta.json").read_text())
        star = tomllike(folder)
        e = np.sort(meta["flare_energy_erg"])[::-1]
        if len(e) < 5:
            continue
        c = f"C{i % 10}"
        ax[0].loglog(e, np.arange(1, len(e) + 1) / star["days"], c, drawstyle="steps-post", lw=0.9)
        grid = np.geomspace(star["e_min"], e.max(), 50)
        drawn = star["rate33"] * ((grid / 1e33) ** (1 - star["alpha"]) - (star["e_max"] / 1e33) ** (1 - star["alpha"]))
        ax[0].loglog(grid, drawn, c + "--", lw=0.8)
        ax[1].loglog(meta["flare_energy_erg"], meta["flare_fwhm_min"], ".", color=c, ms=3)
    # each host type's relation, as its stars were drawn (the median; the scatter is fwhm_scatter dex)
    grid = np.geomspace(1e29, 1e37, 50)
    rel = {}
    for folder in folders:
        star = tomllike(folder)
        rel[star["host_type"]] = (star["fwhm_e33_min"], star["fwhm_slope"])
    for k, (host, (w33, b)) in enumerate(sorted(rel.items())):
        ax[1].loglog(grid, w33 * (grid / 1e33) ** b, ("k-", "k--", "k:", "k-.")[k % 4],
                     label=f"{host}: {w33:g} min at 1e33 erg, E^{b:g}")
    # the measured flares behind the K and M relations: Howard et al. 2019 Table 1 FWHM against energy on the code's
    # scale (energy / 4.59, tools/flare_scales.py); 2.0 min is their cadence floor
    rows = [l.rstrip("\n").split("\t") for l in open(ROOT / "data/howard2019_table1.tsv")
            if not l.startswith("#") and l.strip()]
    ie, iw = rows[0].index("logE"), rows[0].index("FWHM")
    he = np.array([10 ** float(r[ie]) / 4.59 for r in rows[3:]]); hw = np.array([float(r[iw]) for r in rows[3:]])
    ax[1].loglog(he, hw, "+", color="0.6", ms=4, zorder=0, label="Howard et al. 2019 Table 1 (energy / 4.59)")
    ax[1].legend(fontsize=7)
    ax[0].set_title("flares per day above E: stars (steps) against the power law each was drawn from (dashed)", fontsize=9)
    ax[0].set_xlabel("bolometric flare energy E (erg)")
    ax[1].set_xlabel("bolometric flare energy (erg)")
    ax[1].set_ylabel("FWHM (minutes)")
    ax[1].set_title("flare width against energy", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "3_energies_widths.png", dpi=120)
    plt.close(fig)


def temperatures(out, folders):
    tp, te = [], []
    for folder in folders:
        meta = json.loads((folder / "meta.json").read_text())
        tp += meta["flare_t_peak_k"]
        te += meta["flare_t_end_k"]
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(4000, 42000, 39)
    ax.hist(tp, bins, alpha=0.6, label=f"peak temperature (median {np.median(tp):.0f} K)")
    ax.hist(te, bins, alpha=0.6, label=f"temperature as it fades (median {np.median(te):.0f} K)")
    for v, ls in ((14000, "-"), (10600, ":"), (22300, ":")):
        ax.axvline(v, color="k", ls=ls, lw=0.8)
    ax.set_xlabel("flare blackbody temperature (K)")
    ax.set_title("Howard et al. 2020: peak 14,000 K (+8,300 / -3,400) for flares with median energy 1e34 erg", fontsize=8)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "4_temperatures.png", dpi=120)
    plt.close(fig)


def colour(out):
    T = np.linspace(4000, 20000, 60)
    bb = np.pi * F.planck(F.WAVE[None, :], T[:, None])
    m = mags(bb)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(T, m[:, 0] - m[:, 1], "k-")
    ax.set_xlabel("flare blackbody temperature (K)")
    ax.set_ylabel("beta - rho of the flare light (AB)")
    fig.tight_layout()
    fig.savefig(out / "5_flare_colour.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    folders = [Path(p) for p in sys.argv[2:]]
    print("shape: max |synthstar - published| / peak =", check_shape(out))
    print("stored steps: worst gap / own flare peak =", check_steps(folders))
    active = {}
    for f in folders:
        m = json.loads((f / "meta.json").read_text())
        if m["n_flares"] > active.get(m["host_type"], (None, -1))[1]:
            active[m["host_type"]] = (f, m["n_flares"])
    light_curves(out, [v[0] for v in active.values()])
    energies_and_widths(out, folders)
    temperatures(out, folders)
    colour(out)
