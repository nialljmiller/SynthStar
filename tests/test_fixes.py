"""Small checks of fixed bugs (pytest). MESA, PHOEBE and the network are not needed."""
import threading
import time

import h5py
import numpy as np
import pytest

from synthstar import config as C
from synthstar import rsp


@pytest.mark.parametrize("prefixes", [("star_", "gaia_"), ("gaia_", "star_")])
def test_run_folder_follows_its_own_generator(tmp_path, monkeypatch, prefixes):
    """Two kinds of pulsator built side by side in threads each write into their own run folder."""
    monkeypatch.setattr(C, "RUNS", tmp_path)
    seen = {}

    def fake_build(label, target, base, done):
        time.sleep(0.05)  # both threads are inside model_star at once
        seen[label] = base.name

    monkeypatch.setattr(rsp, "build", fake_build)
    threads = [threading.Thread(target=rsp.model_star, args=(f"s{i}", {}), kwargs=dict(prefix=p))
               for i, p in enumerate(prefixes)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert seen == {f"s{i}": f"rsp_{p}s{i}" for i, p in enumerate(prefixes)}


@pytest.mark.parametrize("x", [0.70, 0.75, 0.76])
def test_pulsation_file_records_the_stars_hydrogen(tmp_path, x):
    fine = tmp_path / "fine"
    (fine / "LOGS").mkdir(parents=True)
    (fine / "SED").mkdir()
    (fine / "LOGS" / "history.data").write_text("\n" * 5 + "model_number star_age log_Teff log_L log_R log_g\n"
                                                "1 0.0 3.8 1.7 0.7 2.7\n2 1e-4 3.8 1.7 0.7 2.7\n")
    for m in (1, 2):
        (fine / "SED" / f"star_SED_{m}.csv").write_text("wavelength,flux\n5000.0,1.0\n6000.0,1.0\n")
    params = dict(mass=0.68, L=47.0, teff=6400.0, x=x, z=0.001, linear_period=0.5)
    out = tmp_path / "pulsation.h5"
    rsp.pack(fine, out, params, dict(kind="RRab", source=0, period=0.5, epoch_bjd=np.nan))
    with h5py.File(out) as f:
        assert f.attrs["X"] == x


def _tiny_cube(teff=(3000.0, 3500.0), logg=(0.0, 5.0), meta=(-1.0, 0.0)):
    """A two-wavelength cube: a spectrum (1, 2) x Teff at every node except [M/H] -1 at 3000 K (no spectrum)."""
    flux = np.zeros((len(teff), len(logg), len(meta), 2))
    for i, t in enumerate(teff):
        flux[i] = np.array([1.0, 2.0]) * t
    flux[0, :, 0] = 0.0
    return np.array(teff), np.array(logg), np.array(meta), np.array([5000.0, 6000.0]), flux


@pytest.mark.parametrize("teff, logg, mh, inside, spectrum_from", [
    (3200.0, 2.0, 0.0, True, None),       # inside: interpolated between the 3000 and 3500 K spectra at [M/H] 0
    (3200.0, 2.0, -1.0, False, None),     # no [M/H] -1 spectrum at 3000 K: outside, spectra taken at [M/H] 0
    (2800.0, 2.0, 0.0, False, 3000.0),    # cooler than the grid: outside, clamped to the 3000 K spectrum
])
def test_atmosphere_grid_coverage(monkeypatch, teff, logg, mh, inside, spectrum_from):
    from synthstar import binary, history
    cube = _tiny_cube()
    monkeypatch.setattr(history, "atmosphere_cube", lambda: cube)
    monkeypatch.setattr(binary, "atmosphere_cube", lambda: cube)
    history._coverage.cache_clear()
    monkeypatch.setattr(history, "_coverage", history._coverage.__wrapped__)
    monkeypatch.setattr(binary, "_coverage", history._coverage)
    assert bool(history.inside_atmosphere_grid(teff, logg, mh)) is inside
    _, f = binary.surface_sed(teff, logg, mh)
    expect = (np.array([1.0, 2.0]) * spectrum_from if spectrum_from else
              np.array([1.0, 2.0]) * np.exp(0.6 * np.log(3000.0) + 0.4 * np.log(3500.0)))
    assert np.allclose(f, expect)


def test_extended_grid_keeps_the_flux():
    """A spectrum bin-averaged onto coarser wavelengths keeps its integral (tools/extend_atmosphere_grid.py)."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("ext", Path(__file__).parents[1] / "tools" / "extend_atmosphere_grid.py")
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    w = np.linspace(1000.0, 20000.0, 200001)
    f = 1 + np.sin(w / 3.0) ** 2 * np.exp(-(((w - 7000) / 2000) ** 2))  # spiky, like molecular bands
    nodes = np.geomspace(1000.0, 20000.0, 300)
    edges = np.concatenate([[nodes[0]], 0.5 * (nodes[1:] + nodes[:-1]), [nodes[-1]]])
    assert np.isclose(np.sum(ext.bin_mean(w, f, nodes) * np.diff(edges)), np.trapezoid(f, w), rtol=1e-6)


@pytest.mark.parametrize("alfam, line", [(None, None), (0.35, "RSP_alfam = 0.35d0"), (0.45, "RSP_alfam = 0.45d0")])
def test_star_eddy_viscosity_reaches_every_inlist_stage(tmp_path, monkeypatch, alfam, line):
    """A star's eddy_viscosity is written into the linear analysis and so into every later stage; none: MESA's default."""
    seen = []

    def fake_linear(params, directory):
        seen.append(params)
        return None  # stop after the first linear analysis

    monkeypatch.setattr(rsp, "linear", fake_linear)
    target = dict(kind="RRc", period=0.33, mass=0.66, z=0.0019, x=0.748, kap="a09")
    if alfam is not None:
        target["alfam"] = alfam
    assert rsp.tune_teff("t", target, tmp_path, 40.0) is None
    params = dict(seen[0], teff=7000.0, limit_periods=800, kick=20.0)
    controls = [ln.strip() for ln in rsp.inlist(params, "limit").splitlines() if "RSP_alfam" in ln]
    assert controls == ([] if line is None else [line])
    assert params["alfam"] == (rsp.ALFAM_DEFAULT if alfam is None else alfam)


def test_rr_lyrae_design_damps_only_rrc():
    """Design rr_lyrae_20261229: RRc get eddy viscosity 0.30 and lib_rrc_am030_ names ending in _fe<[Fe/H]>; RRab keep
    MESA's default (no key) and the rr_lyrae_20261222 names, so their built stars are reused."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import library_grid as L
    from synthstar import sources

    c, _ = L.rr_lyrae_star("RRc", 0.26013, -0.75)
    assert c["name"] == "lib_rrc_am030_p02601_fem075" and c["eddy_viscosity"] == 0.30
    ab, _ = L.rr_lyrae_star("RRab", 0.5859, -1.5)
    assert ab["name"] == "lib_rrab_p05859_fem150" and "eddy_viscosity" not in ab
    sources.check(c)
    sources.check(ab)
