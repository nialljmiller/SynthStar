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
