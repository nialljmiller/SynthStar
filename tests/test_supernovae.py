"""Supernova library supernovae_20261229 (tools/supernova_library.py) and the late fade (transients.whole_life)."""
import sys
from pathlib import Path

import numpy as np
import pytest

from synthstar import transients as T

SN_FADE = T.SN_FADE


# whole_life as of SynthStar 3887fdf (the 2026-12-15 rule), kept to check that late_fade "total" is unchanged
def old_whole_life(time, flux, fade=SN_FADE):
    """A supernova template's light from explosion until it has faded (one rule for every template, Niall 2026-12-15):
    negative light (template noise at its edges) set to 0; before its first step, a fireball rise from zero,
    L ~ (t - t_explosion)^2 in the first step's spectrum, t_explosion where that rise meets the first step's light and
    its rate of change over the first day (0.25 to 20 days before; none if it starts dark; Riess et al. 1999);
    after its last step, the last step's spectrum fading at the template's rate over its last 10 days (at least fade[0]
    mag/day) until it is fade[1] of its peak light. (time, flux, t_explosion)."""
    flux = np.clip(flux, 0.0, None)
    light = flux.sum(axis=1)
    peak = light.max()
    early = time <= time[0] + 1.0
    rate = np.polyfit(time[early], light[early], 1)[0] if early.sum() > 1 else 0.0
    rise = float(np.clip(2 * light[0] / rate if rate > 0 else 20.0, 0.25, 20.0)) if light[0] > 0 else 0.0
    t_exp = time[0] - rise
    t_rise = np.linspace(t_exp, time[0], 21)[:-1] if rise > 0 else np.empty(0)
    before = ((t_rise - t_exp) / (time[0] - t_exp))[:, None] ** 2 * flux[0]
    late = time >= time[-1] - 10.0
    keep = late & (light > 0)
    slope = -2.5 * np.polyfit(time[keep], np.log10(light[keep]), 1)[0] if keep.sum() > 1 else 0.0
    slope = max(slope, fade[0])  # mag/day
    to_go = -2.5 * np.log10(fade[1] * peak / light[-1]) if light[-1] > fade[1] * peak else 0.0
    t_fade = time[-1] + np.arange(1, int(np.ceil(to_go / 0.05)) + 1) * 0.05 / slope  # 0.05 mag steps
    after = 10 ** (-0.4 * slope * (t_fade - time[-1]))[:, None] * flux[-1]
    return np.r_[t_rise, time, t_fade], np.vstack([before, flux, after]), float(t_exp)


def fake_supernova():
    """A rise to day 5, then a blue half fading 0.10 mag/day and a red half 0.02 mag/day from day 20."""
    t = np.arange(0, 60.0001, 0.25)
    rate = np.r_[np.full(100, 0.10), np.full(100, 0.02)]
    shape = np.exp(-0.5 * ((t - 5) / 3) ** 2)[:, None] + 0.3 * (t[:, None] > 8)
    return t, shape * 10 ** (-0.4 * rate[None, :] * np.clip(t - 20, 0, None)[:, None]) + 1e-3


def test_late_fade_total_is_the_old_rule():
    t, f = fake_supernova()
    for new, old in zip(T.whole_life(t, f), old_whole_life(t, f)):
        assert np.array_equal(np.asarray(new), np.asarray(old))


def test_late_fade_per_colour_is_limited_and_ends_faded():
    t, f = fake_supernova()
    time, flux, _ = T.whole_life(t, f, per_colour=True)
    after = np.flatnonzero(time > t[-1])
    light = flux.sum(axis=1)
    assert np.all(np.diff(light[after[0] - 1:]) < 0)
    assert light[-1] == pytest.approx(SN_FADE[1] * light.max(), rel=1e-6)
    colour = flux[:, :100].sum(axis=1) / flux[:, 100:].sum(axis=1)
    moving = after[time[after] < t[-1] + T.SN_COLOUR_DAYS - 0.5]
    frozen = after[time[after] > t[-1] + T.SN_COLOUR_DAYS + 0.5]
    assert colour[moving[-1]] < 0.8 * colour[after[0] - 1]  # the blue half fades faster for 10 days
    assert np.allclose(colour[frozen], colour[frozen[0]], rtol=1e-9)  # then the colour is held


def test_supernova_design():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import supernova_library as S

    jobs, excluded = S.design()
    d = [j["definition"] for j in jobs]
    assert all(x["host_ebv"] == 0.0 and x["magsys"] == "vega" and x["band"] == "bessellb" and x["late_fade"] == "per colour"
               and x["peak_on"] == "stored" for x in d)
    assert not any(x["model"].startswith("v19-") and not x["model"].endswith("-corr") for x in d)
    left_out = {e["model"] for e in excluded}
    assert S.UNREACHABLE | {"v19-1987a-corr"} <= left_out and not left_out & {x["model"] for x in d}
    for model in S.SALT_OFFSET:
        m = [x["M"] for x in d if x["model"] == model]
        assert len(m) == 64 and abs(np.mean(m) - S.NORMAL_IA) < 0.015
    assert {j["family"] for j in jobs} == {"supernova", "snia_salt"}
    assert all(x["name"].startswith(("libin_supernova_", "libin_snia_salt_")) for x in d)


def test_peak_on_stored_meets_M(tmp_path):
    """v19-2012aw-corr has negative flux near its peak: set to 0, it was 0.35 mag brighter than M (Wren, 2026-12-30)."""
    import h5py
    sncosmo = pytest.importorskip("sncosmo")
    try:
        sncosmo.get_source("v19-2012aw-corr")
    except Exception as e:  # no network and not cached
        pytest.skip(repr(e))
    for on, off in (("model", 0.30), ("stored", 0.0)):
        T.make_sncosmo(tmp_path / f"{on}.h5", "v19-2012aw-corr", -16.5, "bessellb", "vega", {}, 0.0, None, "per colour", on)
        with h5py.File(tmp_path / f"{on}.h5") as h:
            m = sncosmo.Model(sncosmo.TimeSeriesSource(h["time_days"][:], h["wavelength"][:], h["flux"][:], zero_before=True))
            with np.errstate(divide="ignore", invalid="ignore"):
                peak = np.nanmin(m.bandmag("bessellb", "vega", h["time_days"][:]))
        assert (peak < -16.5 - off) if off else abs(peak + 16.5) < 1e-3
