"""Transients: intrinsic SEDs against time (days since t0), at 10 pc, at rest, before Milky Way dust.

    python -m synthstar.transients --list                                  # the sncosmo models
    python -m synthstar.transients salt3 out.h5 --peak-absmag -19.3

supernova     sncosmo templates (built from real supernova spectra), rest frame, scaled to a peak absolute magnitude
microlensing  a point lens magnifying a MESA template star (Paczynski 1986)
microlensing star  the same lens magnifying a star from the atmosphere grid of given Teff, log g, [M/H] and radius
dwarf nova    a steady accretion disc whose accretion rate rises and decays, plus the white dwarf (Shakura & Sunyaev 1973)

Every model here is intrinsic (Niall, 2026-12-15): its light as seen from 10 pc (distance_pc = 10), at rest (z = 0),
with no Milky Way dust; t0 = 0. Placing it (distance, redshift, dust, when) is the observation's: the image maker
(argus_image.timed) moves it to a distance and, for a supernova (an extragalactic model, z stored), to the redshift of
that luminosity distance. Before 2026-12-15 supernovae were written at a redshift z, dwarf novae at a distance d and
microlensing sources at an apparent rho; those templates (stars/libnm_*_ of the 2026-10-20 library) keep their own
attributes and are read as before.
"""
import argparse
from pathlib import Path

import astropy.units as u
import h5py
import numpy as np

from synthstar.seds import Templates

WAVE = np.arange(3000.0, 10500.0 + 1e-6, 5.0)  # A: the SED panel's 300-1000 nm, 5 A steps
DISTANCE_PC = 10.0  # every model's light is as seen from here (absolute)
SN_WAVE_MIN = 1000.0  # A: a supernova keeps its rest-frame spectrum from here (or its model's start) to WAVE[-1], so
#                       moved to redshift z it still covers the Argus bands up to z = 3592 A / its first wavelength - 1
SN_FADE = (0.01, 1e-4)  # a supernova's tail: fades at least 0.01 mag/day, to 1e-4 of its peak light
SN_COLOUR_DAYS = 10.0  # late_fade 'per colour': days after the model's end that each wavelength keeps its own rate
BAND_RANGE = (3600.0, 8300.0)  # A: where the Argus beta and rho responses are non-zero

# cgs
G, SIGMA_SB, H, C, K_B = 6.674e-8, 5.6704e-5, 6.62607e-27, 2.99792458e10, 1.380649e-16
MSUN, RSUN, PC, YEAR = 1.98847e33, 6.957e10, 3.0857e18, 3.15576e7


def write(out, wave, time, flux, attrs):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as f:
        f.create_dataset("wavelength", data=wave)
        f.create_dataset("time_days", data=time)
        f.create_dataset("flux", data=flux, compression="gzip", compression_opts=4)
        f.attrs.update(attrs, t0_bjd=0.0, ebv=0.0)
    return attrs


def rho_mag(wave, flam):
    """Argus rho AB magnitude of f_lambda (erg/s/cm2/A), above the atmosphere.

    The microlensing and dwarf-nova keys are defined in Argus rho, so only those two generators need argus_sim; it is
    imported here so the rest of synthstar (and the supernova generator) imports without it."""
    from argus_sim import ABPhot, SystemThroughput
    from argus_sim import c as ARGUS_CONFIG

    tel = ARGUS_CONFIG.telescope
    ab = ABPhot(throughput=SystemThroughput(filters={"rho": True}, throughput_loss=tel.throughput_loss),
                collecting_area=tel.collecting_area)
    return float(ab.mag_from_sed("rho", wave * u.AA, flam * u.erg / (u.s * u.cm**2 * u.AA)))


# ---------------------------------------------------------------- supernova (sncosmo)
def catalogue():
    """(name, version, type, reference) of every sncosmo model."""
    from sncosmo.models import _SOURCES

    return [(m["name"], m["version"], m.get("type", ""), m.get("reference", ("", ""))[1])
            for m in _SOURCES.get_loaders_metadata()]


def late_rates(time, flux, total_rate, fade_min, window=10.0, smooth=51):
    """Fading rate (mag/day) at each wavelength over a template's last `window` days: a straight-line fit of
    log10 flux against time, the flux first averaged over `smooth` wavelength steps (255 A at 5 A) so template noise
    does not set a rate; where that flux is not positive throughout, the rate of the total light; at least fade_min."""
    from scipy.ndimage import uniform_filter1d

    late = time >= time[-1] - window
    if late.sum() < 2:
        return np.full(flux.shape[1], max(total_rate, fade_min))
    f = uniform_filter1d(flux[late], size=smooth, axis=1, mode="nearest")
    good = np.all(f > 0, axis=0)
    log_f = np.log10(np.where(f > 0, f, 1.0))
    tc = time[late] - time[late].mean()
    rate = -2.5 * (tc @ (log_f - log_f.mean(axis=0))) / (tc @ tc)
    return np.maximum(np.where(good, rate, total_rate), fade_min)


def whole_life(time, flux, fade=SN_FADE, per_colour=False, colour_days=SN_COLOUR_DAYS):
    """A supernova template's light from explosion until it has faded (one rule for every template, Niall 2026-12-15):
    negative light (template noise at its edges) set to 0; before its first step, a fireball rise from zero,
    L ~ (t - t_explosion)^2 in the first step's spectrum, t_explosion where that rise meets the first step's light and
    its rate of change over the first day (0.25 to 20 days before; none if it starts dark; Riess et al. 1999);
    after its last step, the last step's spectrum fading at the template's rate over its last 10 days (at least fade[0]
    mag/day) until it is fade[1] of its peak light. That rate is the total light's (2026-12-15 library); with
    per_colour, each wavelength fades at its own rate (late_rates) for colour_days, the span those rates are measured
    over, so the colour goes on changing as the template's did, then all together at the total light's rate (a rate
    per wavelength kept for the whole tail, hundreds of days, drove B-V 1-15 mag away in 64 of 133 models,
    2026-12-29); steps 0.05 mag apart in the total light. (time, flux, t_explosion)."""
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
    if not per_colour:
        t_fade = time[-1] + np.arange(1, int(np.ceil(to_go / 0.05)) + 1) * 0.05 / slope  # 0.05 mag steps
        after = 10 ** (-0.4 * slope * (t_fade - time[-1]))[:, None] * flux[-1]
        return np.r_[t_rise, time, t_fade], np.vstack([before, flux, after]), float(t_exp)
    rates = late_rates(time, flux, slope, fade[0])
    spectrum = lambda dt: (flux[-1] * 10 ** (-0.4 * rates * np.minimum(dt, colour_days)[..., None])  # noqa: E731
                           * 10 ** (-0.4 * slope * np.maximum(dt - colour_days, 0.0))[..., None])
    dim = lambda dt: float(spectrum(np.asarray(dt)).sum())  # noqa: E731  total light dt days on
    steps, dt = [], 0.0
    for k in range(1, int(np.ceil(to_go / 0.05)) + 1):  # each step 0.05 mag fainter in total light (bisection)
        target = light[-1] * 10 ** (-0.4 * min(0.05 * k, to_go))
        lo, hi = dt, dt + 0.05 / max(rates.max(), slope)
        while dim(hi) > target:
            lo, hi = hi, hi + 2 * (hi - lo)
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if dim(mid) > target else (lo, mid)
        dt = hi
        steps.append(dt)
    t_fade = time[-1] + np.asarray(steps)
    after = spectrum(np.asarray(steps))
    return np.r_[t_rise, time, t_fade], np.vstack([before, flux, after]).reshape(-1, flux.shape[1]), float(t_exp)


def make_sncosmo(out, name, peak_absmag, peak_band="bessellb", magsys="ab", params=None, host_ebv=0.0, version=None,
                 late_fade="total", peak_on="model"):
    """Rest frame at 10 pc: the model's light scaled to peak_absmag in peak_band, through its host galaxy's dust (CCM89,
    R_V 3.1, rest frame: the host is part of the supernova as it leaves its galaxy; host_ebv 0: none, the observation
    adds it), over its whole life (whole_life; late_fade 'per colour': each wavelength fades at its own rate).
    peak_on 'model': sncosmo's set_peakmag sets the peak (at sncosmo's peakphase, on the model's own flux); 'stored':
    the light as written (negative flux set to 0) is then scaled so its brightest step in peak_band is peak_absmag. The
    two differ where the model has negative flux near the peak or sncosmo's peakphase misses the maximum: in
    2026-12-30's check by 0.45 (v19-1994i-corr), 0.35 (v19-2012aw-corr), 0.08 (v19-2013am-corr, v19-2006aj-corr) mag.
    t0 is the model's phase 0 (B maximum for SALT and Hsiao, the explosion for Nugent). Redshift, distance and Milky Way
    dust are the observation's (argus_image.timed); z = 0 is stored to mark it as extragalactic (movable in redshift)."""
    import sncosmo

    found = [r for r in catalogue() if r[0] == name and (version is None or r[1] == version)]
    if not found:
        raise SystemExit(f"no sncosmo model {name!r} {version or ''}")
    name, version, kind, reference = found[-1]  # the latest version, as sncosmo
    source = sncosmo.get_source(name, version=version)  # (sncosmo.Model copies it)
    if host_ebv > 0:
        model = sncosmo.Model(source, effects=[sncosmo.CCM89Dust()], effect_names=["host"], effect_frames=["rest"])
        model.set(hostebv=host_ebv, hostr_v=3.1)
    else:
        model = sncosmo.Model(source)
    model.set(z=0.0, t0=0.0, **(params or {}))
    model.source.set_peakmag(peak_absmag, peak_band, magsys)  # at 10 pc (z = 0: no distance, no redshift); the model's
    #                                                            own copy of the source, before the host's dust
    lo, hi = max(model.minwave(), SN_WAVE_MIN), min(model.maxwave(), WAVE[-1])
    if lo > BAND_RANGE[0] or hi < BAND_RANGE[1]:
        raise SystemExit(f"{name} covers {model.minwave():.0f}-{model.maxwave():.0f} A at rest; the Argus bands need "
                         f"{BAND_RANGE[0]:.0f}-{BAND_RANGE[1]:.0f} A")
    wave = np.arange(np.ceil(lo / 5.0) * 5.0, hi + 1e-6, 5.0)
    time = np.arange(model.mintime(), model.maxtime() + 1e-9, 0.25)
    negative = float(np.mean(np.asarray(model.flux(time, wave)) < 0))
    if late_fade not in ("total", "per colour"):
        raise SystemExit(f"late_fade {late_fade!r}: 'total' or 'per colour'")
    if peak_on not in ("model", "stored"):
        raise SystemExit(f"peak_on {peak_on!r}: 'model' or 'stored'")
    time, flux, t_exp = whole_life(time, np.asarray(model.flux(time, wave), float), per_colour=late_fade == "per colour")
    peak_days, correction = float(model.source.peakphase("bessellb")), 0.0
    if peak_on == "stored":
        stored = sncosmo.Model(sncosmo.TimeSeriesSource(time, wave, flux, zero_before=True))
        with np.errstate(divide="ignore", invalid="ignore"):
            mags = np.asarray(stored.bandmag(peak_band, magsys, time), float)
            brightest = int(np.nanargmin(mags))
            correction = float(peak_absmag - mags[brightest])
            flux = flux * 10 ** (-0.4 * correction)
            peak_days = float(time[brightest] if peak_band == "bessellb" else
                              time[np.nanargmin(np.asarray(stored.bandmag("bessellb", magsys, time), float))])
    attrs = dict(kind=kind, model=name, model_version=str(version), reference=reference, z=0.0, distance_pc=DISTANCE_PC,
                 peak_days=peak_days, explosion_days=t_exp, peak_on=peak_on, peak_correction_mag=correction,
                 model_days=f"{model.mintime():g} to {model.maxtime():g}", negative_fraction_set_to_0=negative,
                 peak_absmag=float(peak_absmag), peak_band=peak_band, peak_magsys=magsys, late_fade=late_fade,
                 host_ebv=float(host_ebv),
                 host_dust=(f"included: CCM89 E(B-V) {host_ebv:g}, R_V 3.1, rest frame" if host_ebv > 0 else
                            "none: the light leaves the supernova without host-galaxy dust; the observation adds it"),
                 params=", ".join(f"{k} = {model.get(k):.6g}" for k in model.param_names if k not in ("z", "t0")))
    return write(out, wave, time, flux, attrs)


# ---------------------------------------------------------------- microlensing
def magnification(separation, rho=0.0):
    """Point lens at separation u (Einstein radii): A = (u^2 + 2) / (u sqrt(u^2 + 4)).
    A disc source of radius rho: A averaged over the disc, summed in rings about the lens. The rings carry A - 1, written
    without cancellation (4 / (sqrt(r^2+4) (r^2 + 2 + r sqrt(r^2+4))) per unit r dr dphi), and the angle each ring spans
    in the disc without cancellation, so A - 1 stays accurate far from the lens (u >> rho), where it is tiny."""
    separation = np.atleast_1d(np.asarray(separation, float))
    if rho <= 0:
        return (separation**2 + 2) / (separation * np.sqrt(separation**2 + 4))
    x, w = np.polynomial.legendre.leggauss(400)
    phi, w_phi = 0.5 * np.pi * (x + 1), 0.5 * np.pi * w
    out = np.empty_like(separation)
    for i, sep in enumerate(separation):
        a = max(rho - sep, 0.0)
        root = np.sqrt(a**2 + 4)
        inside = np.pi * a * 4 / (root + a)  # rings wholly inside the disc: pi (a sqrt(a^2+4) - a^2), exactly
        if sep <= 0:
            out[i] = 1 + inside / (np.pi * rho**2)
            continue
        r_lo = abs(sep - rho)  # rings cut by the disc's edge, r_lo to sep + rho
        centre, half = 0.5 * (r_lo + sep + rho), 0.5 * (sep + rho - r_lo)
        r = centre - half * np.cos(phi)
        arc = 2 * np.arccos(np.clip(1 - (rho**2 - (r - sep) ** 2) / (2 * r * sep), -1, 1))
        q = np.sqrt(r**2 + 4)
        crossed = np.sum(w_phi * half * np.sin(phi) * arc * 4 / (q * (r**2 + 2 + r * q)))
        out[i] = 1 + (inside + crossed) / (np.pi * rho**2)
    return out


def lensing_steps(t_e, u0, rho=0.0):
    """(time in days, magnification A at each): 2001 steps fine near t0 (the closest approach), coarse far from it,
    spanning +-max(10 t_E, 10 d), so a week's observation fits wherever t0 is in it. At the two end steps the source is
    10 Einstein radii or more from the lens: A - 1 is at most about 2e-4 there (0.2 mmag)."""
    width = t_e * max(u0, rho, 1e-3)
    s = np.arcsinh(max(10 * t_e, 10.0) / width)
    time = width * np.sinh(np.linspace(-s, s, 2001))
    return time, magnification(np.sqrt(u0**2 + (time / t_e) ** 2), rho)


def lensed(sed, A, fs):
    """Light at each step: (fs A + 1 - fs) x sed. sed is the whole unlensed light (source and blend, one colour); the
    source is fs of it, the rest an unlensed blend."""
    return (fs * A + 1 - fs)[:, None] * sed[None, :]


def make_microlensing(out, t_e, u0, bp_rp, rho=0.0, fs=1.0):
    """The MESA template star of colour bp_rp (its own light, at 10 pc), magnified: light = (fs A + 1 - fs) x the star.
    fs: the source's share of the baseline light (the rest an unlensed blend). How far and how bright: the
    observation's (it places the whole system, source and blend, at one distance)."""
    templates = Templates()
    i = templates.index(bp_rp)
    sed = np.interp(WAVE, templates.wave.value, templates.flux[i])  # f_lambda at 10 pc (seds.Templates)
    base_mag = rho_mag(WAVE, sed)
    time, A = lensing_steps(t_e, u0, rho)
    flux = lensed(sed, A, fs)
    peak_mag = rho_mag(WAVE, sed * (fs * A.max() + 1 - fs))
    attrs = dict(kind="microlensing", model="microlensing", reference="Paczynski 1986", z=float("nan"), peak_days=0.0,
                 distance_pc=DISTANCE_PC,
                 params=f"t_E {t_e:g} d, u0 {u0:g}, rho {rho:g}, fs {fs:g}; source rho {base_mag:.2f} at 10 pc (AB), "
                        f"BP-RP {bp_rp:g} (template {templates.colour[i]:.2f}); peak A {A.max():.1f} (rho {peak_mag:.2f})")
    return write(out, WAVE, time, flux, attrs)


def make_microlensing_star(out, source_type, teff, logg, mh, radius_rsun, t_e, u0, rho=0.0, fs=1.0, sources="",
                           lens=None, physics=None):
    """A star from the atmosphere grid (teff, logg, mh; config.toml [colors] stellar_atm) of radius radius_rsun, its own
    light at 10 pc, magnified as make_microlensing does: light = (fs A + 1 - fs) x the star, the same time steps.
    The star is the whole unlensed light (the source fs of it, the rest an unlensed blend of the same colour), so its
    quiet magnitudes are the baseline's. How far and how bright: the observation's.
    lens: optional dict (teff, logg, radius_rsun, distance_ratio = D_L / D_S, mh) of a luminous lens: its own light,
    unmagnified, is then the blend instead of fs (fs is derived, the source's share in rho), and since the template is
    the system seen from 10 pc at the source's distance, the lens is put at 10 pc x distance_ratio (brighter by
    (D_S / D_L)^2). physics: optional dict of the event's physical parameters, copied into meta.json."""
    from synthstar import binary
    from synthstar.flares import argus_ab, quiet_surface

    sed = quiet_surface(teff, logg, mh) * (radius_rsun * RSUN / (DISTANCE_PC * PC)) ** 2  # f_lambda at 10 pc
    time, A = lensing_steps(t_e, u0, rho)
    lens_attrs = {}
    if lens:  # a luminous lens: its own light, unmagnified, is the blend (fs is then ignored and derived)
        lens_sed = quiet_surface(lens["teff"], lens["logg"], lens.get("mh", 0.0)) * (
            lens["radius_rsun"] * RSUN / (lens["distance_ratio"] * DISTANCE_PC * PC)) ** 2
        flux = A[:, None] * sed[None, :] + lens_sed[None, :]
        peak = sed * A.max() + lens_sed
        fs = float(10 ** (-0.4 * (argus_ab(sed, "rho") - argus_ab(sed + lens_sed, "rho"))))  # source share, rho band
        if not np.isfinite(fs):  # Argus filters not installed: the share in 5500-7500 A
            band = (WAVE >= 5500) & (WAVE <= 7500)
            fs = float(sed[band].sum() / (sed + lens_sed)[band].sum())
        lens_attrs = dict(lens_teff=float(lens["teff"]), lens_logg=float(lens["logg"]),
                          lens_radius_rsun=float(lens["radius_rsun"]), lens_distance_ratio=float(lens["distance_ratio"]),
                          lens_rho=argus_ab(lens_sed, "rho"), lens_beta=argus_ab(lens_sed, "beta"))
        sed = sed + lens_sed  # the baseline: source and lens
    else:
        flux = lensed(sed, A, fs)
        peak = sed * (fs * A.max() + 1 - fs)
    quiet = dict(G=float(binary.vega_mag(WAVE, sed, "G")), beta=argus_ab(sed, "beta"), rho=argus_ab(sed, "rho"))
    attrs = dict(kind="microlensing", model="microlensing_star", reference="Paczynski 1986; source: " + sources,
                 z=float("nan"), peak_days=0.0, distance_pc=DISTANCE_PC, source_type=source_type,
                 source_teff=float(teff), source_logg=float(logg), source_mh=float(mh), source_radius_rsun=float(radius_rsun),
                 t_e=float(t_e), u0=float(u0), rho=float(rho), fs=float(fs), peak_A=float(A.max()),
                 end_steps_A_minus_1=float(max(A[0], A[-1]) - 1), quiet_G=quiet["G"], quiet_beta=quiet["beta"],
                 quiet_rho=quiet["rho"], peak_beta=argus_ab(peak, "beta"), peak_rho=argus_ab(peak, "rho"),
                 **lens_attrs, **{k: (float(v) if isinstance(v, (int, float)) else str(v)) for k, v in (physics or {}).items()},
                 params=f"t_E {t_e:g} d, u0 {u0:g}, rho {rho:g}, fs {fs:g}; {source_type} source {teff:g} K, log g "
                        f"{logg:g}, [M/H] {mh:g}, R {radius_rsun:g} Rsun; baseline at 10 pc G {quiet['G']:.2f} (Vega), "
                        f"rho {quiet['rho']:.2f} (AB); peak A {A.max():.1f}")
    return write(out, WAVE, time, flux, attrs)


# ---------------------------------------------------------------- dwarf nova
def wd_radius(m_wd):
    """White-dwarf radius (cm), Nauenberg 1972."""
    x = m_wd / 1.44
    return 0.0112 * RSUN * np.sqrt(x ** (-2 / 3) - x ** (2 / 3))


def planck(wave, t):
    """B_lambda (erg/s/cm2/A/sr), wave in A."""
    lam = wave * 1e-8
    with np.errstate(over="ignore"):
        return 2 * H * C**2 / lam**5 / np.expm1(H * C / (lam * K_B * t)) * 1e-8


def disc_flux(wave, mdot, m_wd, r_in, r_out, incl, d_pc):
    """A steady disc as blackbody rings, T^4 = 3 G M Mdot / (8 pi sigma R^3) (1 - sqrt(r_in / R)), seen at incl."""
    edges = np.geomspace(r_in, r_out, 301)
    r, dr = np.sqrt(edges[1:] * edges[:-1]), np.diff(edges)
    t4 = 3 * G * m_wd * MSUN * mdot / (8 * np.pi * SIGMA_SB * r**3) * (1 - np.sqrt(r_in / r))
    t = np.maximum(t4, 0) ** 0.25
    area = 2 * np.pi * r * dr
    return np.cos(np.radians(incl)) / (d_pc * PC) ** 2 * np.sum(planck(wave[None, :], t[:, None]) * area[:, None], axis=0)


def make_dwarf_nova(out, mdot_q, mdot_peak, t_rise, plateau, tau_decay, r_out, t_wd, m_wd=0.8, incl=60.0):
    """Mdot (Msun/yr): mdot_q, then from t0 an exponential rise to mdot_peak over t_rise days, plateau days at the peak,
    an exponential decay (e-folding tau_decay) back to mdot_q. Light: the disc (white dwarf to r_out Rsun) plus the
    white dwarf as a blackbody. From 3 days before t0 until Mdot is within 1% of mdot_q."""
    r_in = wd_radius(m_wd)
    end_peak = t_rise + plateau
    end = end_peak + tau_decay * np.log(100 * mdot_peak / mdot_q)
    time = np.unique(np.r_[np.linspace(-3.0, 0, 31), np.linspace(0, end, 1200)])
    with np.errstate(over="ignore"):
        mdot = np.where(time <= 0, mdot_q,
                        np.where(time <= t_rise, mdot_q * (mdot_peak / mdot_q) ** (time / t_rise),
                                 np.where(time <= end_peak, mdot_peak,
                                          np.maximum(mdot_peak * np.exp(-(time - end_peak) / tau_decay), mdot_q))))
    white_dwarf = np.pi * planck(WAVE, t_wd) * (r_in / (DISTANCE_PC * PC)) ** 2
    flux = np.array([disc_flux(WAVE, m * MSUN / YEAR, m_wd, r_in, r_out * RSUN, incl, DISTANCE_PC) for m in mdot]) + white_dwarf
    rho_q, rho_p = rho_mag(WAVE, flux[0]), rho_mag(WAVE, flux[int(np.argmax(mdot))])
    attrs = dict(kind="dwarf nova", model="dwarf_nova", reference="Shakura & Sunyaev 1973; Nauenberg 1972",
                 z=float("nan"), peak_days=float(t_rise), distance_pc=float(DISTANCE_PC),
                 params=f"Mdot {mdot_q:g} -> {mdot_peak:g} Msun/yr (rise {t_rise:g} d, plateau {plateau:g} d, decay e-fold "
                        f"{tau_decay:g} d); M_wd {m_wd:g}, T_wd {t_wd:g} K, r_out {r_out:g} Rsun, i {incl:g} deg, "
                        f"at 10 pc: rho {rho_q:.2f} quiescent, {rho_p:.2f} peak")
    return write(out, WAVE, time, flux, attrs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?")
    p.add_argument("out", nargs="?", type=Path)
    p.add_argument("--list", action="store_true")
    p.add_argument("--peak-absmag", type=float)
    p.add_argument("--peak-band", default="bessellb")
    p.add_argument("--magsys", default="ab")
    p.add_argument("--host-ebv", type=float, default=0.0)
    p.add_argument("--param", action="append", default=[], help="model parameter, e.g. x1=0.5 (repeatable)")
    a = p.parse_args()
    if a.list:
        for name, version, kind, ref in sorted(catalogue(), key=lambda r: (r[2], r[0])):
            print(f"{kind:10s} {name:22s} {version:8s} {ref}")
    else:
        params = {k: float(v) for k, v in (s.split("=") for s in a.param)}
        print(make_sncosmo(a.out, a.model, a.peak_absmag, a.peak_band, a.magsys, params, a.host_ebv))
