"""Satellite and debris glints: sunlight reflected off a flat shiny surface of a satellite or piece of debris as it
turns, a flash of 0.001-0.3 s, single or repeating while the object tumbles.

The spectrum is the Sun's (atmosphere grid, 5772 K, log g 4.44, [M/H] 0) times a grey reflectance (Tyson et al. 2024;
no measured glint colours were found). Each flash is a Gaussian in time. Between flashes the object reflects a steady,
much fainter light (2-10 mag below the flash peak: ZTF at least 2-4 mag, Mini-MegaTORTORA at least 4-6 mag, quoted by
Karpov & Peloton 2022).

Brightness: a glint has no distance in the stellar sense, so the stored flux is the flux **at the observer** (above the
atmosphere), with the peak of the brightest flash at `peak_G` (Vega). The image maker must not apply a stellar distance
to it. Motion (angular speed, direction), the orbit class and the sky-placement rules (Earth's shadow, the extra rate
near the equator) are recorded in the metadata for the image maker, which places and moves the object.

Time steps: each flash is sampled at 11 points over +-4 sigma (0.8 sigma apart), with one steady row 6 sigma before
and after, so a trapezoid integral over any exposure gives the flash's total light to better than 0.001 mag; stored
as float64 days from the first flash."""
import numpy as np

from synthstar import binary
from synthstar.flares import argus_ab
from synthstar.transients import WAVE, write

SUN = dict(teff=5772.0, logg=4.44, mh=0.0)
FWHM_SIGMA = 2 * np.sqrt(2 * np.log(2))
SAMPLES = np.linspace(-4.0, 4.0, 11)  # in sigma
DAY = 86400.0


def sun_surface():
    wave, flux = binary.surface_sed(**SUN)
    return np.interp(WAVE, wave, flux)


def time_steps(t_flash_s, sigma_s):
    """Sample times (s): each flash at SAMPLES sigma, one steady row at +-6 sigma (the flash tail there is 1.5e-8 of its peak); flashes closer than that share rows."""
    t = np.concatenate([tf + np.r_[-6.0, SAMPLES, 6.0] * sigma_s for tf in t_flash_s])
    return np.unique(t)


def light(t, t_flash_s, peak_rel, sigma_s, steady_rel):
    """Light relative to the brightest flash's peak at times t (s)."""
    y = np.full(t.shape, steady_rel)
    for tf, a in zip(t_flash_s, peak_rel):
        y += a * np.exp(-0.5 * ((t - tf) / sigma_s) ** 2)
    return y


def make_glint(out, seed, peak_G, fwhm_s, n_flashes, period_s, flash_scatter_mag, steady_below_mag, orbit_class,
               rate_arcsec_s, position_angle_deg, shadow_radius_deg, sources=""):
    rng = np.random.default_rng(seed)
    sigma = fwhm_s / FWHM_SIGMA
    t_flash = np.arange(n_flashes) * period_s
    dmag = rng.normal(0.0, flash_scatter_mag, n_flashes) if n_flashes > 1 else np.zeros(1)
    peak_rel = 10 ** (-0.4 * (dmag - dmag.min()))  # the brightest flash is 1
    steady_rel = 10 ** (-0.4 * steady_below_mag)
    t = time_steps(t_flash, sigma)
    y = light(t, t_flash, peak_rel, sigma, steady_rel)
    sun = sun_surface()
    scale = 10 ** (-0.4 * (peak_G - binary.vega_mag(WAVE, sun, "G")))  # the Sun's spectrum at G = peak_G
    unit = sun * scale / (1 + steady_rel)  # the brightest flash's peak (with the steady light) is at peak_G
    flux = (y[:, None] * unit[None, :]).astype(np.float32)
    total_s = float(np.sum(peak_rel) * np.sqrt(2 * np.pi) * sigma)  # flash light in seconds at the brightest peak
    attrs = dict(
        kind="glint", model="glint", reference="Sun: atmosphere grid 5772 K, log g 4.44; grey reflectance; " + (
        sources or "Nir et al. 2021; Karpov & Peloton 2022; Tanaka et al. 2025; Corbett et al. 2020; Tyson et al. 2024"),
        z=float("nan"), distance_pc=float("nan"),
        brightness="flux at the observer (above the atmosphere); not at 10 pc; no distance to apply",
        peak_G=float(peak_G), peak_beta=argus_ab(unit * (1 + steady_rel), "beta"), peak_rho=argus_ab(unit * (1 + steady_rel), "rho"),
        steady_G=float(peak_G + 2.5 * np.log10((1 + steady_rel) / steady_rel)), steady_below_mag=float(steady_below_mag),
        fwhm_s=float(fwhm_s), n_flashes=int(n_flashes), period_s=float(period_s) if n_flashes > 1 else float("nan"),
        flash_t_s=[float(x) for x in t_flash], flash_dmag=[float(x - dmag.min()) for x in dmag],
        flash_light_s=total_s,  # the flashes' light as seconds of the brightest peak
        flashes_G_60s=float(peak_G + 2.5 * np.log10(60.0 / total_s)) if n_flashes * period_s <= 60 else float("nan"),
        orbit_class=orbit_class, rate_arcsec_s=float(rate_arcsec_s), position_angle_deg=float(position_angle_deg),
        shadow_radius_deg=float(shadow_radius_deg),
        placement="image maker: no glint within shadow_radius_deg of the antisolar point; moves at rate_arcsec_s "
                  "along position_angle_deg (east of north) during and between flashes; rate per sky area about 2x "
                  "within 20 deg of the celestial equator and 0.45x beyond (Tanaka et al. 2025)",
        reflectance="grey", averaged_over_exposure=False, seed=int(seed),
        params=f"{n_flashes} flash(es) of FWHM {fwhm_s:.3g} s" + (f", every {period_s:.3g} s" if n_flashes > 1 else "")
               + f"; peak G {peak_G:.2f}; steady light {steady_below_mag:.1f} mag below; {orbit_class} orbit, "
                 f"{rate_arcsec_s:.3g} arcsec/s at PA {position_angle_deg:.0f} deg; seed {seed}")
    return write(out, WAVE, (t / DAY).astype(np.float64), flux, attrs)
