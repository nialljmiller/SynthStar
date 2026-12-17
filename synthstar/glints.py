"""Satellite and debris glints from a physical model: a flat reflecting facet on a tumbling object in Earth orbit.

Geometry and formalism (the specular lobe of a BRDF, approximated by a Gaussian; Phong-type models are the usual form,
e.g. Fankhauser et al. 2023, Lu et al. 2024):
- The Sun is a disc of angular radius ALPHA. A flat facet with RMS surface-slope error `roughness_rad` reflects it into
  a beam whose angular profile is taken as a 2-D Gaussian with sigma_beam^2 = (ALPHA/2)^2 + (2 roughness)^2 (a uniform
  disc has an RMS of ALPHA/2 per axis; a slope error tilts the reflected ray by twice the slope).
- Peak flux at the observer, at the beam's centre: F_peak = F_sun(1 AU) x reflectivity x area x cos(incidence) /
  (2 pi sigma_beam^2 x range^2): the reflected sunlight spread over the beam's solid angle.
- The object tumbles with period `spin_period_s`; each turn the beam sweeps across the observer at 2 x omega x
  `sweep_factor` (2 omega when the spin axis is perpendicular to the facet normal), so each flash is a Gaussian in time
  with sigma_t = sigma_beam / (2 omega sweep_factor).
- The beam's path passes `offset_sigma` beam-sigmas from the observer at closest approach. That offset changes as the
  object moves across the sky: the facet normal bisects the Sun and observer directions, so the beam drifts at half the
  object's angular speed (`rate_arcsec_s`). Flash k is dimmed by exp(-b_k^2 / 2 sigma_beam^2), with b_k the offset at its
  time; flashes more than 7.5 mag below the brightest, or more than 5 minutes from closest approach, are not kept. Slow tumblers or fast-moving objects give a single
  flash; slow drift and fast tumbling give long sequences.
- Steady light between flashes: the object's diffuse reflection, a Lambert sphere of cross-section `body_area_m2` and
  geometric albedo `albedo` at phase angle `phase_deg`: F = F_sun(1 AU) x albedo x (body_area / pi) / range^2 x Phi,
  Phi(phase) = (sin phase + (pi - phase) cos phase) / pi.
- Spectrum: the Sun (atmosphere grid, 5772 K, log g 4.44) times a grey reflectance for both the facet and the body.

Brightness is the flux **at the observer** (above the atmosphere); `distance_pc` is NaN and the image maker must not
apply a stellar distance. Motion and sky placement (Earth's shadow, more glints near the equator) are in the metadata.
Time steps: each flash at 11 points over +-4 sigma_t (0.8 sigma apart) and one steady row 6 sigma_t either side;
float64 days from the brightest flash."""
import numpy as np

from synthstar import binary
from synthstar.flares import argus_ab
from synthstar.transients import WAVE, write

SUN = dict(teff=5772.0, logg=4.44, mh=0.0)
RSUN_M, AU_M = 6.957e8, 1.495978707e11
ALPHA = RSUN_M / AU_M  # rad, the Sun's angular radius at 1 AU
FWHM_SIGMA = 2 * np.sqrt(2 * np.log(2))
SAMPLES = np.linspace(-4.0, 4.0, 11)  # in sigma_t
KEEP = 10 ** (-0.4 * 7.5)  # flashes fainter than this share of the brightest are not kept
SEQUENCE_S = 600.0  # a sequence is kept within half of this either side of closest approach (file size; ten 60 s exposures)
DAY = 86400.0
ARCSEC = np.pi / 180 / 3600


def sun_at_earth():
    wave, flux = binary.surface_sed(**SUN)
    return np.interp(WAVE, wave, flux) * ALPHA ** 2


def lambert_phase(phase_deg):
    p = np.radians(phase_deg)
    return float((np.sin(p) + (np.pi - p) * np.cos(p)) / np.pi)


def flashes(spin_period_s, spin_phase, offset_sigma, rate_arcsec_s, sigma_beam):
    """Flash times (s, the brightest at 0), relative peaks (the brightest 1) and the brightest flash's dimming by the
    path offset, as the beam's path drifts past the observer; None when no turn falls while the observer is in the beam."""
    drift = 0.5 * rate_arcsec_s * ARCSEC / sigma_beam  # beam sigmas per second
    half = min(np.sqrt(max(2 * np.log(1 / KEEP) - offset_sigma ** 2, 0.0)) / drift, SEQUENCE_S / 2)  # s either side
    k = np.arange(np.ceil(-half / spin_period_s - spin_phase), np.floor(half / spin_period_s - spin_phase) + 1)
    t = (k + spin_phase) * spin_period_s
    if t.size == 0:  # the beam's path crosses the observer between two turns: no glint on this pass
        return None
    rel = np.exp(-0.5 * (offset_sigma ** 2 + (drift * t) ** 2))
    keep = rel >= KEEP * rel.max()
    t, rel = t[keep], rel[keep]
    i = int(np.argmax(rel))
    return t - t[i], rel / rel[i], float(rel[i])


def time_steps(t_flash_s, sigma_s):
    t = np.concatenate([tf + np.r_[-6.0, SAMPLES, 6.0] * sigma_s for tf in t_flash_s])
    return np.unique(t)


def light(t, t_flash_s, peak_rel, sigma_s, steady_rel):
    y = np.full(t.shape, steady_rel)
    for tf, a in zip(t_flash_s, peak_rel):
        y += a * np.exp(-0.5 * ((t - tf) / sigma_s) ** 2)
    return y


def derived(facet_area_m2, reflectivity, roughness_rad, incidence_deg, offset_sigma, spin_period_s, spin_phase,
            sweep_factor, body_area_m2, albedo, phase_deg, range_km, rate_arcsec_s):
    """The light curve's quantities (no spectrum): flash times, relative peaks, sigma_t (s), peak and steady flux as
    fractions of the Sun's flux at 1 AU."""
    d = range_km * 1e3
    sigma_beam = float(np.hypot(ALPHA / 2, 2 * roughness_rad))
    sigma_t = sigma_beam / (2 * (2 * np.pi / spin_period_s) * sweep_factor)
    found = flashes(spin_period_s, spin_phase, offset_sigma, rate_arcsec_s, sigma_beam)
    if found is None:
        return None
    t_flash, peak_rel, closest = found
    peak = reflectivity * facet_area_m2 * np.cos(np.radians(incidence_deg)) / (2 * np.pi * sigma_beam ** 2 * d ** 2) * closest
    steady = albedo * body_area_m2 / np.pi / d ** 2 * lambert_phase(phase_deg)
    return t_flash, peak_rel, sigma_t, sigma_beam, float(peak), float(steady)


def make_glint(out, facet_area_m2, reflectivity, roughness_rad, incidence_deg, offset_sigma, spin_period_s, spin_phase,
               sweep_factor, body_area_m2, albedo, phase_deg, range_km, orbit_class, rate_arcsec_s, position_angle_deg,
               shadow_radius_deg, sources=""):
    sun = sun_at_earth()
    found = derived(
        facet_area_m2, reflectivity, roughness_rad, incidence_deg, offset_sigma, spin_period_s, spin_phase,
        sweep_factor, body_area_m2, albedo, phase_deg, range_km, rate_arcsec_s)
    if found is None:
        raise SystemExit("no flash: the beam crosses the observer between two turns (not a glint on this pass)")
    t_flash, peak_rel, sigma_t, sigma_beam, peak, steady = found
    t = time_steps(t_flash, sigma_t)
    y = light(t, t_flash, peak_rel, sigma_t, steady / peak)
    flux = (y[:, None] * (sun * peak)[None, :]).astype(np.float32)
    g = lambda f: float(binary.vega_mag(WAVE, f, "G"))
    flash_light_s = float(np.sum(peak_rel) * np.sqrt(2 * np.pi) * sigma_t)
    attrs = dict(
        kind="glint", model="glint (flat tumbling facet)", reference="Sun: atmosphere grid 5772 K, log g 4.44; grey "
        "reflectance; specular lobe as a Gaussian (Phong-type BRDF; Fankhauser et al. 2023); " + sources,
        z=float("nan"), distance_pc=float("nan"),
        brightness="flux at the observer (above the atmosphere); not at 10 pc; no distance to apply",
        peak_G=g(sun * (peak + steady)), peak_beta=argus_ab(sun * (peak + steady), "beta"),
        peak_rho=argus_ab(sun * (peak + steady), "rho"), steady_G=g(sun * steady),
        fwhm_s=float(FWHM_SIGMA * sigma_t), n_flashes=int(t_flash.size),
        period_s=float(spin_period_s), flash_t_s=[float(x) for x in t_flash],
        flash_dmag=[float(-2.5 * np.log10(x)) for x in peak_rel], flash_light_s=flash_light_s,
        flashes_G_60s=g(sun * peak * flash_light_s / 60.0) if np.ptp(t_flash) <= 60 else float("nan"),
        beam_sigma_deg=float(np.degrees(sigma_beam)),
        facet_area_m2=float(facet_area_m2), reflectivity=float(reflectivity), roughness_rad=float(roughness_rad),
        incidence_deg=float(incidence_deg), offset_sigma=float(offset_sigma), spin_period_s=float(spin_period_s), spin_phase=float(spin_phase),
        sweep_factor=float(sweep_factor), body_area_m2=float(body_area_m2), albedo=float(albedo),
        phase_deg=float(phase_deg), range_km=float(range_km),
        orbit_class=orbit_class, rate_arcsec_s=float(rate_arcsec_s), position_angle_deg=float(position_angle_deg),
        shadow_radius_deg=float(shadow_radius_deg),
        placement="image maker: no glint within shadow_radius_deg of the antisolar point; moves at rate_arcsec_s "
                  "along position_angle_deg (east of north) during and between flashes; rate per sky area about 2x "
                  "within 20 deg of the celestial equator and 0.45x beyond (Tanaka et al. 2025)",
        reflectance="grey", averaged_over_exposure=False,
        params=f"{orbit_class} orbit at {range_km:.0f} km; facet {facet_area_m2:.3g} m2, reflectivity {reflectivity:.2f}, "
               f"roughness {roughness_rad:.3g} rad; spin {spin_period_s:.3g} s; {t_flash.size} flash(es) of FWHM "
               f"{FWHM_SIGMA * sigma_t:.3g} s; peak G {g(sun * (peak + steady)):.2f}, steady G {g(sun * steady):.2f}")
    return write(out, WAVE, (t / DAY).astype(np.float64), flux, attrs)
