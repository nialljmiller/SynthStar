"""Transients: intrinsic SEDs (at 10 pc, at rest, before any dust) against days since t0 (the physics is in
synthstar/transients.py). When t0 is, the distance, a supernova's redshift and the dust are the observation's."""
from .. import transients as T
from . import REQUIRED, Generator


def supernova(folder, k, name):
    params = {key: float(value) for key, value in k["params"].items()}
    return T.make_sncosmo(folder / "sed.h5", k["model"], k["M"], k["band"], k["magsys"], params,
                          k["host_ebv"], k["version"] or None)


def microlensing(folder, k, name):
    return T.make_microlensing(folder / "sed.h5", k["tE"], k["u0"], k["bp_rp"], k["rho"], k["fs"])


def microlensing_star(folder, k, name):
    return T.make_microlensing_star(folder / "sed.h5", k["source_type"], k["teff"], k["logg"], k["mh"], k["radius_rsun"],
                                    k["tE"], k["u0"], k["rho"], k["fs"], k["sources"], k["lens"] or None,
                                    k["physics"] or None)


def dwarf_nova(folder, k, name):
    return T.make_dwarf_nova(folder / "sed.h5", k["mdot_q"], k["mdot_peak"], k["t_rise"], k["plateau"],
                             k["tau_decay"], k["r_out"], k["t_wd"], k["m_wd"], k["incl"])


def dwarf_nova_cycle(folder, k, name):
    from .. import dwarfnova
    return dwarfnova.make_dwarf_nova_cycle(folder / "sed.h5", *(k[x] for x in (
        "dn_type", "p_orb_h", "t_cycle_days", "span_days", "m_wd", "t_wd", "r_out", "incl", "abs_g_quiet",
        "fwhm_flicker", "seed", "wz_amplitude", "standstill_p", "sky_weight", "sources", "abs_v_peak", "amp_scatter")))


def flare_star(folder, k, name):
    from .. import flares
    return flares.make_flare_star(folder / "sed.h5", k["host_type"], k["teff"], k["logg"], k["mh"], k["radius_rsun"],
                                  k["days"], k["seed"], k["rate33"], k["alpha"], k["e_min"], k["e_max"],
                                  k["fwhm_e33_min"], k["fwhm_slope"], k["fwhm_scatter"], k["t_peak_k"], k["t_peak_slope"],
                                  k["t_peak_scatter"], k["t_end_k"], k["t_end_scatter"], k["sources"])


def glint(folder, k, name):
    from .. import glints
    return glints.make_glint(folder / "sed.h5", k["seed"], k["peak_G"], k["fwhm_s"], k["n_flashes"], k["period_s"],
                             k["flash_scatter_mag"], k["steady_below_mag"], k["orbit_class"], k["rate_arcsec_s"],
                             k["position_angle_deg"], k["shadow_radius_deg"], k["sources"])


GENERATORS = [
    Generator("supernova", "transient", "sncosmo",
              "any sncosmo model (python -m synthstar.transients --list), rest frame at 10 pc, scaled to a peak absolute "
              "magnitude, from explosion (a fireball rise before the model's first step) until faded to 1e-4 of its peak "
              "(transients.whole_life); t0 is the model's phase 0. Its redshift is the observation's",
              dict(model=(REQUIRED, "sncosmo source name, e.g. salt3, hsiao, nugent-sn2p"),
                   M=(REQUIRED, "rest-frame peak absolute magnitude in `band`"),
                   band=("bessellb", "sncosmo bandpass of M"),
                   magsys=("ab", "magnitude system of M"),
                   host_ebv=(0.0, "host-galaxy E(B-V), CCM89 R_V 3.1, rest frame"),
                   version=("", "sncosmo model version (default: sncosmo's)"),
                   params=({}, "the model's own parameters, e.g. {x1 = 0, c = 0} for SALT2/3")),
              supernova, "Barbary et al. (sncosmo); the model's own reference"),
    Generator("microlensing", "transient", "point lens",
              "point-lens microlensing of a point or uniform-disc source, achromatic; the source a MESA template SED "
              "(written in this repo), the template's own light at 10 pc; t0 is the closest approach",
              dict(tE=(REQUIRED, "Einstein time (days)"),
                   u0=(REQUIRED, "impact parameter (Einstein radii)"),
                   bp_rp=(REQUIRED, "the source's intrinsic BP-RP (picks the MESA template)"),
                   rho=(0.0, "source radius (Einstein radii); 0 = a point source"),
                   fs=(1.0, "the source's fraction of the baseline light; 1 = no blend")),
              microlensing, "Paczynski 1986"),
    Generator("microlensing star", "transient", "point lens",
              "point-lens microlensing of a point or uniform-disc source, achromatic, as `microlensing`; the star a "
              "spectrum from the atmosphere grid (config.toml [colors] stellar_atm) of the given Teff, log g, [M/H] and "
              "radius, its own light at 10 pc (the whole baseline: the source is fs of it); t0 is the closest approach",
              dict(source_type=(REQUIRED, "MS_F, MS_G, MS_K, MS_M, subgiant or giant (a label; the physics is in the "
                                          "other keys)"),
                   teff=(REQUIRED, "the star's effective temperature (K)"),
                   logg=(REQUIRED, "the star's log g (cgs)"),
                   mh=(0.0, "the star's [M/H]"),
                   radius_rsun=(REQUIRED, "the star's radius (Rsun)"),
                   tE=(REQUIRED, "Einstein time (days)"),
                   u0=(REQUIRED, "impact parameter (Einstein radii)"),
                   rho=(0.0, "source radius (Einstein radii); 0 = a point source"),
                   fs=(1.0, "the source's fraction of the baseline light; 1 = no blend"),
                   sources=("", "references of the star's parameters"),
                   lens=({}, "a luminous lens {teff, logg, radius_rsun, distance_ratio = D_L/D_S, mh}: its own light is "
                             "the blend (fs ignored, derived); empty = no lens light"),
                   physics=({}, "the event's physical parameters (lens mass, distances, velocities), copied to meta.json")),
              microlensing_star, "Paczynski 1986; see sources"),
    Generator("dwarf nova", "transient", "steady disc",
              "dwarf-nova outburst: a steady optically thick disc whose accretion rate rises, plateaus and decays, plus "
              "the white dwarf as a blackbody; no donor, bright spot or lines (written in this repo); t0 is the start of "
              "the rise; at 10 pc",
              dict(mdot_q=(REQUIRED, "quiescent accretion rate (Msun/yr)"),
                   mdot_peak=(REQUIRED, "outburst accretion rate (Msun/yr)"),
                   t_rise=(REQUIRED, "rise time (days, exponential in Mdot)"),
                   plateau=(REQUIRED, "days at the peak rate"),
                   tau_decay=(REQUIRED, "e-folding time of the decline (days)"),
                   r_out=(REQUIRED, "disc outer radius (Rsun)"),
                   t_wd=(REQUIRED, "white-dwarf temperature (K)"),
                   m_wd=(0.8, "white-dwarf mass (Msun)"),
                   incl=(60.0, "inclination (deg)")),
              dwarf_nova, "Shakura & Sunyaev 1973; Frank, King & Raine 2002; Nauenberg 1972"),
    Generator("dwarf nova cycle", "transient", "steady disc, published outburst statistics",
              "a span_days stretch of a dwarf nova's light curve (normal and wide outbursts, superoutbursts with "
              "superhumps, Z Cam standstills) from published outburst statistics, the light at each step a steady disc "
              "(accretion rate set so Argus rho follows the light curve) plus the white dwarf; flicker as separate "
              "datasets (flicker_time_days, flicker_factor [beta, rho], flicker_scale) the image maker multiplies in "
              "(synthstar/dwarfnova.py); at 10 pc; t = 0 is the start of the stretch",
              dict(dn_type=(REQUIRED, "U Gem, Z Cam, SU UMa or WZ Sge"),
                   p_orb_h=(REQUIRED, "orbital period (h)"),
                   t_cycle_days=(REQUIRED, "mean normal-outburst cycle (days; WZ Sge: unused)"),
                   span_days=(120.0, "length of the stretch (days)"),
                   m_wd=(0.8, "white-dwarf mass (Msun)"),
                   t_wd=(REQUIRED, "white-dwarf temperature (K)"),
                   r_out=(REQUIRED, "disc outer radius (Rsun)"),
                   incl=(60.0, "inclination (deg)"),
                   abs_g_quiet=(REQUIRED, "quiescent absolute Gaia G (sets the quiescent accretion rate)"),
                   abs_v_peak=(None, "absolute Johnson V of the star's mean normal-outburst maximum (WZ Sge: of its "
                                     "superoutburst maximum) as seen at i = 56.7 deg (the peak relations' direction-"
                                     "averaged disc); sets the peak accretion rate, and with abs_g_quiet the star's "
                                     "mean amplitude; none: amplitudes from the cycle length (2026-12-18 library)"),
                   amp_scatter=(None, "with abs_v_peak: outburst-to-outburst scatter of the amplitude (mag; default "
                                      "0.25, synthstar/dwarfnova.py AMP_SCATTER)"),
                   fwhm_flicker=(0.2, "flicker strength in quiescence: FWHM of the rho magnitude distribution (mag)"),
                   seed=(REQUIRED, "random seed of the light curve and flicker"),
                   wz_amplitude=(0.0, "WZ Sge: superoutburst amplitude (mag)"),
                   standstill_p=(0.0, "Z Cam: chance that an outburst ends in a standstill"),
                   sky_weight=(1.0, "relative number on the sky of stretches like this one (see the library design)"),
                   sources=("", "references of the parameters")),
              dwarf_nova_cycle, "Shakura & Sunyaev 1973; outburst statistics: synthstar/dwarfnova.py RELATIONS"),
    Generator("flare star", "transient", "blackbody flares",
              "a quiet star (atmosphere grid) flaring at random over `days`: each flare a blackbody patch whose share of "
              "the disc follows the Tovar Mendoza et al. 2022 shape and whose temperature cools as it fades; energies "
              "from a power law, widths from energy; the quiet star before, between and after the flares; at 10 pc. "
              "Not averaged over an exposure (the image maker does that); no hydrogen emission lines (synthstar/flares.py)",
              dict(host_type=(REQUIRED, "early_M, mid_late_M, K or sun_like (a label; the physics is in the other keys)"),
                   teff=(REQUIRED, "host effective temperature (K)"),
                   logg=(REQUIRED, "host log g (cgs)"),
                   mh=(0.0, "host [M/H]"),
                   radius_rsun=(REQUIRED, "host radius (Rsun)"),
                   days=(10.0, "model span (days); quiet light outside the flares"),
                   seed=(REQUIRED, "random seed of the flare draw"),
                   rate33=(REQUIRED, "flares per day with bolometric energy above 1e33 erg"),
                   alpha=(REQUIRED, "power-law index of dN/dE ~ E^-alpha"),
                   e_min=(REQUIRED, "smallest bolometric flare energy (erg)"),
                   e_max=(REQUIRED, "largest bolometric flare energy (erg)"),
                   fwhm_e33_min=(REQUIRED, "true FWHM (minutes) of a 1e33 erg flare"),
                   fwhm_slope=(REQUIRED, "FWHM ~ E^fwhm_slope"),
                   fwhm_scatter=(0.2, "scatter of log10 FWHM (dex)"),
                   t_peak_k=(14000.0, "median blackbody temperature at the peak of a 1e34 erg flare (K; Howard et al. "
                                      "2020, whose g'-band energies are 0.7-0.9 x the code's: synthstar/flares.py)"),
                   t_peak_slope=(0.128, "T_peak ~ E^t_peak_slope (Howard et al. 2020, Table 2)"),
                   t_peak_scatter=(0.14, "scatter of log10 T_peak (dex; ASSUMED)"),
                   t_end_k=(8000.0, "temperature as a flare fades (K; Kowalski et al. 2013)"),
                   t_end_scatter=(600.0, "scatter of t_end_k (K)"),
                   sources=("", "references of the drawn parameters")),
              flare_star, "Tovar Mendoza et al. 2022; Shibayama et al. 2013; see sources"),
    Generator("glint", "transient", "reflected sunlight",
              "a satellite or debris glint: the Sun's spectrum (grey reflectance) in one Gaussian flash or a tumbling "
              "sequence, on a much fainter steady reflection; flux at the observer (no distance); motion, orbit class "
              "and sky-placement rules in the metadata for the image maker (synthstar/glints.py)",
              dict(seed=(REQUIRED, "random seed (flash-to-flash brightness scatter)"),
                   peak_G=(REQUIRED, "Gaia G (Vega) at the peak of the brightest flash, at the observer"),
                   fwhm_s=(REQUIRED, "flash FWHM (s)"),
                   n_flashes=(1, "flashes in the sequence (1: a single glint)"),
                   period_s=(0.0, "time between flashes (s) when n_flashes > 1"),
                   flash_scatter_mag=(0.3, "scatter of the flash peaks (mag)"),
                   steady_below_mag=(REQUIRED, "steady reflected light, mag below the flash peak"),
                   orbit_class=(REQUIRED, "high, medium or low (Earth orbit)"),
                   rate_arcsec_s=(REQUIRED, "angular speed on the sky (arcsec/s)"),
                   position_angle_deg=(REQUIRED, "direction of motion (deg east of north)"),
                   shadow_radius_deg=(REQUIRED, "no glint this close to the antisolar point (deg; Earth's shadow)"),
                   sources=("", "references of the drawn parameters")),
              glint, "Nir et al. 2021; Karpov & Peloton 2022; Tanaka et al. 2025; Corbett et al. 2020; Tyson et al. 2024"),
]
