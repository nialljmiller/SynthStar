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


def dwarf_nova(folder, k, name):
    return T.make_dwarf_nova(folder / "sed.h5", k["mdot_q"], k["mdot_peak"], k["t_rise"], k["plateau"],
                             k["tau_decay"], k["r_out"], k["t_wd"], k["m_wd"], k["incl"])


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
]
