#!/usr/bin/env python3
"""Design of the physically drawn microlensing library (libin_ulensphys_*): each event is one lens and one source drawn
from a Galactic model along one line of sight, weighted by how often such an event happens, and kept only if Argus
could see it. Replaces the libin_ulens_* design (tools/ulens_library.py), whose timescales were drawn log-uniform
0.01-500 d without lenses, distances or velocities.

    python tools/ulens_physical.py [--l 36 --b 39] [--dry]   # data/library/ulensphys_<date>.json, examples/stars/...

The physics (Paczynski 1986; Gould 2000, ApJ 542, 785 for the formalism):
- Einstein radius theta_E = sqrt(kappa M pi_rel), kappa = 8.144 mas/Msun, pi_rel = 1 au (1/D_L - 1/D_S).
- Timescale t_E = theta_E / mu_rel, mu_rel the lens-source relative proper motion seen from the Sun:
  mu_rel = (v_L - v_sun)_perp / D_L - (v_S - v_sun)_perp / D_S.
- Source size rho = theta_star / theta_E, theta_star = R_star / D_S.
- Rate of events per source with impact parameter below U_MAX: n_L(D_L) dD_L x 2 theta_E D_L^2 mu_rel x f(M) dM
  (the number of lenses per unit time whose Einstein ring sweeps the source). Sources along the line of sight:
  n_S(D_S) D_S^2 dD_S, the per-unit-volume type mix of tools/ulens_library.py at every distance.
- Candidates are drawn plainly (D_S, D_L, M, velocities, u0, source) and resampled by that weight, so the library
  follows the event rate (not a duration-weighted one), then cut to events Argus could detect (DETECT below).

What the image maker needs (meta.json of each object, and the manifest): the design source distance d_source_pc. The
template is the system seen from 10 pc at that distance; t_E and rho hold only there. At another source distance D
with the same lens mass, D_L/D_S and transverse velocity, t_E scales as sqrt(D / d_source_pc) and rho as
(D / d_source_pc)^-1/2; the image maker places each source at d_source_pc (agreed tolerance 10%).
Lens light: a lens on the main sequence (mass 0.08 Msun to the turn-off, Teff in the atmosphere grid) adds its own
unmagnified light (the blend), so events are slightly chromatic; remnants and brown dwarfs are dark. Unrelated blends,
annual parallax, binary lenses, dust: none (dust is the image maker's; lens and source share one distance there).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from flare_library import dwarf_sequence, host  # noqa: E402
import ulens_library as UL  # noqa: E402  (the per-unit-volume source mix, census and isochrone)

DATE = "20261218"
N = 1024
SEED = 20261218
N_CANDIDATES = 400_000
KAPPA = 8.144  # mas / Msun
AU_KMS_YR = 4.740470  # km/s per (mas/yr x kpc)
U_MAX = 1.5  # impact parameters drawn uniform 0..U_MAX (the rate is uniform in u0); A(1.5) = 1.14, 0.14 mag
DETECT = dict(peak_rho_max=21.0, amplitude_min=0.05)  # kept: peak (source x A + lens) brighter than rho 21 at d_source
D_RANGE_PC = (50.0, 15000.0)

# ---- Galactic model (see GALAXY_SOURCES; the papers' values in ~/Argus_work/synthstar_fixes_20261218/lit_microlensing.md)
GALAXY = dict(R0=8.2, z_sun=0.025,  # kpc
              thin=dict(H=0.300, L=2.6, f=1.0), thick=dict(H=0.900, L=3.6, f=0.12),
              halo=dict(f=0.0051, q=0.64, n=2.77),
              v_c=238.0, sun_uvw=(11.1, 12.24, 7.25),
              thin_sigma=(35.0, 22.6, 25.0), thin_drift=10.8, thick_sigma=(67.0, 51.0, 42.0), thick_drift=53.0,
              halo_sigma=(131.0, 106.0, 85.0), halo_rot=12.0)
GALAXY_SOURCES = (
    "densities: Juric et al. 2008, ApJ 673, 864, Table 10 bias-corrected (Z_sun 25 pc; thin H 300 pc, L 2600 pc; thick "
    "f 0.12, H 900 pc, L 3600 pc; halo f 0.0051, q 0.64, n 2.77); R0 8.2 kpc and circular speed 238 km/s: "
    "Bland-Hawthorn & Gerhard 2016, ARA&A 54, 529; solar motion (11.1, 12.24, 7.25) km/s: Schoenrich et al. 2010; thin "
    "disc sigma_R 35, sigma_z 25 km/s (Bland-Hawthorn & Gerhard 2016), sigma_phi = sigma_R x 27.8/43.1 and drift 10.8 "
    "km/s (Robin et al. 2003, A&A 409, 523, Table 4, 3-5 Gyr ratio and drift); thick disc (67, 51, 42) km/s, drift 53; "
    "halo (131, 106, 85) km/s, drift 226 (Robin et al. 2003 Table 4); transverse velocity and rate weighting: Han & "
    "Gould 1995 eq. 3.1, Han 2008 eq. 9; theta_E, kappa: Gould 2000 (natural formalism)")

# ---- lens mass function (Kroupa 2001 eq. 2; remnants as Gould 2000, ApJ 535, 928)
IMF = dict(edges=(0.01, 0.08, 0.5, 100.0), slopes=(0.3, 1.3, 2.3))
TURNOFF = 1.0  # Msun: initial masses above this are remnants today (an old disc; Gould 2000)
REMNANTS = ((1.0, 8.0, "white dwarf", 0.6), (8.0, 40.0, "neutron star", 1.35), (40.0, 100.0, "black hole", 5.0))
MF_SOURCES = ("Kroupa 2001, MNRAS 322, 231, eq. 2 (slopes 0.3, 1.3, 2.3; breaks 0.08, 0.5 Msun; 0.01-100 Msun); "
              "remnants as Gould 2000, ApJ 535, 928 p. 4: 1-8 Msun -> white dwarf 0.6 Msun, 8-40 -> neutron star 1.35, "
              "40-100 -> black hole 5 Msun; no binary lenses, no birth kicks")


def galactocentric(l, b, d):
    """(R, z, phi direction unit vectors' needs): positions in kpc of points at distance d (kpc) along (l, b)."""
    lr, br = np.radians(l), np.radians(b)
    x = GALAXY["R0"] - d * np.cos(br) * np.cos(lr)
    y = d * np.cos(br) * np.sin(lr)
    z = GALAXY["z_sun"] + d * np.sin(br)
    return x, y, z


def density(l, b, d):
    """Number density of stars (any unit, Juric et al. 2008 form) at distance d (kpc) along (l, b): thin + thick disc +
    halo; and each component's share (for the kinematics)."""
    x, y, z = galactocentric(l, b, d)
    R = np.hypot(x, y)
    g, R0 = GALAXY, GALAXY["R0"]
    thin = np.exp(-(R - R0) / g["thin"]["L"] - np.abs(z) / g["thin"]["H"])
    thick = g["thick"]["f"] * np.exp(-(R - R0) / g["thick"]["L"] - np.abs(z) / g["thick"]["H"])
    halo = g["halo"]["f"] * (R0 / np.sqrt(R**2 + (z / g["halo"]["q"]) ** 2)) ** g["halo"]["n"]
    total = thin + thick + halo
    return total, np.stack([thin, thick, halo], -1) / total[..., None]


def velocities(rng, l, b, d, comp):
    """Heliocentric-frame space velocity (km/s, Galactic x toward the centre... returned in the Sun's (U, V, W) axes)
    of stars at d along (l, b) whose population (0 thin, 1 thick, 2 halo) is comp."""
    x, y, z = galactocentric(l, b, d)
    phi = np.arctan2(y, x)
    sig = np.array([GALAXY["thin_sigma"], GALAXY["thick_sigma"], GALAXY["halo_sigma"]])[comp]
    rot = np.array([GALAXY["v_c"] - GALAXY["thin_drift"], GALAXY["v_c"] - GALAXY["thick_drift"], GALAXY["halo_rot"]])[comp]
    vR, vphi, vz = (rng.normal(0, 1, (3, len(d))) * sig.T)
    vphi = vphi + rot
    # Galactocentric Cartesian (x toward the Sun from the centre... here x = R0 - d cos b cos l, so the Sun is at
    # +x; rotation sense: the Sun moves toward +y (l = 90)): v = vR R_hat + vphi phi_hat with phi_hat = (-sin, cos)
    vx = vR * np.cos(phi) - vphi * np.sin(phi)
    vy = vR * np.sin(phi) + vphi * np.cos(phi)
    return np.stack([vx, vy, vz], -1)


def sun_velocity():
    U, V, W = GALAXY["sun_uvw"]
    return np.array([-U, GALAXY["v_c"] + V, W])  # U toward the centre = -x here


def perp(v, l, b):
    """Component of v perpendicular to the line of sight (l, b); the line of sight from the Sun points to -x (l = 0)."""
    lr, br = np.radians(l), np.radians(b)
    n = np.array([-np.cos(br) * np.cos(lr), np.cos(br) * np.sin(lr), np.sin(br)])
    return v - (v @ n)[..., None] * n


def draw_masses(rng, n):
    """Present-day lens masses: initial masses from the IMF; above TURNOFF the remnant mass. (mass, kind)."""
    e, s = IMF["edges"], IMF["slopes"]
    # piecewise power law dN/dm ~ m^-s, continuous at the edges
    norms, cum = [], []
    k = 1.0
    for i in range(len(s)):
        if i:
            k *= e[i] ** (s[i] - s[i - 1])
        a = 1 - s[i]
        integ = k * (e[i + 1] ** a - e[i] ** a) / a
        norms.append(k)
        cum.append(integ)
    p = np.array(cum) / sum(cum)
    seg = rng.choice(len(s), n, p=p)
    u = rng.random(n)
    a = 1 - np.array(s)[seg]
    lo, hi = np.array(e)[seg], np.array(e)[seg + 1]
    m0 = (lo**a + u * (hi**a - lo**a)) ** (1 / a)
    mass, kind = m0.copy(), np.where(m0 < 0.08, "brown dwarf", "main sequence").astype(object)
    for lo_, hi_, name, mr in REMNANTS:
        sel = (m0 >= max(lo_, TURNOFF)) & (m0 < hi_)
        mass[sel], kind[sel] = mr, name
    return mass, kind


def sources(rng, n):
    """n source stars from the per-unit-volume mix: (type, teff, logg, radius, mass, M_rho, M_beta at 10 pc)."""
    from synthstar.flares import argus_ab, quiet_surface
    from synthstar.transients import DISTANCE_PC, PC, RSUN

    _, share, _, _ = UL.mix()
    types = list(UL.TYPES)
    t = rng.choice(len(types), n, p=np.array([share[x] for x in types]) / sum(share.values()))
    census, iso, seq = UL.read_csv(UL.CENSUS_FILE), UL.read_csv(UL.ISOCHRONE_FILE), dwarf_sequence()
    out = []
    cache = {}
    for i in range(n):
        typ = types[t[i]]
        if typ.startswith("MS_"):
            if typ not in cache:
                teffs = np.sort([float(r["teff_from_mass"]) for r in census if r["category"] == typ])
                cache[typ] = (teffs, (np.arange(len(teffs)) + 0.5) / len(teffs))
            teffs, q = cache[typ]
            teff = float(np.interp(rng.random(), q, teffs))
            radius, mass, logg = host(teff, seq)
        else:
            if typ not in cache:
                pts = [p for p in iso if (p["label"] == "2") == (typ == "subgiant") and float(p["logg"]) >= 0]
                cache[typ] = UL.segments(pts)
            teff, logg, radius, mass, _ = UL.on_isochrone(rng.random(), *cache[typ])
        sed = quiet_surface(teff, logg, 0.0) * (radius * RSUN / (DISTANCE_PC * PC)) ** 2
        out.append((typ, teff, logg, radius, mass, argus_ab(sed, "rho"), argus_ab(sed, "beta")))
    return out


def lens_star(mass, seq):
    """Teff, log g, radius of a main-sequence lens of this mass (Mamajek's sequence); None if outside the grid."""
    m_sorted = seq[np.argsort(seq[:, 2])]
    teff = float(np.exp(np.interp(np.log(mass), np.log(m_sorted[:, 2]), np.log(m_sorted[:, 0]))))
    if teff < UL.COOLEST:
        return None
    r, m, logg = host(teff, seq)
    return teff, logg, r


def candidates(l, b, rng):
    """Draw N_CANDIDATES events plainly and return them with their rate weights."""
    n = N_CANDIDATES
    lo, hi = np.array(D_RANGE_PC) / 1000
    # sources: D_S log-uniform (weight corrects to n_S D_S^2); lenses: D_L uniform in (0, D_S)
    ds = np.exp(rng.uniform(np.log(lo), np.log(hi), n))
    x = rng.uniform(0, 1, n)
    dl = x * ds
    nS, cS = density(l, b, ds)
    nL, cL = density(l, b, dl)
    compS = np.array([rng.choice(3, p=c) for c in cS])
    compL = np.array([rng.choice(3, p=c) for c in cL])
    vS, vL, vsun = velocities(rng, l, b, ds, compS), velocities(rng, l, b, dl, compL), sun_velocity()
    mu = perp(vL - vsun, l, b) / dl[:, None] - perp(vS - vsun, l, b) / ds[:, None]  # km/s/kpc
    mu_rel = np.linalg.norm(mu, axis=1) / AU_KMS_YR  # mas/yr
    M, kind = draw_masses(rng, n)
    pi_rel = 1 / dl - 1 / ds  # mas
    theta_e = np.sqrt(KAPPA * M * pi_rel)  # mas
    t_e = theta_e / mu_rel * 365.25  # days
    w = nS * ds**2 * ds * nL * ds * theta_e * dl**2 * mu_rel  # n_S D_S^2 (x D_S: log-uniform D_S) x n_L dD_L (x D_S) ..
    return dict(ds=ds, dl=dl, x=x, compS=compS, compL=compL, mu_rel=mu_rel, M=M, kind=kind, theta_e=theta_e, t_e=t_e,
                u0=rng.uniform(0, U_MAX, n), v_t=mu_rel * dl * AU_KMS_YR, w=w)


THETA_STAR = 4.6505e-3  # mas: 1 Rsun at 1 kpc


def point_peak(u0, rho):
    """Peak magnification for the detectability cut: point lens at u0, capped at the uniform disc's central value."""
    u = np.maximum(u0, 1e-9)
    a = (u**2 + 2) / (u * np.sqrt(u**2 + 4))
    return np.minimum(a, np.sqrt(1 + 4 / rho**2))


def design(l, b):
    from synthstar.flares import argus_ab, quiet_surface
    from synthstar.transients import DISTANCE_PC, PC, RSUN

    rng = np.random.default_rng(SEED)
    c = candidates(l, b, rng)
    n = len(c["ds"])
    pool = sources(np.random.default_rng(SEED + 1), 4000)
    pick = rng.integers(0, len(pool), n)
    src = [pool[i] for i in pick]
    radius = np.array([s[3] for s in src])
    M_rho = np.array([s[5] for s in src])
    rho = THETA_STAR * radius / c["ds"] / c["theta_e"]
    # lens light: main-sequence lenses (mass 0.08 Msun to TURNOFF) from Mamajek's sequence
    seq = dwarf_sequence()
    grid_m = np.geomspace(0.08, TURNOFF, 60)
    grid = [lens_star(m, seq) for m in grid_m]
    grid_rho = np.array([np.nan if g is None else argus_ab(quiet_surface(g[0], g[1], 0.0) * (g[2] * RSUN / (DISTANCE_PC * PC)) ** 2, "rho")
                         for g in grid])
    luminous = (c["kind"] == "main sequence")
    lens_M = np.where(luminous, np.interp(np.log(c["M"]), np.log(grid_m), grid_rho), np.inf)
    lens_M = np.where(np.isfinite(lens_M), lens_M, np.inf)
    # magnitudes of the system at the source distance (the lens light scaled by (D_S/D_L)^2)
    mod = 5 * np.log10(c["ds"] * 1000 / 10)
    f_src = 10 ** (-0.4 * (M_rho + mod))
    f_lens = np.where(np.isfinite(lens_M), 10 ** (-0.4 * (lens_M + mod - 5 * np.log10(1 / c["x"]))), 0.0)
    A = point_peak(c["u0"], rho)
    peak = -2.5 * np.log10(f_src * A + f_lens)
    amp = 2.5 * np.log10((f_src * A + f_lens) / (f_src + f_lens))
    keep = (peak <= DETECT["peak_rho_max"]) & (amp >= DETECT["amplitude_min"]) & (c["ds"] * 1000 >= D_RANGE_PC[0])
    w = c["w"]
    stats = dict(
        all_events=summary(c["t_e"], w, c, None),
        detectable=summary(c["t_e"][keep], w[keep], c, keep),
        detectable_fraction_of_rate=float(w[keep].sum() / w.sum()))
    idx = np.flatnonzero(keep)
    chosen = rng.choice(idx, N, replace=False, p=w[idx] / w[idx].sum())
    jobs = []
    for i in chosen:
        typ, teff, logg, rad, mass, mr, mb = src[i]
        lens = {}
        if luminous[i] and np.isfinite(lens_M[i]):
            lt, lg, lr = lens_star(float(c["M"][i]), seq)
            lens = dict(teff=round(lt, 1), logg=round(lg, 3), radius_rsun=float(f"{lr:.5g}"), mh=0.0,
                        distance_ratio=float(f"{c['x'][i]:.6g}"))
        physics = dict(d_source_pc=float(f"{c['ds'][i] * 1000:.6g}"), d_lens_pc=float(f"{c['dl'][i] * 1000:.6g}"),
                       lens_mass_msun=float(f"{c['M'][i]:.5g}"), lens_kind=str(c["kind"][i]),
                       lens_population=("thin disc", "thick disc", "halo")[c["compL"][i]],
                       source_population=("thin disc", "thick disc", "halo")[c["compS"][i]],
                       mu_rel_mas_yr=float(f"{c['mu_rel'][i]:.5g}"), v_t_kms=float(f"{c['v_t'][i]:.5g}"),
                       theta_e_mas=float(f"{c['theta_e'][i]:.5g}"), line_of_sight=f"l {l:g} b {b:g}",
                       scaling="at another source distance D (same lens mass, D_L/D_S, v_t): t_E x sqrt(D/d_source_pc), "
                               "rho x (D/d_source_pc)^-1/2; the template holds only at d_source_pc")
        keys = dict(generator="microlensing star", source_type=typ, teff=round(teff, 1), logg=round(logg, 3), mh=0.0,
                    radius_rsun=float(f"{rad:.5g}"), tE=float(f"{c['t_e'][i]:.6g}"), u0=float(f"{c['u0'][i]:.6g}"),
                    rho=float(f"{rho[i]:.6g}"), fs=1.0, lens=lens, physics=physics,
                    sources="Galactic model and lens mass function: tools/ulens_physical.py GALAXY_SOURCES, MF_SOURCES; "
                            "source star: " + (f"{UL.CENSUS}; {UL.DWARFS}" if typ.startswith("MS_") else
                                               UL.PARSEC + "; mix: " + UL.EVOLVED[typ]["source"]))
        name = "libin_ulensphys_" + hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:14]
        jobs.append(dict(family="ulensphys", definition=dict(name=name, **keys)))
    assert len({j["definition"]["name"] for j in jobs}) == N
    return dict(version=1, created=DATE, line_of_sight=dict(l=l, b=b), jobs=jobs, stats=stats,
                galaxy=GALAXY, galaxy_sources=GALAXY_SOURCES, imf=IMF, remnants=REMNANTS, mf_sources=MF_SOURCES,
                detect=DETECT, u_max=U_MAX,
                image_maker="place each source at meta.json d_source_pc (tolerance 10%); the template is the source and "
                            "a luminous lens seen from 10 pc at that distance",
                population_warning="Templates follow the rate of events Argus could detect along this line of sight "
                                   "(peak rho <= %g at d_source_pc, no dust; amplitude >= %g mag)."
                                   % (DETECT["peak_rho_max"], DETECT["amplitude_min"]))


def wq(v, w, ps=(0.16, 0.5, 0.84)):
    """Weighted quantiles of v."""
    o = np.argsort(v)
    cw = np.cumsum(w[o]) / w.sum()
    return [float(v[o][min(np.searchsorted(cw, p), len(v) - 1)]) for p in ps]


def summary(t_e, w, c, keep):
    sel = slice(None) if keep is None else keep
    out = dict(t_e_rate_weighted_mean=float(np.sum(w * t_e) / w.sum()), t_e_16_50_84=wq(t_e, w),
               share_below_10d=float(w[t_e < 10].sum() / w.sum()), share_above_100d=float(w[t_e > 100].sum() / w.sum()))
    for k, name in (("v_t", "v_t_kms"), ("M", "mass"), ("ds", "d_source_kpc"), ("dl", "d_lens_kpc")):
        out[name + "_16_50_84"] = wq(c[k][sel], w)
    for k, labels in (("kind", None), ("compL", ("thin", "thick", "halo")), ("compS", ("thin", "thick", "halo"))):
        v = c[k][sel]
        out[k + "_shares"] = {(labels[u] if labels else str(u)): round(float(w[v == u].sum() / w.sum()), 4)
                              for u in np.unique(v)}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--l", type=float, default=36.0)
    p.add_argument("--b", type=float, default=39.0)
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    m = design(a.l, a.b)
    print(json.dumps(m["stats"], indent=1))
    if a.dry:
        raise SystemExit
    from synthstar.tomlfile import table

    out = ROOT / f"data/library/ulensphys_{DATE}.json"
    if out.exists() and json.loads(out.read_text()) != json.loads(json.dumps(m)):
        raise SystemExit(f"refusing to change existing manifest {out}")
    out.write_text(json.dumps(m, indent=1) + "\n")
    folder = ROOT / f"examples/stars/ulensphys_{DATE}"
    folder.mkdir(parents=True, exist_ok=True)
    defs = [j["definition"] for j in m["jobs"]]
    for start in range(0, len(defs), 32):
        text = "# Physically drawn microlensing (tools/ulens_physical.py); place each at physics.d_source_pc.\n\n" + \
            "\n".join(s for d in defs[start:start + 32] for s in table("[[star]]", d))
        (folder / f"ulensphys_{start // 32:03d}.toml").write_text(text)
    print(out, len(defs))
