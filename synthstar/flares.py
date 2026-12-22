"""Stellar flares: a quiet star with flares, its light at 10 pc against days since t0 (no dust, no distance).

Each flare is a patch of the star's visible disc heated to a blackbody temperature T. Per flare i, X_i(t) is the patch's
share of the disc (projected), with the time shape of Tovar Mendoza et al. 2022 (AJ 164, 17), and T_i(t) cools as the
flare fades. The light at 10 pc is

    F(t) = (R / 10 pc)^2 [ (1 - sum_i X_i) F_quiet + sum_i X_i pi B(T_i) ]

F_quiet the star's surface flux from the atmosphere grid (binary.surface_sed). A flare's bolometric energy is
E = pi R^2 sigma integral X T^4 dt (the patch radiating as a blackbody, as Shibayama et al. 2013 and Günther et al. 2020
estimate energies from photometry), which sets its peak X for a drawn energy, width and temperature.

The star flares at random over the model's span: Poisson times, energies from a power law dN/dE ~ E^-alpha between
e_min and e_max, widths from a power law in energy, a share of complex (two or three peaked) flares. Its quiet light is
before, between and after the flares, so the image maker draws it in the reference nights and pads before and after
the span. Time steps: fine through each flare (at least 1 s apart, chosen so straight lines between them follow the
flare within `TOL` of its peak in both Argus-like bands), two steps between flares. Not averaged over an exposure: the
image maker averages over each exposure (agreed with the synthetic-Argus chat 2026-12-16). Hydrogen (Balmer) emission
is not modelled (Niall 2026-12-16): a blackbody underestimates the flare's blue light.
"""
import numpy as np
from scipy.special import erfc, erfcx

from functools import lru_cache
from pathlib import Path

from synthstar import binary
from synthstar import config as C
from synthstar.transients import DISTANCE_PC, PC, RSUN, SIGMA_SB, WAVE, planck, write

DAY = 86400.0
TOL = 0.005            # straight lines between stored steps follow each flare within this share of its peak
MIN_STEP_S = 1.0       # no two steps closer than this (the image maker averages 61 instants 1 s apart over 60 s)
TAIL = 1e-4            # a flare ends when it has faded to this share of its peak
STEP_WAVES = np.arange(3500.0, 10001.0, 250.0)  # A: wavelengths at which the time steps are chosen

# Tovar Mendoza et al. 2022 template (their Flare_model.py, MIT licence, MCMC best fit): a Gaussian rise convolved with
# a double exponential decay, in time units of their `fwhm` parameter.
_A, _B, _C, _D1, _D2, _F1 = 0.9687734504375167, -0.251299705922117, 0.22675974948468916, 0.15551880775110513, \
    1.2150539528490194, 0.12695865022878844


def _template(x):
    """Their flare_eqn with ampl 1 at x = (t - tpeak) / fwhm, written with erfcx (exp(z^2) erfc(z)) so it stays finite
    far before the peak: exp(-D x + (B/C + D C/2)^2) erfc(z) = exp(-D x + (B/C + D C/2)^2 - z^2) erfcx(z)."""
    out = 0.0
    for f, d in ((_F1, _D1), (1 - _F1, _D2)):
        z = (_B - x) / _C + _C * d / 2
        k = -d * x + (_B / _C + d * _C / 2) ** 2
        pos = z > 0  # before the peak: the erfcx form; after it erfc(z) is between 1 and 2 and exp(k) is small
        term = np.where(pos, np.exp(k - np.where(pos, z, 0.0) ** 2) * erfcx(np.where(pos, z, 0.0)),
                        np.exp(np.where(pos, 0.0, k)) * erfc(np.where(pos, 0.0, z)))
        out = out + 0.5 * np.sqrt(np.pi) * _A * _C * f * term
    return out


def _measure_template():
    x = np.linspace(-3, 80, 830001)
    y = _template(x)
    peak = y.max()
    half = x[y >= peak / 2]
    end = x[(x > 0) & (y < TAIL * peak)][0]
    start = x[(x < x[np.argmax(y)]) & (y < TAIL * peak)][-1]
    return peak, x[np.argmax(y)], half[-1] - half[0], start, end


PEAK, X_PEAK, WIDTH, X_START, X_END = _measure_template()  # template peak value, its time, its true FWHM, its span


def shape(t, t_peak, fwhm):
    """One classical flare: 1 at its peak at t_peak, true full width at half maximum fwhm (same units as t);
    0 outside the span where it is above TAIL of its peak."""
    x = (np.asarray(t, float) - t_peak) / fwhm * WIDTH + X_PEAK
    return np.where((x >= X_START) & (x <= X_END), _template(x) / PEAK, 0.0)


def span(t_peak, fwhm):
    """(start, end) of a flare drawn by shape()."""
    return t_peak + (X_START - X_PEAK) / WIDTH * fwhm, t_peak + (X_END - X_PEAK) / WIDTH * fwhm


# ---------------------------------------------------------------- the flares of one star
E_REF = 1e33                     # erg: rates are given as flares per day above this bolometric energy
COMPLEX_LOW, COMPLEX_HIGH = 0.30, 0.70  # share of complex flares at and below 1e33 erg and at and above 1e35 erg
#   (Davenport et al. 2014: 30.5% of GJ 1243 flares best fit by more than one template; Howard & MacGregor 2022:
#    70 +- 9% of flares above 1e35 erg complex); linear in log E between
PEAKS = ((2, 0.318), (3, 0.082), (4, 0.023))  # number of peaks of a complex flare, weights from Howard & MacGregor 2022
T_PEAK_CLIP = (7000.0, 42000.0)  # K: Howard et al. 2020 maximum peak 42,000 K; Kowalski et al. 2013 peaks from 8,900 K
T_END_CLIP = (4900.0, 9500.0)    # K: Kowalski et al. 2013 gradual-decay temperatures, lowest 4,900 K
T_SLOPE_FROM = 1e33              # erg: Howard et al. 2020's temperature-energy relation is from superflares (their
#                                  printed rows: 10^33.8-10^35.0 erg in the g' band); smaller flares keep the 1e33 erg
#                                  value (about 10,400 K median, inside Kowalski et al. 2013's 9,000-14,000 K peaks)
# Peak temperature 14,000 K x (E / 1e34 erg)^0.128 (t_peak_k, t_peak_slope): Howard et al. 2020 Table 2 fits
# log T = 0.128 log E_g' - 0.193 with E_g' the flare's energy in the Evryscope g' band (4 pi d^2, no bolometric step);
# for the same light E_g' is 0.7-0.9 x the code's energy (tools/flare_scales.py: Howard 2019's g'/0.19 is 3.7-4.6 x the
# code's), so a 1e34 erg code flare gets 13,800-14,200 K from their fit: the 14,000 K (their sample median) agrees.
# Their "peak temperature" is the mean over the flare's half-maximum width; here it is the temperature at the peak,
# cooling with the light (temperature()), so the code's mean over the half-maximum width is somewhat lower (not
# computed). The scatter 0.14 dex is ASSUMED (their peak temperatures spread +0.20 / -0.12 dex about 14,000 K,
# energy trend included).
X_MAX = 0.1                      # largest share of the visible disc a flare covers at its peak: about the smallest of
#                                  the 11-32% the most extreme measured flare needed (Schmidt et al. 2014, ultracool
#                                  dwarf, 16,000-10,000 K); measured M-dwarf flares cover 0.002-0.5% (Kowalski et al.
#                                  2013), about 1% for the hottest
FWHM_MIN_S = 20.0                # s: shortest published flare FWHM found (0.34 min, Howard & MacGregor 2022, 20 s TESS)


def draw_flares(rng, rate33, alpha, e_min, e_max, days, fwhm_e33_min, fwhm_slope, fwhm_scatter,
                t_peak_k, t_peak_slope, t_peak_scatter, t_end_k, t_end_scatter):
    """Flares at random over 0..days. Times: Poisson, rate33 per day above E_REF, i.e. rate33 (e_min / E_REF)^(1 - alpha)
    above e_min. Bolometric energies: dN/dE ~ E^-alpha on e_min..e_max. True FWHM (minutes): fwhm_e33_min
    (E / E_REF)^fwhm_slope x 10^N(0, fwhm_scatter). Peak temperature: log10 T = log10 t_peak_k + t_peak_slope
    log10(max(E, T_SLOPE_FROM) / 1e34 erg) + N(0, t_peak_scatter) (Howard et al. 2020, on the code's energy scale: see
    T_SLOPE_FROM); temperature as it fades: t_end_k + N(0, t_end_scatter).
    A share of complex flares (COMPLEX_*) made of 2-4 peaks. Returns flares, each a list of components
    (t_peak days, fwhm days, energy erg, T_peak K, T_end K); a complex flare's energy is split between its peaks."""
    n = rng.poisson(rate33 * (e_min / E_REF) ** (1 - alpha) * days)
    a1 = 1 - alpha
    flares = []
    for t in np.sort(rng.uniform(0, days, n)):
        e = (e_min ** a1 + rng.uniform() * (e_max ** a1 - e_min ** a1)) ** (1 / a1)
        fwhm = max(fwhm_e33_min * (e / E_REF) ** fwhm_slope * 10 ** rng.normal(0, fwhm_scatter) / 1440.0,
                   FWHM_MIN_S / DAY)
        tp = float(np.clip(t_peak_k * (max(e, T_SLOPE_FROM) / 1e34) ** t_peak_slope * 10 ** rng.normal(0, t_peak_scatter),
                           *T_PEAK_CLIP))
        te = float(np.clip(t_end_k + rng.normal(0, t_end_scatter), T_END_CLIP[0], min(T_END_CLIP[1], 0.9 * tp)))
        share_complex = np.interp(np.log10(e), [33, 35], [COMPLEX_LOW, COMPLEX_HIGH])
        if rng.uniform() < share_complex:
            k = rng.choice([p[0] for p in PEAKS], p=np.array([p[1] for p in PEAKS]) / sum(p[1] for p in PEAKS))
            share = np.sort(rng.dirichlet(np.ones(k)))[::-1]  # the first peak is the largest
            lags = np.r_[0.0, np.cumsum(rng.uniform(0.5, 3.0, k - 1))] * fwhm
            parts = [(t + lag, max(fwhm * sh ** fwhm_slope, FWHM_MIN_S / DAY), e * sh, tp, te)
                     for lag, sh in zip(lags, share)]
        else:
            parts = [(t, fwhm, e, tp, te)]
        flares.append(parts)
    return flares


def temperature(level, t_peak_k, t_end_k):
    """Blackbody temperature of a flare at `level` = its light / its peak light (0..1): t_peak_k at the peak, cooling
    linearly with the level to t_end_k as it fades."""
    return t_end_k + (t_peak_k - t_end_k) * np.clip(level, 0.0, 1.0)


_X = np.linspace(X_START, X_END, 20001)
_S = _template(_X) / PEAK


def _components(flares, radius_cm):
    """Per component: (t_peak, fwhm, X at its peak, T_peak, T_end, which flare); X from its energy,
    E = pi R^2 sigma X_peak integral s T(s)^4 dt (the patch radiating as a blackbody). A component whose X would exceed
    X_MAX is made longer instead (all its peaks' FWHM x f, X / f, same energy, same peak times): on the smallest stars the width-energy
    relation (from flares on K and early-M stars) would otherwise give large flares unmeasured areas."""
    out = []
    for i, parts in enumerate(flares):
        c = []
        for t, fwhm, e, tp, te in parts:
            integral = np.trapezoid(_S * temperature(_S, tp, te) ** 4, _X) / WIDTH * fwhm * DAY
            c.append([t, fwhm, e / (np.pi * radius_cm ** 2 * SIGMA_SB * integral), tp, te, i])
        for _ in range(20):  # the whole flare (all its peaks together) at most X_MAX: widen all its peaks alike
            top = max(sum(x * shape(np.array([q[0]]), t, w)[0] for t, w, x, *_ in c) for q in c)
            if top <= X_MAX * 1.001:
                break
            for q in c:
                q[1], q[2] = q[1] * top / X_MAX, q[2] * X_MAX / top
        out += [tuple(q) for q in c]
    return out


def _simplify(t, y, tol):
    """Indices of a subset of t such that straight lines between them stay within tol of every y column (Ramer-Douglas-
    Peucker); first and last kept."""
    keep = np.zeros(len(t), bool)
    keep[[0, -1]] = True
    stack = [(0, len(t) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        w = (t[a + 1:b] - t[a]) / (t[b] - t[a])
        line = y[a] + w[:, None] * (y[b] - y[a])
        err = np.abs(y[a + 1:b] - line).max(axis=1)
        i = int(np.argmax(err))
        if err[i] > tol:
            m = a + 1 + i
            keep[m] = True
            stack += [(a, m), (m, b)]
    return np.nonzero(keep)[0]


def time_steps(comps, days, quiet, radius_cm):
    """Stored times (days): 0, `days`, and through each flare the steps needed so straight lines between them
    follow the flare light within TOL of the smallest flare's peak, at STEP_WAVES (overlapping flares are stepped
    together); at least MIN_STEP_S apart; nothing else between flares (the quiet star is constant there)."""
    cols = np.searchsorted(WAVE, STEP_WAVES)
    times = [np.array([0.0, days])]
    groups = []
    for c in sorted(comps, key=lambda c: span(c[0], c[1])[0]):  # by start time
        a, b = span(c[0], c[1])
        if groups and a <= groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], b)
            groups[-1][2].append(c)
        else:
            groups.append([a, b, [c]])
    for a, b, members in groups:
        fine = np.arange(a, b + MIN_STEP_S / DAY, MIN_STEP_S / DAY)
        base = sed_series(fine[:1], [], quiet, radius_cm, cols)
        light = sed_series(fine, members, quiet, radius_cm, cols) - base
        # allowed gap per wavelength: TOL of the smallest flare's own peak there (a complex flare's peaks together)
        own = np.array([np.abs(sed_series(fine, [c for c in members if c[5] == i], quiet, radius_cm, cols) - base)
                        .max(axis=0) for i in {c[5] for c in members}])
        allowed = np.maximum(TOL * own.min(axis=0), 1e-300)
        times.append(fine[_simplify(fine, light / allowed, 1.0)])
    return np.unique(np.concatenate(times))  # a flare near either end keeps its whole life (times below 0 or past days)


def sed_series(time, comps, quiet, radius_cm, cols=slice(None)):
    """F(t) at 10 pc on WAVE (or WAVE[cols]) for each time."""
    scale = (radius_cm / (DISTANCE_PC * PC)) ** 2
    wave, quiet = WAVE[cols], quiet[cols]
    covered = np.zeros(len(time))
    hot = np.zeros((len(time), len(wave)))
    for t, fwhm, xp, tp, te, _ in comps:
        a, b = span(t, fwhm)
        sel = (time >= a) & (time <= b)
        if not sel.any():
            continue
        s = shape(time[sel], t, fwhm)
        x = xp * s
        covered[sel] += x
        hot[sel] += x[:, None] * np.pi * planck(wave[None, :], temperature(s, tp, te)[:, None])
    return scale * ((1 - covered)[:, None] * quiet[None, :] + hot)


@lru_cache
def _argus_band(band, folder):
    """Argus `band` throughput on WAVE (photon weights) and its AB reference; None if not installed."""
    path = Path(folder) / f"{band}.dat"
    if not path.exists():
        return None
    bw, bt = np.genfromtxt(path, delimiter=",", skip_header=1, unpack=True)
    weight = np.interp(WAVE, bw, bt, left=0.0, right=0.0) * WAVE
    return weight, np.trapezoid(3.631e-20 * 2.99792458e18 / WAVE ** 2 * weight, WAVE)


def argus_ab(flam, band):
    """Photon-counting AB magnitude of f_lambda on WAVE in Argus `band` (beta or rho) from config.toml [colors]
    argus_filters; NaN where those filter files are not installed."""
    found = _argus_band(band, C.colors_path("argus_filters"))
    if found is None:
        return float("nan")
    weight, ref = found
    return float(-2.5 * np.log10(np.trapezoid(flam * weight, WAVE) / ref))


def quiet_surface(teff, logg, mh):
    """The quiet star's surface flux on WAVE from the atmosphere grid (config.toml [colors] stellar_atm)."""
    wave, flux = binary.surface_sed(teff, logg, mh)
    return np.interp(WAVE, wave, flux)


def make_flare_star(out, host_type, teff, logg, mh, radius_rsun, days, seed, rate33, alpha, e_min, e_max,
                    fwhm_e33_min, fwhm_slope, fwhm_scatter, t_peak_k, t_peak_slope, t_peak_scatter, t_end_k,
                    t_end_scatter, sources=""):
    """A quiet star of (teff, logg, mh, radius) flaring over 0..days (draw_flares with seed), at 10 pc. None (not built)
    if the flares would cover more than the whole visible disc at once."""
    rng = np.random.default_rng(seed)
    radius_cm = radius_rsun * RSUN
    flares = draw_flares(rng, rate33, alpha, e_min, e_max, days, fwhm_e33_min, fwhm_slope, fwhm_scatter,
                         t_peak_k, t_peak_slope, t_peak_scatter, t_end_k, t_end_scatter)
    comps = _components(flares, radius_cm)
    quiet = quiet_surface(teff, logg, mh)
    time = time_steps(comps, days, quiet, radius_cm)
    covered = sum(c[2] * shape(time, c[0], c[1]) for c in comps) if comps else np.zeros(1)
    if covered.max() > 1:
        print(f"  flares cover {covered.max():.2f} of the disc at once: not built")
        return None
    flux = sed_series(time, comps, quiet, radius_cm).astype(np.float32)
    energies = [sum(p[2] for p in parts) for parts in flares]
    biggest = int(np.argmax(energies)) if flares else -1
    peak_days = float(flares[biggest][0][0]) if flares else 0.0
    q10 = quiet * (radius_cm / (DISTANCE_PC * PC)) ** 2
    brightest = flux[int(np.argmax(flux.sum(axis=1)))]
    attrs = dict(kind="flare", model="flare_star", reference="Tovar Mendoza et al. 2022 (shape); " + sources,
                 z=float("nan"), peak_days=peak_days, distance_pc=float(DISTANCE_PC), host_type=host_type,
                 host_teff=float(teff), host_logg=float(logg), host_mh=float(mh), radius_rsun=float(radius_rsun),
                 quiet_G=float(binary.vega_mag(WAVE, q10, "G")), quiet_beta=argus_ab(q10, "beta"),
                 quiet_rho=argus_ab(q10, "rho"), brightest_beta=argus_ab(brightest, "beta"),
                 brightest_rho=argus_ab(brightest, "rho"), n_flares=len(flares),
                 flare_t_peak_days=[float(p[0][0]) for p in flares], flare_energy_erg=[float(e) for e in energies],
                 flare_fwhm_min=[float(next(c[1] for c in comps if c[5] == i) * 1440) for i in range(len(flares))],
                 flare_n_peaks=[len(p) for p in flares],
                 flare_t_peak_k=[p[0][3] for p in flares], flare_t_end_k=[p[0][4] for p in flares],
                 max_covered=float(covered.max()), averaged_over_exposure=False, balmer_emission=False,
                 params=f"{host_type} host {teff:g} K, log g {logg:g}, [M/H] {mh:g}, R {radius_rsun:g} Rsun; "
                        f"{len(flares)} flares in {days:g} d ({rate33:.3g}/d above 1e33 erg, alpha {alpha:g}, "
                        f"{e_min:.3g} to {e_max:.3g} erg); seed {seed}")
    stretched = [i for i, parts in enumerate(flares) if next(c[1] for c in comps if c[5] == i) > parts[0][1] * 1.0001]
    if stretched:  # only where it applies, so stars without such flares are unchanged
        attrs["flare_lengthened_for_area"] = stretched
    return write(out, WAVE, time, flux, attrs)
