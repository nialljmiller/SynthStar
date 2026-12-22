"""Dwarf novae with realistic outburst cycles: a stretch of a dwarf nova's light curve (normal outbursts, superoutbursts
with superhumps, Z Cam standstills) whose light at each time is the steady-disc model of synthstar.transients (disc of
accretion rate Mdot plus the white dwarf), with Mdot set so the Argus rho magnitude follows the light curve; plus a
separate one-minute flicker series the image maker multiplies in. At 10 pc.

The light curve is built in magnitudes above quiescence from published outburst statistics (the numbers and where they
come from are in RELATIONS and in the library design, tools/dwarfnova_library.py). The spectrum follows from Mdot, so
outbursts get bluer as they brighten. Not modelled: the donor star, the bright spot and orbital humps, eclipses, the
disc-instability physics itself (the outbursts are imposed, not computed), echo outbursts of WZ Sge stars.

sed.h5 (besides wavelength, time_days, flux as every transient):
  flicker_time_days  (n,)  one-minute steps, days, starting at 0; repeat it cyclically over the whole light curve
  flicker_factor     (n,2) multiplicative factor for the Argus beta and rho bands (columns in that order), mean 1
  flicker_scale      (len(time_days),) how strong the flicker is at each light-curve step relative to quiescence:
                     the factor to apply at time t is 1 + (flicker_factor - 1) x flicker_scale(t) (interpolated);
                     1 in quiescence, about 0.2 in outburst (flicker is weaker relative to the light in outburst)
"""
import numpy as np

from synthstar import transients as T

# Published relations used by the light curve (P in hours unless noted; tau in days per magnitude).
RELATIONS = dict(
    normal_duration="log D_NO = 0.745 log P + 0.398 (scatter 0.18 dex), Otulakowska-Hypka et al. 2016 eq. 19",
    wide_duration="log D = 0.541 log P + 0.786, long outbursts above the gap, Otulakowska-Hypka et al. 2016 eq. 20",
    normal_decline="tau_d = 0.53 P^0.84 d/mag, Bailey relation in Warner's form (Otulakowska-Hypka et al. 2016 eq. 9; "
                   "Kepler 0.6-0.7 d/mag at P 1.7-2.1 h, Cannizzo et al. 2012)",
    normal_rise="tau_r = tau_d / 3 below the period gap, tau_d / 2 above (Warner, as quoted by Otulakowska-Hypka 2016)",
    kp="A_NO = 2.31 + 0.64 log T_c (scatter 0.7 mag assumed; r = 0.23), Otulakowska-Hypka et al. 2016 eq. 7",
    so_amplitude="A_SO = 1.043 A_NO + 0.68, Otulakowska-Hypka et al. 2016 eq. 15",
    so_rise="log tau_r = -1.45 log A_SO + 0.64, Otulakowska-Hypka et al. 2016 Table A1",
    so_plateau="D_P = 1.42 A_SO + 4.10 d (Otulakowska-Hypka et al. 2016 Table A1); plateau decline median 0.120 mag/d, "
               "10-90% 0.077-0.16 (Kato et al. 2013 Table 69)",
    so_final="final decline tau_d = 1.02 tau_r + 0.83 d/mag, Otulakowska-Hypka et al. 2016 eq. 22",
    peak="normal-outburst maximum M_V = 5.70 - 0.287 P (Patterson 2011 eq. 3; 46 stars, 1.3-14.6 h; Warner 1987 eq. 13: "
         "5.64 - 0.259 P), the direction-averaged disc, i.e. as seen at i = 56.7 deg (Paczynski & Schwarzenberg-Czerny "
         "1980 correction zero there); WZ Sge superoutburst maximum M_V = 4.5 +- 0.3 (Patterson 2011, six stars); "
         "SU UMa superoutbursts follow from so_amplitude (about 0.8 mag above normal maxima, Patterson 2011)",
    supercycle="log P_sc = 1.32 + 0.66 log T_c (scatter 0.24 dex), Otulakowska-Hypka et al. 2016 eq. 14",
    superhumps="period P_orb (1 + eps), log eps = 1.97 log P_orb[d] + 0.73 (Otulakowska-Hypka 2016 eq. 4); amplitude "
               "0.25 mag (Smak 2010, low inclination), growing over the first ~1.4 d from maximum (stage A, ~20 "
               "cycles, Kato et al. 2009), then fading by 6.3% of the peak amplitude per day (Smak 2010)",
    cycle_scatter="successive cycle lengths vary by up to a factor 2-3 (Otulakowska-Hypka 2016): lognormal, sigma 0.3",
    standstill="Z Cam standstills 1-1.5 mag below maximum, from the end of an outburst, days to ~1000 d "
               "(Simonsen et al. 2014)",
    flicker="FWHM of the magnitude distribution (variations under 60 min): quiescence median 0.20 mag, outburst 0.040 "
            "mag in V (Bruch 2021 Table 1); constant low when brighter than halfway to the peak, rising steeply over "
            "normalised magnitude 0.5-0.8 (Bruch 2021 fig. 9); blue/red amplitude ratio 1.21 (B/R, Bruch 2021 Table 2), "
            "taken as 1.10 for beta/rho; power spectrum flat below ~45 min, slope 1.3 above (Bruch 2022; Dobrotka et "
            "al. as quoted there); log-normal flux (Scaringi et al. 2012)",
)

GAP = (2.15, 3.18)  # h, Knigge 2006 (as used by Otulakowska-Hypka et al. 2016)
MDOT_GRID = np.geomspace(1e-15, 1e-6, 200)  # Msun/yr


def _segments_normal(rng, p_h, amp, wide):
    """(rise, plateau, decline) days and amplitude of one normal (or wide) outburst at orbital period p_h."""
    above = p_h > GAP[1]
    tau_d = 0.53 * p_h**0.84
    tau_r = tau_d / (2 if above else 3)
    if wide:
        dur = 10 ** (0.541 * np.log10(p_h) + 0.786 + rng.normal(0, 0.1))
    else:
        dur = 10 ** (0.745 * np.log10(p_h) + 0.398 + rng.normal(0, 0.18))
    rise, decline = amp * tau_r, amp * tau_d
    return rise, max(dur - rise - decline, 0.0), decline


def light_curve(rng, kind, p_h, t_c, span, wz_super=None, standstill_p=0.0, a_no_mean=None, a_no_scatter=0.7):
    """Magnitude above quiescence (positive = brighter) on a fine grid (1/1440 d) over a span-day stretch of the
    star's light curve, the stretch starting at a random point of a longer simulated history; and the list of events.
    kind: 'U Gem', 'Z Cam', 'SU UMa', 'WZ Sge'. Each normal outburst's amplitude: a_no_mean + N(0, a_no_scatter),
    clipped 1.5-6 mag; a_no_mean None: the Kukarkin-Parenago mean of the cycle t_c (RELATIONS kp) with the relation's
    scatter 0.7 (the 2026-12-18 library); a star tied to the peak-brightness relation passes its own mean amplitude
    and the outburst-to-outburst scatter (make_dwarf_nova_cycle)."""
    dt = 1 / 1440
    lead = 3 * max(t_c, 1.0) + (10 ** (1.32 + 0.66 * np.log10(t_c)) * 3 if kind == "SU UMa" else 0)
    total = lead + span
    t = np.arange(0, total, dt)
    m = np.zeros_like(t)
    sh = np.zeros_like(t)  # superhump amplitude (mag) envelope
    events = []
    if a_no_mean is None:
        a_no_mean = 2.31 + 0.64 * np.log10(t_c)
    p_sc = 10 ** (1.32 + 0.66 * np.log10(t_c) + rng.normal(0, 0.24)) if kind == "SU UMa" else np.inf
    next_super = rng.uniform(0, p_sc) if kind == "SU UMa" else np.inf

    def add(start, rise, plateau, decline, amp, level_after=0.0, plateau_drop=0.0):
        """Linear in magnitude: rise, plateau (dropping plateau_drop mag), decline back to level_after."""
        tt = t - start
        up = (tt >= 0) & (tt < rise)
        m[up] = np.maximum(m[up], amp * tt[up] / rise)
        pl = (tt >= rise) & (tt < rise + plateau)
        m[pl] = np.maximum(m[pl], amp - plateau_drop * (tt[pl] - rise) / max(plateau, 1e-9))
        end_amp = amp - plateau_drop
        dn = (tt >= rise + plateau) & (tt < rise + plateau + decline)
        m[dn] = np.maximum(m[dn], end_amp - (end_amp - level_after) * (tt[dn] - rise - plateau) / max(decline, 1e-9))
        return start + rise + plateau + decline

    if kind == "WZ Sge":
        start = lead + rng.uniform(-0.5, 0.8) * span  # the superoutburst inside the stretch (or its tail)
        events.append(_superoutburst(rng, add, sh, t, start, wz_super))
    else:
        clock = rng.uniform(0, t_c)
        while clock < total:
            if kind == "SU UMa" and clock >= next_super:
                a_no = float(np.clip(a_no_mean + rng.normal(0, a_no_scatter), 1.5, 6.0))
                ev = _superoutburst(rng, add, sh, t, clock, 1.043 * a_no + 0.68)
                events.append(ev)
                end = ev["end"]
                next_super += p_sc
            else:
                amp = float(np.clip(a_no_mean + rng.normal(0, a_no_scatter), 1.5, 6.0))
                wide = (kind in ("U Gem", "Z Cam")) and rng.random() < 1 / 3
                rise, plateau, decline = _segments_normal(rng, p_h, amp, wide)
                if kind == "Z Cam" and rng.random() < standstill_p:
                    level = amp - rng.uniform(1.0, 1.5)
                    length = float(np.exp(rng.uniform(np.log(5), np.log(1000))))
                    stop = add(clock, rise, plateau, decline * (amp - level) / amp, amp, level_after=level)
                    st = (t >= stop) & (t < stop + length)
                    m[st] = np.maximum(m[st], level)
                    end = add(stop + length, 0.0, 0.0, decline * level / amp, level)
                    events.append(dict(kind="outburst+standstill", start=clock, amp=amp, standstill_days=length))
                else:
                    # no flat tops: the plateau fades slowly (wide: ~0.1 mag/d as in SS Cyg-like long outbursts,
                    # assumed; narrow: at a third of the final decline rate, assumed), then the decline follows
                    tau_d = decline / amp
                    drop = plateau * (0.1 if wide else 1 / (3 * tau_d))
                    drop = min(drop, 0.5 * amp)
                    end = add(clock, rise, plateau, decline * (amp - drop) / amp, amp, plateau_drop=drop)
                    events.append(dict(kind="wide outburst" if wide else "normal outburst", start=clock, amp=amp,
                                       duration=rise + plateau + decline))
            clock = end + t_c * np.exp(rng.normal(0, 0.3))
    keep = t >= lead
    out_events = [dict(e, start=e["start"] - lead) for e in events if e["start"] + 60 >= lead]
    return t[keep] - lead, m[keep], sh[keep], out_events


def _superoutburst(rng, add, sh, t, start, a_so):
    tau_r = 10 ** (-1.45 * np.log10(a_so) + 0.64)
    plateau = max(1.42 * a_so + 4.10 + rng.normal(0, 1.5), 4.0)
    drop = plateau * float(np.exp(rng.normal(np.log(0.115), 0.25)))  # median ~0.12 mag/d, 10-90% ~0.08-0.16
    tau_f = 1.02 * tau_r + 0.83
    rise = a_so * tau_r
    end = add(start, rise, plateau, (a_so - drop) * tau_f, a_so, plateau_drop=drop)
    peak = start + rise
    a0 = 0.25 * float(np.exp(rng.normal(0, 0.2)))
    tt = t - peak
    grow = (tt >= 0) & (tt < 1.4)
    sh[grow] = a0 * tt[grow] / 1.4
    fade = (tt >= 1.4) & (tt < plateau)
    sh[fade] = np.maximum(a0 * (1 - 0.063 * (tt[fade] - 1.4)), 0)
    return dict(kind="superoutburst", start=start, amp=a_so, plateau_days=plateau, plateau_drop_mag=drop,
                superhump_amp=a0, end=end)


def superhump_wave(t, p_h):
    """Superhump shape (zero mean, peak-to-peak 1): a fast rise and slower fall (two harmonics)."""
    eps = 10 ** (1.97 * np.log10(p_h / 24) + 0.73)
    p_sh = p_h / 24 * (1 + eps)
    ph = 2 * np.pi * t / p_sh
    w = np.sin(ph) + 0.35 * np.sin(2 * ph - 0.6)
    return w / (w.max() - w.min()), p_sh, eps


def flicker(rng, fwhm_q, n=2880, slope=1.3, f_break=32.0):
    """A one-minute flicker series (n steps) of log-normal flux with a power spectrum flat below f_break (per day) and
    falling as f^-slope above; FWHM of its magnitude distribution fwhm_q (rho band); beta 1.10 x stronger."""
    f = np.fft.rfftfreq(n, d=1 / 1440)
    amp = np.where(f > 0, 1 / np.sqrt(1 + (f / f_break) ** slope), 0.0)
    x = np.fft.irfft(amp * (rng.normal(size=f.size) + 1j * rng.normal(size=f.size)), n)
    x = (x - x.mean()) / x.std()
    sig_mag = fwhm_q / 2.355
    out = []
    for k in (1.10, 1.0):  # beta, rho
        s = 0.4 * np.log(10) * sig_mag * k
        fac = np.exp(s * x)
        out.append(fac / fac.mean())
    return np.arange(n) / 1440, np.stack(out, 1)


def flicker_scale(m, amp_peak, ratio_out=0.2):
    """Flicker strength relative to quiescence at magnitude m above quiescence: normalised magnitude
    q = 1 - m / amp_peak (0 peak, 1 quiescence); constant ratio_out for q < 0.5, rising linearly to 0.8 of quiescence at
    q = 0.8, then to 1 (Bruch 2021 fig. 9)."""
    q = np.clip(1 - m / max(amp_peak, 1e-6), 0, 1)
    return np.interp(q, [0, 0.5, 0.8, 1.0], [ratio_out, ratio_out, 0.8, 1.0])


def pick_rows(t, m, tol=0.005, max_gap=0.5):
    """Indices of the fine grid to keep so that a straight line IN FLUX between kept rows (how the image maker
    interpolates stored spectra, argus_image/timed.py) stays within tol mag of the light curve m (magnitudes above
    quiescence, positive brighter), with at most max_gap days between rows (greedy)."""
    flux = 10 ** (0.4 * np.asarray(m, float))
    keep = [0]
    i = 0
    n = len(t)
    while i < n - 1:
        j = min(n - 1, i + 2)
        best = i + 1
        while j < n and t[j] - t[i] <= max_gap:
            seg = slice(i, j + 1)
            lin = flux[i] + (flux[j] - flux[i]) * (t[seg] - t[i]) / (t[j] - t[i])
            if np.max(np.abs(2.5 * np.log10(lin / flux[seg]))) > tol:
                break
            best = j
            j = j + max(1, (j - i) // 4)
        keep.append(best)
        i = best
    return np.array(sorted(set(keep)))


AMP_SCATTER = 0.25  # mag, outburst-to-outburst scatter of one star's normal-outburst amplitude (ASSUMED from the
#   widths 0.18-0.39 mag of Gaussians fitted to AAVSO visual maxima of U Gem, SS Aur and SS Cyg, Harrison et al. 2004,
#   which include about 0.2 mag of visual-estimate error; no paper gives it directly)
AMP_RANGE = (1.5, 6.0)  # mag, a normal outburst's amplitude, as the 2026-12-18 library clipped them
WZ_AMP_RANGE = (6.0, 9.5)  # mag, WZ Sge superoutburst amplitude, as the 2026-12-18 design clipped Kato's 7.7 +- 1.2
I_REF = float(np.degrees(np.arccos((np.sqrt(7) - 1) / 3)))  # 56.73 deg: where the inclination correction of the
#   peak relations (Paczynski & Schwarzenberg-Czerny 1980, -2.5 log[(1 + 1.5 cos i) cos i]) is zero


def make_dwarf_nova_cycle(out, kind, p_orb_h, t_cycle_days, span_days, m_wd, t_wd, r_out, incl, abs_g_quiet,
                          fwhm_flicker, seed, wz_amplitude=0.0, standstill_p=0.0, sky_weight=1.0, sources="",
                          abs_v_peak=None, amp_scatter=None):
    """Quiescence (both ways, at 10 pc): the accretion rate whose white dwarf + disc, seen at the star's inclination,
    has absolute Gaia G abs_g_quiet (the white dwarf alone if that is brighter). Then:
    - abs_v_peak given (tied to the peak relation, RELATIONS peak): the accretion rate whose disc, seen at I_REF, has
      Johnson V = abs_v_peak (the star's mean normal-outburst maximum; WZ Sge: its superoutburst maximum) is the peak;
      the same disc at the star's inclination sets the peak's rho; the star's mean amplitude is quiescent rho - peak
      rho, clipped to AMP_RANGE (WZ Sge: WZ_AMP_RANGE), and normal outbursts scatter about it by amp_scatter (None:
      AMP_SCATTER). wz_amplitude is not used.
    - abs_v_peak None (the 2026-12-18 library): outburst amplitudes from the cycle length (Kukarkin-Parenago) with
      scatter 0.7 mag each, independent of any peak; WZ Sge superoutburst amplitude wz_amplitude."""
    from synthstar import binary
    from synthstar import config as C
    from synthstar.flares import argus_ab
    from synthstar.rsp import AMPLITUDE_FILTER, band_mags

    rng = np.random.default_rng(seed)
    W = T.WAVE
    r_in = T.wd_radius(m_wd)
    wd = np.pi * T.planck(W, t_wd) * (r_in / (T.DISTANCE_PC * T.PC)) ** 2
    disc = lambda mdot, i=incl: T.disc_flux(W, mdot * T.MSUN / T.YEAR, m_wd, r_in, r_out * T.RSUN, i, T.DISTANCE_PC)
    grid = np.array([disc(md) for md in MDOT_GRID])
    g_wd = binary.vega_mag(W, wd, "G")
    g_tot = np.array([binary.vega_mag(W, wd + s, "G") for s in grid])
    if g_wd < abs_g_quiet:  # the white dwarf alone is brighter than the quiescent target: quiescence = the WD
        i_q = 0
    else:
        i_q = int(np.argmin(np.abs(g_tot - abs_g_quiet)))
    rho_tot = np.array([argus_ab(wd + s, "rho") for s in grid])
    rho_q = rho_tot[i_q]
    extra = {}
    if abs_v_peak is not None:
        amp_scatter = AMP_SCATTER if amp_scatter is None else amp_scatter
        v_ref = band_mags(W, wd[None, :] + np.array([disc(md, I_REF) for md in MDOT_GRID]),
                          C.colors_data() / AMPLITUDE_FILTER)
        if not v_ref[-1] <= abs_v_peak <= v_ref[0]:
            raise SystemExit(f"peak M_V {abs_v_peak:.2f} outside the accretion-rate grid's {v_ref[-1]:.2f}-{v_ref[0]:.2f}")
        mdot_peak = float(np.exp(np.interp(abs_v_peak, v_ref[::-1], np.log(MDOT_GRID)[::-1])))
        rho_peak = float(argus_ab(wd + disc(mdot_peak), "rho"))
        lo, hi = WZ_AMP_RANGE if kind == "WZ Sge" else AMP_RANGE
        amp = float(np.clip(rho_q - rho_peak, lo, hi))
        t4 = 3 * T.G * m_wd * T.MSUN * mdot_peak * T.MSUN / T.YEAR / (8 * np.pi * T.SIGMA_SB * (r_out * T.RSUN) ** 3) \
            * (1 - np.sqrt(r_in / (r_out * T.RSUN)))
        extra = dict(abs_v_peak=float(abs_v_peak), peak_relation_inclination_deg=I_REF, peak_mdot_msun_yr=mdot_peak,
                     peak_t_outer_disc_k=float(t4 ** 0.25), peak_rho_relation=rho_peak, amp_mean_rho=amp,
                     amp_clipped_mag=float(amp - (rho_q - rho_peak)), amp_scatter=float(amp_scatter))
        if kind == "WZ Sge":
            t, m, sh, events = light_curve(rng, kind, p_orb_h, t_cycle_days, span_days, amp, standstill_p)
        else:
            t, m, sh, events = light_curve(rng, kind, p_orb_h, t_cycle_days, span_days, 0.0, standstill_p,
                                           a_no_mean=amp, a_no_scatter=amp_scatter)
    else:
        t, m, sh, events = light_curve(rng, kind, p_orb_h, t_cycle_days, span_days, wz_amplitude, standstill_p)
    w, p_sh, eps = superhump_wave(t, p_orb_h)
    mag = m + sh * w  # magnitudes above quiescence including superhumps
    rows = pick_rows(t, mag)
    target = rho_q - mag[rows]
    # rho decreases as Mdot rises: interpolate log Mdot against rho from quiescence upward
    ok = np.arange(i_q, len(MDOT_GRID))
    lr, lm = rho_tot[ok][::-1], np.log(MDOT_GRID[ok])[::-1]
    reach = lr[0]
    clipped = float(max(reach - target.min(), 0.0))  # mag the brightest stored step falls short (grid top)
    logm = np.interp(np.maximum(target, reach), lr, lm)
    flux = np.array([wd + disc(np.exp(v)) for v in logm])
    amp_peak = float(m.max()) if m.max() > 0 else 1.0
    f_time, f_fac = flicker(rng, fwhm_flicker)
    scale = flicker_scale(m[rows], amp_peak)
    attrs = dict(kind="dwarf nova", model="dwarf_nova_cycle", dn_type=kind, reference="Shakura & Sunyaev 1973; "
                 "outbursts: " + "; ".join(RELATIONS.values()), z=float("nan"), peak_days=float(t[np.argmax(m)]),
                 distance_pc=float(T.DISTANCE_PC), p_orb_h=float(p_orb_h), t_cycle_days=float(t_cycle_days),
                 span_days=float(span_days), m_wd=float(m_wd), t_wd=float(t_wd), r_out_rsun=float(r_out),
                 incl_deg=float(incl), quiet_G=float(g_tot[i_q] if g_wd >= abs_g_quiet else g_wd),
                 quiet_rho=float(rho_q), peak_rho=float(argus_ab(flux[int(np.argmax(mag[rows]))], "rho")),
                 peak_beta=float(argus_ab(flux[int(np.argmax(mag[rows]))], "beta")),
                 quiet_beta=float(argus_ab(wd + grid[i_q], "beta")), peak_clipped_mag=clipped, **extra,
                 superhump_period_days=float(p_sh), superhump_excess=float(eps), flicker_fwhm_rho_quiet=float(fwhm_flicker),
                 n_events=len(events), events=str([{k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items()}
                                                   for e in events]),
                 sky_weight=float(sky_weight), sources=sources,
                 params=f"{kind}, P_orb {p_orb_h:g} h, cycle {t_cycle_days:g} d, {len(events)} events in {span_days:g} d; "
                        f"M_wd {m_wd:g}, T_wd {t_wd:g} K, r_out {r_out:g} Rsun, i {incl:g} deg; at 10 pc rho "
                        f"{rho_q:.2f} quiescent, {float(argus_ab(flux[int(np.argmax(mag[rows]))], 'rho')):.2f} peak",
                 flicker_note="apply 1 + (flicker_factor - 1) x flicker_scale(t); flicker_factor repeats every "
                              f"{f_time[-1] + 1 / 1440:g} d; columns beta, rho")
    T.write(out, W, t[rows], flux.astype(np.float32), attrs)
    import h5py
    with h5py.File(out, "a") as f:
        f.create_dataset("flicker_time_days", data=f_time)
        f.create_dataset("flicker_factor", data=f_fac.astype(np.float32))
        f.create_dataset("flicker_scale", data=scale.astype(np.float32))
    return attrs
