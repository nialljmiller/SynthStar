# The star library

Reusable stars that observations draw from (`stars/lib_*`, `stars/libnm_*`): the MESA library (evolutionary tracks, Cepheids, HADS, RR Lyrae; built on newton by `tools/newton_queue.sh` from `queue/`) and the non-MESA templates (eclipsing and contact binaries, microlensing, dwarf novae, supernovae; built by `tools/nonmesa_library.py`, run on newton as `tools/argus-nonmesa-library.service`). The number of templates per type is coverage, not the abundance of that type on the sky. `[inject]` (README) draws from them for real/bogus training data.

## Where the library lives, and how to rebuild it (2026-12-15)

- **Master copy: `/Lab_NAS/data/njm/synthstar/`** (on Wren). `stars/` holds the built objects (68 GB, one folder
  per object: `sed.h5`, `star.toml`, `meta.json`, `summary.md`, and `coverage.json` for the non-MESA ones), `runs/`
  the 64 MESA evolutionary tracks (`runs/*_sed/seds.h5`) the plan generator and the microlensing source spectra need,
  `data/` the other inputs, `code/` a git bundle of the code at copy time. `MANIFEST.txt` there says what came from
  where. Other copies (longleaf, Mac, vega) are working copies; newton's build area no longer exists.
- **Design lists, in git under `data/library/`** (no longer ignored): `nonmesa_20261020.json` (the non-MESA plan:
  5,584 design points), `sky_library_20261019.json` (the MESA queue plan), and the two input catalogues
  `gaia_cepheids_population.ecsv` and `asassn_hads_population.ecsv`. `nonmesa_20261020_built.csv` records which
  built object belongs to which design point (below). These files are the plan of record: do not regenerate them.
- **Rebuild or extend.** Clone the repository, point `stars/` and `runs/` at copies of the NAS folders (a scratch copy,
  never the master itself), and set `config.toml` from `config.toml.example`. Then
  `python tools/nonmesa_library.py run` builds every design point of `nonmesa_20261020.json` that has no object:
  it skips the design points `data/library/nonmesa_20261020_built.csv` lists as built (under the plan's name or a
  last-digit twin's), so only the 138 unbuilt points are tried; objects under the plan's name are validated, not
  rebuilt. Re-run `tools/library_census.py` on the `stars/` copy first if it differs from the NAS of 2026-12-15; `python make_stars.py <star file>` builds single objects or other
  star files; the MESA library's queue files (`queue/`, made by `tools/expand_library_queue.py --enqueue`) were run
  by `tools/newton_queue.sh` on newton, which is gone; run its `make_stars.py` batches under Slurm instead.
- **Atmosphere grid for cool stars.** `Kurucz2003all_BT-Settl` (Kurucz 2003 plus BT-Settl 2000-3400 K, made by
  `tools/extend_atmosphere_grid.py`, 94 MB) is at `/Lab_NAS/data/njm/synthstar/data/atmospheres/` together with
  the 342 BT-Settl spectra it was made from (`bt-settl_2000-3400K_alpha0/`, 4.2 GB, copied from cirrus
  /media/data3/MESA/data/stellar_models/bt-settl, SVO via SED_Tools), and next to the Kurucz grid in the colors data
  on Wren (`/scratch/njm/argus_showcase/colors_data/stellar_models/`) and longleaf
  (`argus_synth/code/colors_data/stellar_models/`). Use it with `stellar_atm = "stellar_models/Kurucz2003all_BT-Settl/"`
  in config.toml. The existing library was built with Kurucz alone; nothing in it was rebuilt.
- **Census.** `python tools/library_census.py data/library/nonmesa_20261020.json --stars <stars folder> --out <csv>`
  lists every built object with its design point, and every design point with no object.

### Why ~900 built objects are not named in the design list (investigated 2026-12-15)

Each non-MESA object's name is a hash of its exact definition (`item()` in `tools/nonmesa_grid.py`). The plan was
first generated on newton (2026-10-20) and the objects were built from it there. Newton's copy of the plan is lost;
the surviving `nonmesa_20261020.json` was generated again on vega on 2026-11-04 (file time; the Mac copy is
byte-identical). Same seeds, same Sobol draws, same design points, but in 863 of 5,584 points one value differs in its
last binary digit (relative difference ~1e-16), which changes the hash and so the name. Evidence: every built object's
name is the hash of its own `star.toml` values (5,479 of 5,479); every built object not named in the plan has a design
point whose values agree to 2e-15 or better; and only values computed through `exp`, `log`, `arccos` or `sqrt` differ
(the log-uniform draws, inclinations, periods, supernova redshifts), never those computed with plain arithmetic
(`plateau`, `t_wd`, `base`, `bp_rp`, `M`, `host_ebv`, `q`, `fillout`). The Mac (numpy 2.5.3) reproduces the vega
plan's names exactly for the 1,536 microlensing and dwarf-nova points (the only families checked). Newton has an AVX-512 processor (Xeon Gold 6130), vega does not (i7-8700); numpy's AVX-512 versions of
these functions can round differently in the last digit, which is the likely cause (not reproduced on newton itself).

Census of the built library (`nonmesa_20261020_built.csv`, NAS `stars/` of 2026-12-15): 5,479 objects; 4,583 carry
their design point's name, 863 are last-digit twins of a design point, 33 are a second build of a contact-binary
design point (built on newton in October under the twin name and again on vega on 2026-11-04 under the plan name:
these 33 pairs are the same object twice, and the reason there are 535 contact binaries for 512 design points).
138 design points have no object: 69 evolved detached binaries, 51 supernovae, 10 contact and 8 main-sequence
binaries (the build logs that would say why were on newton and are lost).

Going forward each design point records the Sobol seed and row it came from (`draw` in the plan), and
`tools/nonmesa_library.py` writes the plan file, its sha256 and the point's index into each object's `coverage.json`.
A new plan must get a new file name; the existing one stays as it is.

## Supernovae with the peak set on the stored light (supernovae_20261230), 2026-12-30

supernovae_20261229 (below) built on Wren 2026-12-30 with 5 models off the M asked, by 0.02-0.52 mag (60 objects):
v19-1994i-corr and v19-2012aw-corr have negative flux near their peaks, set to 0 when written, which brightened them by
0.52 and 0.35 mag; for v19-2013am-corr, v19-2006aj-corr and v19-1993j-corr sncosmo's peakphase missed the maximum (0.08,
0.08, 0.02). The 2026-12-15 supernovae share the cause. supernovae_20261230 is the same design (models, draws, M) with
peak_on 'stored': the light as written is scaled so its brightest step in Vega B is M (meta.json peak_correction_mag
gives the change; hsiao and salt3 move by less than 1e-4 mag). Names differ from 20261229's (the key is part of the
definition); 20261229 is not delivered.
Built on Wren 2026-12-30 (jobs 8820, 8821): 1844 of 1856, every peak within 1e-4 mag of M. Not built: the 12
snana-2007ny objects. sncosmo's snana-2007ny model is NaN at every phase and wavelength (its 2D spline; 61,866 of 61,866
grid values), which the stored-light peak refuses. Only the (undelivered) 20261229 build stored its NaN light; the 12
snana-2007ny objects of intrinsic_20261215 and of nonmesa_20261020 are on neither the Lab NAS nor the Wren copy (not
built then: 2436 of 2448 `libin_sncosmo_*` delivered; checked 2026-12-30 against both folder listings).

## Supernovae without host dust (`libin_supernova_*`, `libin_snia_salt_*`), 2026-12-29

Design `supernovae_20261229` (`python tools/supernova_library.py` -> `data/library/supernovae_20261229.json` and
`examples/stars/supernovae_20261229/`; Niall 2026-12-29). Replaces the supernovae of intrinsic_20261215 for injection:
those carry host dust inside (CCM89 E(B-V) uniform 0-0.7, SALT 0-0.5 on top of an observed colour c) and AB peaks
0.1 mag fainter than meant. Here every object has host_ebv 0 (meta.json `host_dust`: none, the observation adds it),
peaks in Vega B (sncosmo bessellb) and late_fade 'per colour'. 1856 objects:

- `libin_supernova_*`, 12 per model, 128 models: M uniform over mean +- 1.73 sigma. Normal fixed-shape Ia -19.65
  (sigma 0.50), 91T -19.90, 91bg -17.2 +- 0.5, super-Chandrasekhar -20.0 +- 0.45; Richardson et al. 2014 Table 1
  (host-corrected) IIP -16.75 (0.98; also SN II, IIL/P and the II-pec snana-2007ms, for which no value was found), IIL
  -17.98 (0.86), IIb -16.99 (0.92), Ib -17.45 (1.12), Ic -17.66 (1.18), IIn -18.53 (1.36); Ib/c -17.57 (1.16); Ic-BL and
  the hypernova -17.9 (0.8, from Drout et al. 2011's V).
- `libin_snia_salt_*`, 64 per SALT model (5): x1 -3..3, intrinsic colour c_int -0.084 +- 0.073, M = M_int0 - 0.14 x1 +
  1.98 c_int +- 0.18, M_int0 from Riess et al. 2022's zero point less the dust it holds (Brout & Scolnic 2021
  population): mean M -19.65 (salt2 family) and -19.64 (salt3).
- Left out (excluded_sources): 66 plain v19 templates (their host's dust; the -corr twins are in), v19-1987a-corr
  (87A-like, peak B-V +1.40, no published peak), 8 PopIII, and snemo2, snemo7, snemo15, snf-2011fe (data server
  answered 403 Forbidden on 2026-12-29).
- Tail: after a template's last step each wavelength fades at its own rate over the template's last 10 days for 10
  days, then all together at the total light's rate, to 1e-4 of the peak. Kept for the whole tail, rates per colour
  drove B-V 1-15 mag from the template's last colour in 64 of 133 models; limited to 10 days, B-V moves a median
  0.045 mag (at most 0.44), like the templates' own last 10 days (median 0.067).

The derivation of every number is in the tool's docstring (and the manifest's `about`).

## RR Lyrae RRc at eddy viscosity 0.30 (`lib_rrc_am030_*_fe*`), 2026-12-29

Design `rr_lyrae_20261229` (`python tools/library_grid.py rr_lyrae` -> `queue/rr_lyrae_20261229_NNN.toml`) is
`rr_lyrae_20261222` with every RRc given RSP eddy viscosity 0.30 (`eddy_viscosity`, RSP_alfam; MESA's default 0.25)
and renamed `lib_rrc_am030_p<P>_fe<[Fe/H]>`; its 354 RRab blocks are identical to rr_lyrae_20261222's, so the built
RRab are reused (checked block by block against the uploaded 2026-12-22 files). Why: built on Wren at 0.25 the 189
RRc were 1.23x Gaia DR3's median G peak-to-peak in their cells (20 of 189 inside Gaia's 16-84%). Eight cells at the
recipe L, model/Gaia median at 0.25 / 0.30 / 0.35 / 0.45: 1.18 / 0.96 / 0.80 / 0.57; per cell G peak-to-peak (mag):

| Cell | 0.25 | 0.30 | 0.35 | 0.45 | Gaia median (16-84%) |
|---|---|---|---|---|---|
| 0.260 d, [Fe/H] -0.75 | 0.543 | 0.467 | 0.389 | 0.214 | 0.317 (0.281-0.356) |
| 0.260 d, -1.25 | 0.454 | 0.340 | 0.222 | 0.212 | 0.406 (0.375-0.429) |
| 0.299 d, -1.00 | 0.475 | 0.404 | 0.339 | 0.215 | 0.348 (0.309-0.380) |
| 0.299 d, -1.75 | 0.627 | 0.559 | 0.490 | 0.344 | 0.483 (0.446-0.511) |
| 0.337 d, -1.25 | 0.378 | 0.309 | 0.251 | 0.125 | 0.359 (0.336-0.382) |
| 0.343 d, -1.75 | 0.497 | 0.424 | 0.362 | 0.247 | 0.399 (0.362-0.444) |
| 0.379 d, -1.75 | 0.348 | 0.282 | 0.218 | 0.197 | 0.385 (0.358-0.409) |
| 0.387 d, -1.75 | 0.313 | 0.241 | 0.178 | 0.180 | 0.387 (0.364-0.416) |

0.30 centres the median; it cannot narrow the spread (short-period metal-rich cells stay too large, the longest
periods fall below Gaia), which would need a damping that changes with period.

## RR Lyrae library redesign (`lib_rrab_*_fe*`, `lib_rrc_*_fe*`), 2026-12-22

Built on Wren 2026-12-22..29 (all 543; RRc superseded by `lib_rrc_am030_*`, above). It replaces
the `lib_rrab_*_mh*` / `lib_rrc_*_mh*` grid for new work (review A1, A3, A11, 2026-12-20). `python
tools/library_grid.py rr_lyrae` writes `queue/rr_lyrae_20261222_NNN.toml` (never overwrites); names
`lib_rrab_p<P>_fe<[Fe/H]>`, so they cannot collide with the old `_mh` names. Gaia data:
`data/library/gaia_rrlyrae_fourier.ecsv` (vari_rrlyrae with phi31G, R21G; not in git; fetched from CDS or, when CDS
fails as on 2026-12-22, its CfA mirror).

Metallicity. Gaia DR3's RR Lyrae [M/H] is the Nemec et al. (2013) Kepler relation applied to Gaia's phi31 (reproduced
here to 1e-6 dex for all 113,202 RRab and 20,375 RRc). It reads RRab too metal-rich, most at long period: median -0.83
at 0.70-0.80 d, against -1.91 (Crestani scale) from Muraveva et al. (2025) eq. 2, the relation the Gaia DR4 pipeline
uses. `gaia.rr_lyrae_feh` now gives [Fe/H] on the Carretta et al. (2009) scale from Muraveva eq. 2 (RRab: P, phi31G)
or Li et al. (2023) eq. 2 + 0.21 dex (RRc: P, R21G), minus 0.08 dex (Crestani to Carretta), for stars Gaia gave a
metallicity, within -3.5 to +0.5. Check on globular clusters (Harris 2010 values as listed by Li et al. 2023 Table 4):
M3 RRab median -1.67, RRc -1.56 (cluster -1.50; Gaia DR3 -1.36, -1.52); M15 RRab -2.15, RRc -2.32 (cluster -2.37; Gaia
-2.06, -2.26). Grid cells (5 or more stars): RRab 481 -> 354, RRc 231 -> 189; cells at [Fe/H] >= 0: RRab 89 -> 24, RRc
25 -> 0. The Gaia stars modelled as themselves (`gaia.physical`) use the same [Fe/H], so their distances without a
parallax (from M_G) change too.

Composition. MESA's `a09` opacity tables are the Asplund et al. (2009) solar mixture, not alpha-enhanced (table
headers checked). So alpha elements are counted in Z (Salaris et al. 1993): [M/H] = [Fe/H] + log10(0.638 x
10^[alpha/Fe] + 0.362), with [alpha/Fe] assumed +0.4 at [Fe/H] <= -1 and falling linearly to 0 at 0; Z = 0.0169 x
10^[M/H]. Helium Y = 0.2485 + 0.725 Z (composition.py's law), X = 1 - Y - Z. Template Y is 0.2485-0.2703; it was as
low as 0.197 with X = 0.75 at every Z.

Luminosity. RRab get L at which Marconi et al. (2015) eq. 1 puts a model of their period, mass and Z at 0.75 of the
way from the fundamental blue edge (Table 2) to the red edge (eq. 4), kept between the old L (M_G = 0.32 [Fe/H] +
1.11) and 0.2 dex above it. RRc keep the old L. Over the grid, log L above the old L has median 0 below 0.55 d, 0.05
at 0.63-0.70 d, 0.07 at 0.70-0.80 d and 0.11 at 0.80-1.00 d. The 0.75 is calibrated, not predicted. Mac RSP tests at
0.743 d, [Fe/H] -1.75 gave G amplitudes 0.84, 0.67, 0.52 and 0.38 mag at strip fractions 0.5, 0.65, 0.75 and 0.85;
Gaia's median in that cell is 0.46 (16-84%: 0.37-0.63). At 0.75: 0.54 mag at 0.673 d (Gaia 0.61, 0.42-0.78), 0.55 at
0.804 d, [Fe/H] -2.0 (Gaia 0.46, 0.36-0.59); a 0.563 d model at the mid-strip L, 0.02 dex above the old L that 0.75
gives there, has 0.73 (Gaia 0.84, 0.72-0.98). The old grid gave 0.12-0.28 mag at 0.63-0.80 d ([M/H] -1.5). The model amplitudes are
nearly flat from 0.67 to 0.80 d, where Gaia's fall from 0.61 to 0.46. Every built test ran at the L asked for (RSP did
not step it).

## Contact binaries with temperature from the period (`libin_contact_*`), 2026-12-22

Replaces `libnm_contact_*` (2026-10-20 coverage design) for new work. Those drew the primary's temperature uniformly
over 4400-7500 K independently of the period, so their scatter about the measured period-temperature relation was 959
K and 284 of 512 were more than 600 K off it (review R2, 2026-12-20). `tools/contact_library.py`: period log-uniform
0.22-1.0 d as before; primary temperature from Jayasinghe et al. 2020 (ASAS-SN contact binaries with spectra; eq. 3,
6598 + 5260 log(P/0.5 d), up to 0.5 d; eq. 4, 7041 - 843 log(P/0.5 d), above) with 300 K scatter, truncated at 2 sigma
and 4400-7500 K; kept only where the primary's Roche-lobe radius is 0.80-1.35 x the main-sequence radius at its mass
(Eker et al. 2018), a little wider than the 5-95% range, 0.83-1.34, of the 96 WUMaCat primaries (Latkovic et al. 2021)
with radial-velocity masses up to 1.5 Msun. Secondary temperature, mass ratio, fill-out and inclination as before.
Check: 512 kept of 569 draws; temperature minus the relation, per period bin, median within 74 K, scatter 216-263 K;
four built on the Mac (PHOEBE) are bluer at longer period (BP-RP at maximum 0.92 and 0.89 at 0.32-0.33 d, 0.74 at 0.49
d, 0.58 at 0.59 d). The relation jumps by 443 K at 0.5 d, where the paper splits its two populations.

## Satellite and debris glints (`libin_glint_*`), 2026-12-17

A glint is sunlight reflected off a flat shiny facet of a satellite or piece of debris as it tumbles. Generator `glint`
(`synthstar/glints.py`) is a physical model: the facet reflects the Sun's disc into a beam (the specular lobe of a
BRDF as a Gaussian, Phong-type; Fankhauser et al. 2023) whose width is set by the Sun's size and the facet's surface-slope
error; peak flux = F_sun x reflectivity x area x cos(incidence) / (2 pi sigma_beam^2 range^2); the beam sweeps past the
observer once per turn (flash width = beam width / sweep rate) while its path drifts at half the object's angular speed,
so a sequence brightens and fades; the body adds steady diffuse light (Lambert sphere). Spectrum: the Sun
(atmosphere grid; G = -26.91 at 1 AU, published -26.90), grey. **Brightness is the flux at the observer** (meta
`brightness`; `distance_pc` NaN): the image maker must not apply a stellar distance. sed.h5 holds every flash at full
time resolution (float64 days from the brightest flash; 11 rows over +-4 sigma, a steady row at +-6 sigma), within
5 minutes of the brightest flash; averaged over 60 s it matches the model to 0.0002 mag (64 Mac test builds).
meta.json has every model input, the orbit class, `rate_arcsec_s` and `position_angle_deg` (motion during and between
flashes), `shadow_radius_deg`, each flash's time and brightness, `peak_G`/`peak_beta`/`peak_rho`, `steady_G` and a
`placement` note for the image maker.

Design (`tools/glint_library.py`, `data/library/glint_20261217.json`, 1024 glints): physical quantities drawn per
object over wide ranges (facet 0.001-30 m2, reflectivity 0.05-0.95, slope error 0.001-0.1 rad, tumble 0.5-300 s,
isotropic spin axes; ranges and speeds per orbit class), kept if they are glints as surveys define them (a flash of
at most 0.5 s, at least 2 mag above the steady light, 0.5 s-equivalent magnitude 17 or brighter). Two choices are
calibrations, not physics: the facet-area distribution N(>A) ~ A^-1, chosen because it reproduces the Tomo-e count
slope (ratio of counts brighter than 15.5 and 11 on the 0.5 s scale: 4.6, measured about 5), and the orbit-class shares
among kept glints (low 0.45, medium 0.45, high 0.10; Vasquez Soto 2024, UNC PhD thesis, fitted Evryscope glint orbits: low 40%, medium 51%, geostationary and above 9%, with fast low orbits undercounted). Altitudes follow the thesis (most medium-orbit glints below 8,000 km; most high orbits above the geostationary belt); range is the slant range at a random elevation above 20 deg; Earth's shadow radius is computed from the altitude. Compared with survey measurements
(printed by the tool): flash FWHM 16/50/84% 0.003/0.026/0.17 s (measured 0.001-0.3 s); peak G 5.6/9.1/12.4 (measured
4-16); 72% show more than one flash within 2 mag of the brightest inside 60 s (Tomo-e: 70% in sequences); median 13
flashes in a 30 s track of 5 or more (ZTF 9), longest 59 (ZTF 384: faster tumblers than 0.5 s are not drawn, to keep
files small); steady light 2-17 mag below the flash (measured at least 2-6). With these orbit shares the count ratio
brighter than 15.5 and 11 on the 0.5 s scale is 2.6 (Tomo-e about 5, from a mostly high-orbit sample); the facet-area
slope barely changes it (2.6-3.3 for slopes 1-2), because nearby low-orbit glints are bright whatever their facet.

## High-amplitude delta Scuti stars (`lib_hads_*`), 2026-12-17

13 observed HADS (ASAS-SN, Jayasinghe et al.; amplitudes from VizieR II/366 in `data/library/asassn_hads_amplitudes.ecsv`),
one per occupied 0.05-dex period cell from 0.032 to 0.2 d, 39 objects. Each star is one MESA RSP run (radiative,
`RSP_alfa = 0`; generator `HADS`) with physical parameters from Gaia DR3 (FLAME mass, luminosity, Teff); the run's kick is
chosen for the cell's median ASAS-SN V amplitude, and three objects per star are scaled (`rsp.scale_amplitude`) to the
cell's 16th, 50th and 84th percentile amplitude. Star files: `examples/stars/hads_20261216/`. Stars left out, with the
reason in each file, are in `excluded/`: a 21,000 K star and a Gaia Cepheid, and three stars whose fundamental mode MESA
found stable (their Gaia luminosity 0.55-0.93 mag above the McNamara (2011) fundamental-mode period-luminosity relation).
Two of these were replaced by the brightest star of the same cell within 0.3 mag of that relation (Gaia DR3
6166702979761079296, 4467895224944673408); the cell 0.178-0.200 d has none yet. Model shapes are near-sinusoidal
(R21 0.11-0.23, against > 0.2 observed; Poretti 2001), and the amplitudes are set, not predicted by the model.

## Detached eclipsing binaries per unit volume (`libin_debms_*`, `libin_debevolved_*`), 2026-12-16

The `libnm_detached_ms` and `libnm_detached_evolved` primaries were spread evenly in log mass (main sequence: 310 of
504 above 2 Msun; evolved: every primary 2.5 Msun or more, 93 of 187 larger than 30 Rsun), so placed at distances drawn
from the Galaxy's star density they come out far too bright. The new families (generator `detached EB`, with
each star's mass, radius, Teff and stage given, as the old families' generator) keep the PHOEBE model and the orbit, eccentricity and
inclination sampling of `tools/nonmesa_grid.py` `orbit()`, but mix the primaries **per unit volume**: main sequence
from the 20 pc census (Kirkpatrick et al. 2024; A-M, Teff 2300 K or more) weighted by the companion fraction at each
mass (Duchene & Kraus 2013), radius and mass from Mamajek's sequence; evolved from solar PARSEC isochrones (4 Myr to
10 Gyr, constant star formation over 10 Gyr, Kroupa IMF, subgiant branch to early AGB with log g 0 or more), the same
companion fraction. Companion mass ratio uniform; the companion on the same dwarf sequence or the same isochrone.
512 each: main sequence median primary 0.37 Msun (305 below 0.45 Msun, 2 above 2 Msun); evolved median 1.18 Msun
(481 of 512 between 0.8 and 2 Msun; 272 subgiants, 146 red-giant branch, 90 core helium burning, 4 early AGB; none
above 4 Msun, their real share being under 0.2%). Evolved systems whose primary is more than 60 times the companion's
radius are skipped (PHOEBE's mesh cannot resolve the companion; such eclipses are under 0.3 mmag). meta.json carries
both stars' mass, Teff, radius, log g and stage and the out-of-eclipse absolute G (Vega), beta and rho (AB). Design:
`data/library/deb_20261216.json` from `tools/deb_library.py` and the committed isochrone points
`data/library/deb_parsec_constant_sfr.csv`; the old families are kept as they are.

## Dwarf novae with outburst cycles (`libin_dncycle_*`), 2026-12-18

Replaces `libin_dwarf_nova_*` for injection. Those had one outburst each with a mathematically flat plateau of up to
20 d (75% longer than 5 d) and no flicker; in the f247 nights 87% changed by less than 0.05 mag within a night (review,
2026-12-18). Generator "dwarf nova cycle" (`synthstar/dwarfnova.py`): a 120-day stretch of a dwarf nova's light curve
built in magnitudes from published outburst statistics, the spectrum at each step the steady-disc model with the
accretion rate set so Argus rho follows the light curve (outbursts get bluer: beta - rho about -0.3 at peak).
- Normal outbursts: duration from the orbital period (Otulakowska-Hypka et al. 2016 eq. 19; wide outbursts eq. 20, a
  third of U Gem / Z Cam outbursts, assumed), decline at the Bailey rate 0.53 P^0.84 d/mag, rise 2-3x faster; amplitude
  from the Kukarkin-Parenago refit with 0.7 mag scatter; tops fade (no flat plateaus).
- Superoutbursts (SU UMa, WZ Sge): amplitude, rise, plateau length and final decline from Otulakowska-Hypka et al. 2016;
  plateau fading ~0.12 mag/d (Kato et al. 2013); superhumps of ~0.25 mag (Smak 2010) at P_orb (1 + eps) (Stolz-Schoembs
  relation), growing over ~1.4 d from maximum and fading 6.3% of their peak per day; supercycle from the cycle (eq. 14).
- Z Cam standstills 1-1.5 mag below maximum; successive cycle lengths vary (lognormal, sigma 0.3).
- Flicker: separate datasets in sed.h5, `flicker_time_days` (1-min steps, 2 d, repeat cyclically), `flicker_factor`
  (columns beta, rho; multiplicative, mean 1; log-normal flux, power spectrum flat below ~45 min, slope 1.3 above; FWHM
  in quiescence ~0.20 mag, beta 1.10x rho; Bruch 2021, 2022) and `flicker_scale` on the light-curve steps (1 quiet, 0.2
  in outburst, Bruch 2021 fig. 9). Apply 1 + (flicker_factor - 1) x flicker_scale(t).
Design (`tools/dwarfnova_library.py`): 128 U Gem, 64 Z Cam, 224 SU UMa, 96 WZ Sge (coverage), each with sky_weight =
space-density share (Inight et al. 2023) per template, and for WZ Sge times 120 d / its supercycle (median 11.5 yr,
Kato 2015), because every WZ Sge template holds its superoutburst. Quiescent absolute G per type from Inight et al. 2023.
Check (44 built on the Mac): share of time at least 1.5 mag above quiescence, median U Gem 6.7% (CRTS median duty
cycle 5.8-8%, Coppejans et al. 2016), SU UMa 11%; in 8-h nights spent in outburst the stored curve changes by a median
0.11 mag (42% under 0.05 mag, mostly superoutburst plateaus, which really fade ~0.04 mag per 8 h), before flicker.
Not included: donor star, bright spot and orbital humps, eclipses, echo outbursts, ER UMa stars. Assumed (not
fitted): period shapes within each type, white-dwarf temperature ranges, wide-outburst share, standstill chance.

Design of 2026-12-22 (`data/library/dncycle_20261222.json`; the 2026-12-18 one is kept and still builds the same):
peaks tied to the orbital period. Each star's mean normal-outburst maximum is M_V = 5.70 - 0.287 P(h) (Patterson 2011
eq. 3; WZ Sge superoutburst maximum 4.5) plus 0.3 mag star-to-star scatter, as seen at i = 56.7 deg (the relation's
direction-averaged disc), and the star's own inclination changes what is seen. Quiescence stays Inight's; the star's
mean amplitude is the difference (clipped 1.5-6 mag; WZ Sge 6-9.5), each outburst scattering about it by 0.25 mag.
Before, amplitudes came from the cycle length independently of quiescence, so peaks scattered widely about the
relation and 18 of 48 test outbursts had outer discs below 6500 K. Check (48 built on the Mac, files 000, 004, 006,
009, 013 and 014): no peak reaches the top of the accretion-rate grid (5 WZ Sge peaks did); every relation peak has an
outer disc of 6607 K or more (the coolest, 7.0-7.2 h U Gem and Z Cam stars); quiescent G medians U Gem 7.82, Z Cam
8.01, SU UMa 10.20, WZ Sge 11.81 (Inight 7.83, 7.83, 9.90, 11.77); outbursts bluer than quiescence in 41 of 48 (the
other 7 stretches hold no outburst). Mean amplitudes come out above the cycle-length relation (median +1.25 mag SU
UMa, +1.08 Z Cam, +0.02 U Gem) and no longer follow the cycle length; with that relation as the amplitude instead, SU
UMa quiescence was 1.5 mag brighter than Inight's.

## Microlensing from a Galactic model (`libin_ulensphys_*`), 2026-12-18

Replaces `libin_ulens_*` for injection. Those events had timescales drawn log-uniform 0.01-500 d with no lens, distance
or velocity behind them; placed by the image maker, most kept events were longer than 100 d and implied lens-source
speeds of a few km/s (review of the f247 nights, 2026-12-18). `tools/ulens_physical.py` draws each event from a Galactic
model along one line of sight (default l 36, b +39, the f247 field): source distance from the Jurić et al. 2008 star
density (thin and thick disc, halo) times distance squared, lens distance along the way, lens mass from the Kroupa 2001
initial mass function with stars above 1 Msun turned into remnants as in Gould 2000 (white dwarfs 0.6, neutron stars
1.35, black holes 5 Msun), velocities from rotation plus the dispersions of each population (Bland-Hawthorn & Gerhard
2016; Robin et al. 2003), and impact parameter uniform 0-1.5. 400,000 such events are weighted by how often they
happen (n_S D_S^2 n_L theta_E D_L^2 mu_rel; Han 2008 eq. 9), and the 1024 templates are drawn by that weight from the
events whose peak is brighter than Argus rho 21 with at least 0.05 mag of brightening (no dust). Source stars are the
per-unit-volume mix of `libin_ulens_*`. A lens on the main sequence adds its own unmagnified light (the blend), so the
events change colour slightly; remnants and brown dwarfs are dark.

Each template is the source and lens seen from 10 pc at the design source distance `physics.d_source_pc` in meta.json;
the image maker places the source there (t_E and rho hold only at that distance; at another distance D they scale as
sqrt(D/d) and (D/d)^-1/2). meta.json also has lens mass and kind, lens distance, populations, mu_rel, v_t and theta_E.

Check (`tools/ulens_physical.py`, the same model on Galactic-plane sight lines l 30-60, |b| 1.5-2, sources within 8 kpc):
rate-weighted mean t_E 53-58 d, median 40-43 d, 5% below 10 d. Published disc samples: mean 61.5 +- 5.0 d with very few
events below 10 d (OGLE-IV, |l| > 20 deg; Mróz et al. 2020), 61.0 +- 8.3 d (ZTF; Rodriguez et al. 2022), 51.7 +- 3.3 d,
median 42.0 d (ZTF DR17; Medford et al. 2023). At l 36, b +39 the model gives mean 33 d, median 23 d (sources mostly
thick disc and halo, faster); no survey has measured high-latitude timescales; Han 2008 predicts 19-27 d for bright
nearby sources. Library: t_E 5-95% 4.6-86 d, design source distances 1.6-14 kpc (median 6.5), 72% luminous lenses.
Not included: annual parallax, binary lenses, unrelated blends, dust (lens and source get the image maker's one distance).

The finite-source magnification (`transients.magnification`) now integrates A - 1 without cancellation: far from the
lens (u >> rho) the old sum lost A - 1 entirely (u = 50 lens radii, rho 3e-5: out by about 2e-4 of the baseline).

## Microlensing of ordinary stars (`libin_ulens_*`), 2026-12-16

The `libin_microlensing_*` sources are MESA templates picked by Gaia BP-RP alone (median absolute rho -0.1, mostly
giants), so placed at distances drawn from the Galaxy's star density they come out far too bright. `libin_ulens_*`
(generator `microlensing star`, `make_microlensing_star` in `synthstar/transients.py`) uses the same lens, time steps
and blend rule, light = (fs A + 1 - fs) x the star, but the star is a spectrum from the atmosphere grid
(`Kurucz2003all_BT-Settl`) of a given type, Teff, log g and radius at 10 pc; the star is the whole baseline light,
the lensed source fs of it. meta.json carries the star's parameters, its type and its quiet absolute G (Vega), beta and
rho (AB). The 1024 design points (as many as `libin_microlensing`; event parameters over the same ranges) are
`data/library/ulens_20261216.json`, made by `tools/ulens_library.py` from two committed inputs
(`ulens_census_20pc.csv`, `ulens_parsec_evolved.csv`). The number per type is the share **per unit volume**, because
the image maker draws each template's distance from the Juric et al. (2008) density: main-sequence F/G/K/M split as
in the 20 pc census (Kirkpatrick et al. 2024; 38 F, 41 G, 125 K, 804 M), subgiants 1.1% (Reylé et al. 2021, 10 pc:
12), giants 0.40% (Golovin et al. 2023, CNS5 25 pc: 4); white dwarfs, L/T/Y dwarfs and A stars excluded (the design
file says why). Dwarf radius, mass and log g from Mamajek's sequence; subgiants and giants along a PARSEC isochrone
(solar, 3.2 Gyr). Most M-dwarf events are too faint to be seen at the distances drawn: an estimate (not the image
maker's rule; peak rho brighter than 16, at least 0.1 mag, along l 33.4, b +38.7) gives 4.4% of draws detectable
overall and 0.6% for M dwarfs, so the image maker discards many of these templates.

## General Argus stellar library: Newton expansion, 2026-10-19

Goal: reusable intrinsic MESA models from which to synthesize observed Argus fields.
The library's number of templates per type is **not the abundance of that type on the sky**.

### Queue additions

`python tools/expand_library_queue.py` validates without enqueuing. Add `--enqueue`
to publish 19 queue files atomically, without replacing existing RR Lyrae files.
Newton's existing `tools/newton_queue.sh` picks these up after its existing RR
files, using its current worker limits. No second runner is required.

- 62 new evolutionary tracks: 59 ordinary-star tracks and 3 helium-flash/HB
  pilots. Initial mass 0.6--20 Msun; [M/H] -2.5--+0.3. Six ordinary tracks
  form an initial pilot. The existing five `argus_sim_seds` tracks are reused.
- 36 representative Gaia DR3 Cepheids: 17 classical fundamental, 9 classical
  first-overtone, 5 BL Her and 5 W Vir. Occupied log-period (0.1 dex) and
  metallicity (0.5 dex, unknown separately) cells, with common cells first and
  minimum coverage per supported subtype. A relatively bright source in each
  cell is modelled with the existing Gaia distance/dust/composition recipes.
  This is representative coverage, **not random population sampling**.
- 12 HADS pilot models selected from observed ASAS-SN HADS period cells (0.05
  dex, 0.03--0.3 days), with Gaia DR3 identifiers and the same loose declination
  cut. Common period cells plus short/long-period coverage. These inherit the
  existing RSP radiative-only approximation; amplitudes are not a validated
  prediction of the HADS population. Gaia/ASAS-SN class disagreement can change
  the modelled type; missing physical parameters can reject a candidate at build
  time. Use each built object's actual metadata rather than its selection label.
- Manifest / observed catalogue cell counts:
  `data/library/sky_library_20261019.json`. Input catalogue:
  `data/library/gaia_cepheids_population.ecsv` (VizieR I/358/vcep).
  HADS input: `data/library/asassn_hads_population.ecsv` (II/366/catv2021).

The Cepheid selection excludes declinations below -59 degrees, a loose
ever-visible limit for McDonald, not an Argus footprint/cadence selection.
The classical-Cepheid mass-luminosity prescription, fallback metallicities,
Type II mass assumption and zero bolometric-correction approximation are
inherited from `synthstar/gaia.py`; fitted spectra are not exact stellar truth.

### Outputs and their use

Ordinary tracks: `runs/<track>/seds.h5`, also copied into
`stars/lib_evol_<track>/seds.h5` with `track.json` and normal library metadata.
The `MESA evolution track` generator has timing `library`. Its **plural**
`seds.h5` contains many evolutionary ages; it is not a periodic `sed.h5` and
cannot be placed directly into `observe.py`. A sampler must select an intrinsic
stellar state first. Existing periodic-star outputs keep their existing format.

Quality checks: exclude pre-MS unless deliberately modelling a young population;
apply `model/inside_atm_grid`; assess `model/fbol_sed_over_L` per state. The
library wrapper requires at least one post-ZAMS state within the atmosphere grid
and with bolometric closure within 10%, and reports that usable-state count.
Passing that test does not make every row of the track usable. Only ordinary
physical stopping conditions are accepted for newly run tracks; failed tracks
are not advertised as successfully built library objects.

Bulk low-mass tracks stop at helium ignition. The three separate pilots attempt
the flash through core-He burning to cover red clump/HB. They may fail and are
not a validated HB population model. Existing packed tracks are reused as-is.

### Turning coverage into a realistic sky

For a specific pointing, the existing Gaia field supplies observed positions,
fluxes and colours. Preserve its population rather than distributing library
templates equally. Match templates in intrinsic physical parameters/colour and
luminosity, with distance and dust treated consistently.

A population-weighted synthetic sky is a separate follow-on, not a requirement
for this physical coverage grid. That sampler would need spatial and
age-metallicity distributions/SFH for the disk, thick disk, halo and satellites,
binary/variable incidence, evolutionary dwell times, and Argus throughput,
extinction, limiting magnitude, saturation and cadence selection. It should
weight in stellar age, not by adaptive MESA row count, and restrict old
populations to appropriate ages.

Observed Gaia cell counts are retained as provenance, not promoted to unbiased
all-sky occurrence rates. Gaia selection varies with magnitude and crowding:
https://www.cosmos.esa.int/web/gaia/dr3-data-gaps

### Completeness pilot queue: 2026-10-21

The next queue batches broaden physical coverage; their template counts are not
intended to reproduce the IMF or event rates.

- Seven lower-main-sequence MESA tracks: 0.45--0.8 Msun across solar to
  metal-poor compositions. The 0.45 Msun case approaches the current Kurucz
  floor; spectra below about 3500 K remain unsupported.
- Three 1.5, 2, and 3 Msun solar-composition tracks continue through core-He
  burning to log L/Lsun = 3.8 as AGB / LPV structural pilots. They save restart
  photos every 500 models and retry from the latest photo for up to four total
  attempts. These tracks do not produce Mira pulsation cycles; cool AGB
  atmospheres and a validated LPV pulsation model are still needed.
- Twelve PHOEBE cases: eight detached systems spanning cool through B-type
  components, low mass ratio, near-Roche geometry, evolved radii and eccentric
  orbits, plus four W UMa contact systems spanning period, mass ratio, primary
  temperature and fillout. Semidetached systems remain unsupported.

Queue batches, also kept under `queue/` on Newton:
`sky_20261021_10_faint_star_tracks.toml`,
`sky_20261021_20_lpv_checkpoint_tracks.toml`, and
`sky_20261021_30_phoebe_binaries.toml`.

### Remaining physical coverage gaps

- Cool M dwarfs below the Kurucz atmosphere range: the new track pilot reaches
  0.45 Msun near the grid edge, but cooler spectra need appropriate atmospheres;
  do not silently clamp their spectra.
- White-dwarf cooling spectra; cool TP-AGB atmospheres and LPV pulsation cycles;
  nonradial/multimode pulsators; rotational spots and flares.
- Semidetached and compact-companion binaries, with irradiation, spots and
  mass-transfer physics beyond the current detached/contact PHOEBE models.
- Optional population weights and selection validation, if a realistic synthetic
  star-count distribution is later required. They are separate from model-family
  coverage.

## Non-MESA sky-library coverage: 2026-10-20

The separate non-MESA library contains **5,584 candidate templates**, not 5,584
prevalidated physical systems or an astrophysical population sample. Accepted
objects live in `stars/libnm_*/`, in the existing `sed.h5` / `star.toml` format.
The original MESA queue and its four-attempt policy are unchanged.

### Coverage

| Family | Candidates | Main axes |
|---|---:|---|
| Detached main-sequence binaries | 512 | M1 0.65--12 Msun, M2 0.65--M1; empirical solar-metallicity Teff/radius relation; circular/eccentric orbits; eclipse, grazing and lower-inclination controls |
| Detached evolved binaries | 256 | Coeval components from existing solar-metallicity MESA SED tracks; evolved primaries 3/5/10 Msun initially; lower-mass companions; period <=3000 d |
| W UMa contact binaries | 512 | P 0.22--1 d; q 0.12--1; primary Teff 4400--7500 K; T2/T1 0.88--1.02; fillout 0.02--0.8; inclinations |
| Microlensing | 1024 | tE 0.01--500 d; u0 0.001--3; point/finite source rho 1e-5--0.1; fs 0.01--1; intrinsic BP-RP -0.3--2.3; baseline 8--25 AB |
| Dwarf novae | 512 | WD mass 0.5--1.3 Msun; T 7000--50000 K; disc radius 0.1--0.8 Rsun; accretion, rise, plateau, decay, inclination and distance |
| sncosmo template diversity | 2448 | 204 latest registered source names x 12 redshift/peak-M/host-dust combinations; z 0.001--0.3; host E(B-V) 0--0.7 |
| Additional SALT shape/colour | 320 | 64 samples for each of 5 SALT source names; x1 -3--3; c -0.25--0.4; correlated reference magnitude plus scatter, redshift and host dust |

Ranges are design bounds; deterministic scrambled Sobol samples generally fall
inside the endpoints. Extra dimensions without an implemented physical model
are not varied arbitrarily. The eight registered Pop III sources are explicitly
excluded: the high-redshift/IGM treatment required for their optical observation
is not in the current generator. All included source names, pinned versions,
parameters, references and exclusions are in `data/library/nonmesa_20261020.json`.

The default SNEMO/SUGAR/etc. template is included where supported, but this is
not a dense unconstrained grid of their higher-dimensional empirical basis
coefficients. V19 corrected/uncorrected sources and multiple templates of one
subtype are alternative descriptions, not independent abundance counts.

### Physics and quality limits

Detached components are within both Eggleton Roche lobes **at periastron**.
Evolved pairs share age and metallicity from existing tracks; the main-sequence
grid uses the existing Pecaut--Mamajek relation rather than arbitrary independent
temperatures, masses and radii. Contact models receive a rough MS-density
prefilter, then PHOEBE's actual geometry checks. All accepted binary components
must be inside the supported atmosphere grid. Metal-poor binaries and a complete
evolved mass/age grid await the expanded MESA tracks.

PHOEBE currently uses blackbody intensities, manual/default limb darkening and no
irradiation, with atmosphere SEDs weighted by the existing BP/RP mesh method.
There are no spots, mass transfer, semi-detached systems or accretion luminosity
in these binary generators. Dense parameter coverage does not remove those
approximations. Full orbits retain the existing 401 phase samples / 3000-triangle
mesh setting; very narrow eclipses still need cadence/resolution validation.

Microlensing is a point lens with a uniform finite source; blends share the
template colour, without binary lenses, parallax or limb darkening. Dwarf-nova
outbursts are the existing variable steady-disc + blackbody WD approximation,
not a solved disc-instability model; donor/spot/line and eclipsing-disc physics
are absent. GRB afterglows were previously removed from the current generator;
an old stored GRB model does not mean an active GRB generator is available.

All candidates use existing source generators. A model must have finite,
ordered axes, positive flux and full Argus optical wavelength coverage. Small
negative samples in noisy empirical SN spectra are retained and counted, never
silently clipped; appreciably negative broad optical integrals are rejected.
At template phase edges, a contiguous valid window around optical maximum may
be retained if it spans at least half of the supplied phase interval. The
original bounds and trimming flag are recorded in the HDF5 attributes, and
accepted bounds in the quality record; no flux is clipped or extrapolated.
No extrapolation is used to make an unsupported sncosmo wavelength range fit.
Coverage counts and validated completions are reported separately.

Builds happen in a staging area. Only models passing validation are moved into
`stars/`; failures and logs stay under `outputs/nonmesa_library_20261020/`.
Each forward model has a 15-minute budget. Failed candidates are recorded and
skipped on resume, rather than being retried forever. Network/source failures
may require explicit retry after fixing the underlying issue.

### Resources and operation on Newton

Newton has 32 logical CPUs; MESA was already using about 30. Free RAM alone
cannot speed CPU-bound models. The new independent service has three isolated
single-thread workers: up to two PHOEBE jobs and one transient job, sharing a
total two-core CPU quota. This fills otherwise idle capacity when one job waits
for data. The transient worker retains quality-filtered stellar templates in
RAM instead of reloading them for every microlensing event. They run concurrently
with MESA. Pilot runs use one worker per lane; the full run waits on the same
exclusive lock until the pilots finish, then resumes all remaining candidates.

- `CPUQuota=200%`: at most two CPU cores' worth in aggregate.
- `MemoryHigh=24G`, `MemoryMax=28G`; `Nice=10`, `IOWeight=10`.
- PHOEBE multiprocessing/MPI and BLAS/OpenMP threading are disabled in these
  workers, preventing nested oversubscription.
- New jobs pause when system-available memory is below 8 GiB or free disk below
  100 GiB. The output budget is tens of GB, not a second copy of the whole sky.
- Resume is per-model; the single-runner lock prevents duplicate dispatch.

Newton's configured Python is **`/usr/local/bin/python3` (3.13)**, which has the
science packages. `/usr/bin/python3` is a different interpreter without them.

```bash
cd ~/MESA_Argus
python3 tools/nonmesa_library.py status
systemctl --user status argus-nonmesa-library
journalctl --user -u argus-nonmesa-library -n 30
```

Definitions are also exported as normal star TOMLs in
`examples/stars/nonmesa_20261020/`. `tools/nonmesa_grid.py` generated the manifest
and refuses to replace it with a changed design; it does not reproduce newton's names bit for bit (see "Why ~900
built objects are not named in the design list"). The systemd unit source is
`tools/argus-nonmesa-library.service`.

These template counts are **not occurrence rates**. A sky sampler still needs
binary/transient incidence, correlated physical population priors, distances,
extinction, event epochs, instrument noise, saturation/depth and cadence. This
library broadens supported phenomenology; it does not cover every physically
possible transient or binary system.
