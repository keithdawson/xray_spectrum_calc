# Physics review and implemented corrections

Reviewed against the original checkout at `77072bf`. The changes improve the
spectral calculation and its numerical consistency. They do **not** establish
experimental accuracy for detector fog, spatial resolution or absolute CT CNR.

## What was corrected

| Area | Finding | Implemented correction |
|---|---|---|
| Attenuation | Runtime linear interpolation introduced curvature errors despite log-interpolated source data. CT calculations used a different attenuation source. | Shared log-log interpolation, NIST coefficients and densities for filters, targets and detector. Reject unsupported energies. |
| Spectrum integration | Trapezoidal integration half-counted endpoint bins; some scripts used SpekPy's duplicated plotting coordinates. | Bin-centre spectra with consistent midpoint widths. All photons in the first/last bin are included. |
| K fluorescence | Emission used normal-path escape at every angle, rounded lines to one bin, and moved out-of-grid lines to the grid boundary. | Angle-integrated oblique escape; two-bin deposition conserving photon count and energy; omitted out-of-grid lines. |
| Atomic data | Generator caught every library error as “below edge,” yielding false zero K absorption from 300.1–500 keV. Missing K-beta caused Na/Mg to be omitted entirely. | Regenerated Z=11–92 tables over supported 1–300 keV; propagate unexpected errors; retain alpha-only emitters; preserve distinct edge anchors. |
| Compton & Rayleigh scatter | Isotropic, unchanged-energy secondary spectrum; coherent (Rayleigh) scatter removed from primary without entering accepted secondary spectrum. | Normalized Waller–Hartree (`Klein–Nishina × S(q, Z)`) incoherent angles with small-angle binding suppression, Compton recoil energy loss, oblique escape, and conservative redistribution, plus coherent (Rayleigh) elastic scatter weighted by Hubbell relativistic atomic form factors `(1 + cos²θ) |F(q, Z)|²` and `CS_Rayl` (`MT502`). |
| Detector/CNR | Optimizer treated energy signal as Poisson counts and omitted the energy-deposition weighting used by contrast analysis. | Shared detector mean and second-moment response; independent A/B noise; fixed-capacity normalization; optional inclusion of filter secondary fog in detector load and variance. |
| Optimizers | Omitted downstream fluorescence cascades and no-filter/end-point choices; geometry was hardcoded. The “emission line” objective actually retained the entire high-energy band. | Multi-layer upstream cascade generation, optional scatter-fog inclusion in fluorescence and CNR optimizers, physical filter-to-detector acceptance cone calculator, pre-filtration stack mode, configurable high-energy cutoff threshold, and precomputed log-attenuation / normalizer caches. |
| Source units | SpekPy's fluence per area was displayed as total power; selected distance only changed air absorption. | Tube-current control, inverse-square source scaling, W/cm² and photons/cm²/s labels, and persistent CSV normalization metadata. Relative spectra retain arbitrary units. |

The underlying NIST attenuation master was checked against all 92 elements'
original anchors: values matched, and no duplicate energies or nonpositive
coefficients were found. It did not need regeneration. NIST defines attenuation
as removal from a narrow beam and supports mass-fraction mixture additivity.
[NIST attenuation definitions](https://physics.nist.gov/PhysRefData/XrayMassCoef/chap2.html)

The K-shell data are **Kissel** partial photoionization cross-sections from
`CS_Photo_Partial`; the former Scofield provenance and blanket <1% agreement
claims were incorrect. Data remain generated offline; neither xraylib nor
xraydb is imported by the app at runtime.
[xraylib API](https://github.com/tschoonj/xraylib/wiki/The-xraylib-API-list-of-all-functions)

## Equations and interpretation

Let `T = density × thickness_mm / 10` in g/cm², with mass coefficients `mu` in
cm²/g. Primary transmission is `exp(-mu(E) T)`. For an outgoing direction
`c = cos(theta) > 0`, the fluorescence/scatter depth factor is

```text
J(E, E', c) = integral from 0 to T of
             exp[-mu(E) x - mu(E') (T-x)/c] dx.
```

The implementation evaluates this analytically using a cancellation-resistant
exponential difference. Isotropic fluorescence integrates `J dc/2` over the
accepted cone and multiplies by K photoionization, fluorescence yield and line
branching. For fluorescence, both `mu` values exclude scatter, because a scattered
photon can still excite the K shell or escape. Incoherent (Compton) scatter weights the Klein–Nishina differential
shape by the Waller–Hartree / Hubbell et al. (1975) atomic incoherent scattering
function `S(q, Z)` with `q = (E / 12.3984193 keV·Å) sqrt((1-c)/2)` (normalized
over `c in [-1, 1]` using a `s = sin(theta/2)` quadrature rule that removes the
endpoint square-root singularity) and `E' = E / [1 + E/(510.99895 keV) (1-c)]`.
Coherent (Rayleigh) scatter is elastic (`E' = E`) and weights the unpolarized
Thomson angular factor `0.5 (1 + c²)` by the squared relativistic Hartree–Fock
atomic form factor `|F(q, Z)|²` (`COHERENT_FF` in `fluorescence_k_data.py`),
scaled by the tabulated coherent mass cross-section `MT502` (`CS_Rayl` in
`pyne_edpl/ZA*.csv`). Because `|F(q, Z)|²` is strongly forward-peaked (`F(0, Z) = Z`),
a large fraction of Rayleigh scatter falls inside forward acceptance cones.
Partial rates are capped against the NIST total to prevent mixed-source edge
discrepancies creating photons. This bound is a numerical consistency measure,
not a resolution of source-data uncertainty. The Compton relation and
Waller–Hartree binding factor follow the
[Geant4 reference](https://geant4.web.cern.ch/documentation/dev/prm_html/PhysicsReferenceManual/electromagnetic/gamma_incident/compton/compton.html)
and [Livermore Compton model](https://geant4.web.cern.ch/documentation/dev/prm_html/PhysicsReferenceManual/electromagnetic/gamma_incident/compton/livermore_compton.html).

For the detector, `p = 1-exp(-mu T)` and `q = E mu_en/mu`. With incident bin
counts `N`, the idealized mean is `S = sum(N p q)` and variance is
`V = sum(N p q²)`. These assume deterministic energy `q` per interaction. For
independent A/B rays and fixed air-path detector capacity `Q` in keV:

```text
CNR = sqrt(Q) |S_A-S_B| / sqrt[S_air (V_A+V_B)].
```

The optimizer reports the coefficient multiplying `sqrt(Q)`, not an absolute
CNR. This follows compound-Poisson energy-integrating statistics; the selected
deterministic response is an approximation to the required second moment.
[Energy-integrating CT statistics](https://pubmed.ncbi.nlm.nih.gov/17404467/)

`mu_en/mu` represents local energy transfer/loss, not the escape probability of
a particular finite screen. Secondary reabsorption and event-energy variation
cannot be recovered from these coefficients alone. Compound `mu_en` additivity
is also approximate because charged-particle radiative losses are not strictly
additive. [NIST energy-absorption definitions](https://physics.nist.gov/PhysRefData/XrayMassCoef/chap3.html)

## Reproducible comparisons

Run `python physics_benchmark.py`: SpekPy W, 100 kVp, 12° anode, 0.1-keV bins,
1-mm Al source filtration, 1 mAs at 100 cm, 30° full secondary acceptance.
Numbers below are integrated accepted photon fluence per cm² per mAs. The
changes reflect the revised approximation; they are not measured correction
factors for a real detector.

| Foil | Fluorescence before | Fluorescence after | Scatter (isotropic Compton) | Scatter (Compton `S(q,Z)`) | Scatter (Compton `S(q,Z)` + Rayleigh `|F(q,Z)|²`) |
|---|---:|---:|---:|---:|---:|
| Cu 0.05 mm | 196,235 | 203,176 | 24,868 | 16,116 | 709,983 |
| Mo 0.05 mm | 974,253 | 1,016,089 | 18,476 | 12,401 | 761,682 |
| Ta 0.05 mm | 219,385 | 227,417 | 19,478 | 11,009 | 1,798,742 |
| W 0.10 mm | 226,198 | 245,517 | 22,044 | 12,968 | 1,906,173 |

Primary transmission changes by less than 0.04% in these examples. Fluorescence
rises by approximately 4–9%: oblique escape lowers it by 0.3–1.1%, and keeping
scattered photons in the foil (see "Comparison with Geant4") raises it. While Waller–Hartree binding (`S(0, Z) = 0`)
suppresses forward 30°-cone incoherent Compton scatter to 11,009–16,116
photons/cm²/mAs, coherent (Rayleigh) scatter has `F(0, Z) = Z` (`|F(0, Z)|² = Z²`),
which strongly concentrates elastic scatter into forward angles (`θ <= 15°`) and
makes forward-cone Rayleigh scatter a dominant component of the accepted
scattered field, particularly for high-Z filters (`Ta`, `W`).

For the detector/CNR comparison, use the same 100-kVp/12° source with 0.5-keV
bins, FR4 1 mm versus Cu 0.035 mm, and Gadox 0.2 mm. Weber contrast changes from
12.0058% to 11.8902%. Add common FR4 1.6 mm plus Sn63Pb37 solder 0.5 mm, path
multiplier 3, and maximum exposure penalty 5 for the filter search:

| Material | Previous optimum, mm | Corrected optimum, mm |
|---|---:|---:|
| Mo | 0.27189 | 0.19750 |
| Cu | 0.82061 | 0.59345 |
| Sn | 0.26699 | 0.21468 |
| Al | 15.52964 | 12.36749 |

The ranking is unchanged in this example, but optimal thickness falls 20–28%.
Old/new CNR scores have different noise definitions and cannot be compared
directly. These API benchmarks omit downstream air unless explicitly supplied.

The standalone 220-kVp, 2-mm-maximum high-energy optimizer still ranks
Zr 0.19 mm first. Its score changes by -0.082%; Tm's score changes by +3.62%
because bin-centre handling matters near its edge and the W characteristic
lines. The Sm optimum changes from 0.09 to 0.08 mm.

## Comparison with Geant4

`monte_carlo/` holds an independent Geant4 11.5 simulation of the foils, and
`test_monte_carlo_reference.py` checks the model against its stored results. The
two share the SpekPy source spectrum, densities and atomic masses, so this does
not test the source. It is not a measurement of a real scanner. Values are
model / Geant4 for a 220 kVp W spectrum and a 30° cone unless noted. Statistical
uncertainty is 1% or less for fluorescence, except Cu (3–5%) and Mo 0.5 mm (1.6%).

| Foil | Primary | Fluorescence before | Fluorescence now | Scatter |
|---|---:|---:|---:|---:|
| Cu 0.5 mm | 0.996 | 0.90 | 1.05 | 0.93 |
| Cu 1 mm | 0.993 | 0.87 | 1.10 | 0.93 |
| Mo 0.1 mm | 1.000 | 0.92 | 1.00 | 0.90 |
| Mo 0.5 mm | 0.999 | 0.83 | 1.02 | 0.89 |
| Ag 0.1 mm | 1.000 | 0.92 | 1.00 | 0.90 |
| Sn 0.5 mm | 1.000 | 0.83 | 1.02 | 0.89 |
| Gd 0.1 mm | 0.999 | 0.95 | 0.99 | 1.03 |
| W 0.1 mm | 0.992 | 0.91 | 0.98 | 1.10 |
| W 0.3 mm | 0.979 | 0.80 | 1.01 | 1.06 |
| Pb 0.25 mm | 0.990 | 0.87 | 0.96 | 1.07 |

**Fluorescence, corrected.** For very thin foils the model matched Geant4 within
about 2%, so yields and K cross sections were right. In thicker foils it treated
every scattered photon as lost. Now only absorption removes the exciting and
line photons. Nothing was fitted to the simulation. Foils not used to choose the
correction (Nb, In, Er, Au, Zr, and Sn and W with Geant4's PENELOPE physics)
agree within 3%. Copper, whose fluorescence is small, is 5–10% high.

**Remaining differences, not corrected.**

- Coherent scatter depends on the database. For a thin foil, Geant4's own
  Livermore and PENELOPE models differ from each other by 2–14% in a 30° cone. For
  Gd, Ta, W and Pb the app's cross sections are up to 10–23% higher near the K
  edge, consistent with their leaving out anomalous dispersion. That also
  explains most of the 1–2% primary difference for W and Ta.
- Repeated scatter within a foil is omitted: about 1–4% of accepted scatter at 30°
  and up to 12% over a full hemisphere.
- Stray photons pass straight through later layers. For the stacks tested, total
  stray radiation is within 4% of Geant4 for cones up to 90° but 13–14% high at
  180°, where fluorescence alone is 17–21% high.
- Detector width is treated as the diameter of a circle. For a 250 mm square panel
  900 mm from a point source, with the filter 50 mm from the source, fluorescence
  is 15–25% low but scatter is up to 14% high. The two partly cancel: the stray
  share of the detector signal is 0.9–1.3% in both calculations. Correcting the
  area alone would make the total worse.

At 220 kVp the contrast optimizer's best thicknesses do not change. The
fluorescence optimizer's first-choice material is the same in all six cases
tried, and its thickness moves by at most 0.04 mm.

## Filter scatter at the detector

`monte_carlo/scatter_study.py` follows stray photons (scatter and fluorescence)
from the filter to a flat panel and writes `monte_carlo/scatter_study.csv`. The
setup is a point source at 220 kVp, a 250 mm square panel at 900 mm, a 0.14 mm Gadox
screen and a beam limited to the panel. Percentages are stray signal over direct
signal, averaged over the lit part of the panel. The scanned object's own
scatter is not included.

| Filter | At the tube (50 mm) | At the detector (850 mm) |
|---|---:|---:|
| Cu 0.5 mm | 0.9% | 5.6% |
| Cu 1 mm | 1.7% | 10.1% |
| Sn 0.25 mm | 1.0% | 14.6% |
| W 0.1 mm | 1.2% | 13.8% |

- At the tube, coherent scatter makes up 60–95% of the stray signal. At the
  detector, fluorescence dominates for tin and tungsten.
- It is not flat. The center of the panel gets 1.3–1.8 times the corner's share
  with the filter at the tube, and 1.8–2.3 times with it at the detector.
- Putting tin last instead of first (Al 1, Cu 0.5, Sn 0.5 mm) raises stray signal
  from 1.9% to 2.2%, because nothing after it absorbs its fluorescence. The order of
  Cu and Al makes no difference.
- A beam twice as wide as the panel raises stray signal from 0.9% to 2.1%.
- Behind a fully blocking 2 mm part, 200 mm from the source, over 90% of the stray
  signal remains with the filter at the tube. Behind 10 mm 23–32% remains, and
  behind 20 mm almost none. With the filter at the detector, 33–47% of it remains
  behind 20 mm. A filter there also absorbs some of the object's scatter, which is
  not simulated.

**In the app.** The cone is set from the filter-to-detector distance and the beam
width at the detector. Each pixel sees stray photons from the whole lit part of the
filter, so the beam width matters and the panel width does not. This gives the total
within 12% when the beam is no wider than the panel. For wider beams it is up to 24%
low, because the cone is round and leaves out the corners of a square beam. A model
of the exact panel shape was tried and was no better overall.

| Cu 0.5 mm | Geant4 | App |
|---|---:|---:|
| 50 mm from source, beam 150 mm | 0.52% | 0.48% |
| 50 mm, beam 250 mm | 0.93% | 0.94% |
| 50 mm, beam 375 mm | 1.57% | 1.43% |
| 50 mm, beam 500 mm | 2.08% | 1.83% |
| 50 mm, beam 1000 mm | 3.61% | 3.00% |
| 850 mm, beam 500 mm | 7.19% | 5.44% |
| 3 mm, beam 250 mm | 0.88% | 0.88% |

The app also gives the width of the smallest part that hides the whole lit filter
from the detector. For a square beam of width `W` at the detector, and the filter,
part and detector at `a < s < D` from a point source, it is
`sqrt(2) W a (D - s) / (D (D - a))`: 0.9 mm for a filter at 3 mm, 3.1 mm at 10 mm,
6.2 mm at 20 mm and 16 mm at 50 mm. In the simulation, less than 2% of the stray
signal remains behind parts wider than this. It applies near the middle of the
image. The focal spot size is ignored.

## Scatter from the scanned part

`monte_carlo/part_study.py` adds a circuit board to the same setup and writes
`monte_carlo/part_study.csv`. The board is 50 mm of FR4 with copper layers, 0.5 mm
solder balls, a 5 x 5 x 2 mm solder block and a 10 x 10 x 3 mm copper block. It sits
200 mm from the source, flat or edge-on, or flat at 600 mm. Direct signal is
ray-traced and agrees with simulated direct counts. Air, the stage and the detector
housing are not included. Values are for the solder block, as a percentage of the
direct signal there:

| Filter | Board scatter, flat | Filter haze, flat | Board scatter, edge-on | Filter haze, edge-on |
|---|---:|---:|---:|---:|
| Cu 0.5 mm, 10 mm from source | 20% | 1% | 32% | 21% |
| Cu 0.5 mm, 50 mm from source | 20% | 24% | 33% | 367% |
| Cu 1 mm, 50 mm from source | 13% | 33% | 35% | 429% |
| Cu 0.5 mm at 50 mm + Cu 0.5 mm at 850 mm | 11% | 145% | 24% | 1,679% |

- **Board scatter is small here**: 0.03–0.5% of the open-field direct signal in
  every case, because the panel is far away. Only dense spots notice it.
- **A filter at the detector is worse.** It removes little board scatter and adds
  far more of its own. Compared with the same copper at the tube, contrast of a
  0.1 mm detail in the solder block drops from 6.7% to 3.8%. Mounting it 5 mm from the
  panel, or using 0.25 mm Sn, also loses to the same metal at the tube there.
- **A filter close to the source is better.** Its haze then starts from a small
  spot, so a dense part casts a cleaner shadow. The gain is for parts of a few
  millimetres. Behind 0.5 mm balls the haze is unchanged at about 3.5%.

Geant4's PENELOPE models give the same picture. Uncertainty is 4–12% for most
solder-block values, but 20% or more for board scatter edge-on and for the
filter at 10 mm edge-on. The app does not model
scatter from the part.

## Validation and recommended next work

The automated suite covers analytic slab integrals, photon/energy conservation,
K thresholds and tabulated support, KN/Thomson limits, Waller–Hartree `S(q, Z)`
forward-scatter suppression and normalization, Hubbell `F(q, Z)` coherent
Rayleigh elastic scatter and normalization, independent angular/depth
integration, scattered-line shapes, physical acceptance-cone geometry, CNR
second moments/scaling (including secondary-fog penalties), optimizer
boundaries/cascades (including multi-layer upstream stacks and scatter-aware
secondary ranking), source distance/current scaling and cache invalidation.
Both repository-required test scripts pass. Streamlit smoke runs calculate
the saved filter stack, run both CNR and fluorescence optimizers, and load a
relative input spectrum without errors. The app applies the selected downstream
air path consistently to those two optimizer objectives. Packaging scripts
include the new modules.

For quantitative industrial-CT prediction, the next improvements should be:

1. **Full 2D/3D spatial transport and collimation.** The plane-slab cone
   calculator now supports deriving acceptance angle from filter-to-detector
   distance and aperture diameter, and includes both incoherent (`S(q, Z)`) and
   coherent (`F(q, Z)`) scatter, but still treats accepted secondaries as a 1D
   spectral sum rather than a 2D spatial point-spread / glare distribution across
   the detector plane.
2. **Finite-detector response and measured noise.** Use screen packing density,
   optical response, event-level energy-deposition moments, fluorescence
   reabsorption/escape and measured gain/noise. The present variance can be too
   small at a fixed mean, and CNR rankings can change with the detector.
3. **Comparison with calibrated measurements.** The Geant4 comparison below tests
   the calculation, not a scanner. Flat fields with known filters are still
   needed. Remaining transport gaps are L/M fluorescence, repeated scatter
   within a layer, object/air scatter and angular transport between layers.
   Heavy-element L emission can matter at lower tube voltages even when K
   fluorescence is absent.
4. **Cross-section consistency and uncertainty.** Compare low-Z high-energy
   Kissel partial rates with independent data; replace or qualify questionable
   tails. Differences between databases are particularly sensitive near edges.
   [NIST database comparison](https://www.nist.gov/pml/note-nist-x-ray-attenuation-databases)

These follow-ups need 2D spatial transport, detector characterization or an
independent transport reference. The application now describes its supported
approximation explicitly rather than treating spectra alone as a prediction of
spatial blur or reconstructed image quality.
