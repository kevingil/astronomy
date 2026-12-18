# Existing candidates · final assessment

**Catalog update** · The [current ledger](review/) supersedes the SIMBAD and VizieR coverage counts in this earlier assessment. The original results remain below for reproducibility.

17 December 2026 · [54 positions with distances, form and catalog checks](confirmation.csv) · [Full research register](REGISTER.md)

**No candidate meets all three requirements for a confirmed new object with a measured distance and established physical form.** Several gas concentrations have reliable redshifts. A redshift measures the emitting material. A galaxy, satellite or lensed image requires separate evidence. The search for new leads has stopped.

## Strongest evidence

Distances below are luminosity distances from Planck18, rounded to match the evidence. The [table](confirmation.csv) also reports lookback times. These are cosmological calculations from the redshift. They omit peculiar velocity, lens reconstruction and cosmology uncertainties. A conditional value applies only under the stated line identification.

| Existing lead | Distance evidence | Observed form | Novelty decision |
|---|---|---|---|
| [ACT 200](../research/act0414-200/) | Oxygen on two nights, z ≈ 0.71085, 4.47 Gpc | Compact emission knot. Optical structure changes with aperture. | No earlier explicit assignment found in the reviewed sources. The lens is known and a separate host is unconfirmed. |
| [SPT northeast 226](spt-ne/kinematics/) | Four lines, z ≈ 0.40974, 2.30 Gpc | Unresolved gas projected against a spiral arm. No separate optical center in the visit splits. | A UV entry lies 0.99″ away without a listed redshift. A distinct galaxy is unproven. |
| [SPT inner A and B](../research/spt0411-inner/) | Both near z = 0.9219, 6.14 Gpc | Two emission regions 6.53″ apart. Both a repeated image and two velocity fields remain viable. | Prior work highlighted the spiral. Priority for the gas interpretation remains open. |
| [J0224 west](repeat-ifu/) | Two independent JWST programs, z ≈ 6.5211, 64.95 Gpc | Gas separated from the nucleus by 1.7″. Intrinsic extent uncertain. | Could belong to the quasar system. No confirmed satellite. |
| [J0454 SW](../research/j0454-sw/) | Oxygen and Hα support z ≈ 6.333, about 62.8 Gpc, from one JWST visit | Compact line source behind the quasar. Separate stellar host unresolved. | The earlier literature review found no explicit separate identification. Independent confirmation and priority remain open. |
| [Carousel optical 2](more-muse/des0603/) | Three lines, z ≈ 0.49562, 2.89 Gpc | Compact gas and an optical knot. Older Hβ tests failed. | A new independent galaxy is unproven. |
| [J0148 peak 8](peak-8/) | Gas consistent with z ≈ 0.49958, 2.92 Gpc | Northeast optical peak, sensitive to aperture placement. | Could share the host of JWST 5988. |
| [ACT 192](act-dr11/wide/identity/) | **Conditional** z ≈ 1.14654 and 8.04 Gpc if [O II]. No second secure transition. | Repeat visible elongation 0.43″ × 0.27″. Euclid Y and J support the counterpart. | Strongest apparent form among the unresolved ACT cases. Intrinsic geometry and priority remain open. |
| [SPT 379](spt-ne/isolated/evidence/) | **Conditional** z ≈ 0.40994 and 2.31 Gpc if [O III]. | Compact 7059 Å line without persistent optical light. | Same signal as internal trial 225. An independent host is unconfirmed. |

## The two 7025 Å positions

[Trial 318](spt-ne/isolated/q318.md) and the [earlier trial 186](ab/muse/ne-tests.csv) lie 11.71″ apart. The [single-line fits](spt-ne/isolated/q318-fit.csv) give 7025.12 and 7025.22 Å. Each peak exceeded all 1,502 [same-wavelength comparison apertures](spt-ne/isolated/q318-field.csv) in both time groups. These ranks are descriptive because the sites were selected in these cubes. Localized emission is supported. A common redshift or gravitational lens relationship is unproven.

The [companion tests](spt-ne/isolated/q318-other.csv) covered 13 predictions at each position. The strongest combined contrast was 2.38 against the required 5. The [apparent widths](spt-ne/isolated/q318-spatial.csv) span 0.79–0.86″ at 318 and 0.56–1.04″ at 186, consistent with potentially unresolved sources. Neither [318](spt-ne/isolated/q318-light.csv) nor [186](spt-ne/isolated/q186-light.csv) has convincing fixed-position VIS, Q1, Y, J or H light. The nearest [Q1 detection](spt-ne/isolated/q318-sky.csv) to the refined 318 position lies 0.72″ away and is flagged. No distance or host is assigned to either.

## Other decisions

* [SPT 242, 84 and 89](spt-ne/perimeter/priority/field/epochs/) were previously detected in Euclid. The resolved 242 and 84 peaks have gas redshifts near 0.32047 and 0.41259. Those are potential measurements of known sources. Peak 89 lacks a secure distance. The carbon 95 region was already highlighted as an arc.
* [Roman](roman/) does not establish persistent counterparts for E0489 and E0525. The COSMOS-Web 676074 gas lies in extended galaxy light. The REBELS cutouts have no usable weight at the position.
* J1319, P184+01, the SPT southern plume, SPT 116 and the ESO 399-20 knot retain gas-level interpretations. ACT 4, ACT 228–230, the other ambiguous single lines, and apparent splits in the SN Nancy field lack secure independent identities. The two DESI pairs involve cataloged quasars. Their register values summarize proposed pairs. The nearest NED redshifts for pair 2 differ from the register and cannot confirm an association.
* [J232121](../findings/chandra-j232121-115415/) is an existing reported positional association. [F02-003](f02-003/) has repeated X-ray evidence. Neither has a secure class and distance. None of the other X-ray candidates establishes all three properties. The Swift, grouped lens, millimeter and off-target searches retain their [register decisions](REGISTER.md).

## Catalog coverage and limits

The [main results](spt-ne/isolated/prior-matches.csv) cover 18 selected positions in both NED and SIMBAD. The [additional results](spt-ne/isolated/additional-matches.csv) cover explicit open-register coordinates beyond the main positions, with one [NED retry](spt-ne/isolated/ned-result.csv). This totals 54 positions, including related regions and separate members of groups. An association within 1″ is a review flag. Larger offsets can still matter for extended objects or low-resolution catalogs. The table leaves distances blank where no defensible redshift was available.

NED returned 54 checks and SIMBAD returned 25. The other 29 SIMBAD queries failed even after [Strasbourg](spt-ne/isolated/retry-log.csv) and [Harvard](spt-ne/isolated/batch-log.csv) retries. The table marks those unavailable. [Main queries](spt-ne/isolated/prior-log.csv) and [additional queries](spt-ne/isolated/additional-log.csv) record the services and response hashes. Entries with no absolute coordinates, including grouped fields, retain earlier evidence. Catalog absence cannot establish discovery priority. No new submission was made.

[Reproduction and checks](spt-ne/isolated/closeout.py) validate coordinates, distances and evidence tables. Use the project environment in the isolated directory. The source spectra come from the four existing MUSE blocks. The 318 and 186 tests are exploratory reanalyses of the same observations.
