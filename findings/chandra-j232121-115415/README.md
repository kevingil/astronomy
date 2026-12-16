[← Astro index](../../README.md)

# A candidate optical counterpart to Chandra source J232121.35+115414.9

**Eight Chandra visits show an X-ray source at the same sky position.** The first four and last four visits independently place it within 0.2″ of the same faint optical peak in a 2012 CFHT image. We submitted this positional association to Skydex. The object's identity, distance, and variability remain unconfirmed.

[Skydex report](https://skydex.org/chandra-j232121-115415.md) · [Merged submission #1825](https://github.com/macrogrants/skydex/pull/1825) · [Report at merge](https://github.com/macrogrants/skydex/blob/1acb0548ed630f18dca312a2ae7fb4607d75b346/findings/chandra-j232121-115415.md)

## One source or two?

Follow the gold marks from the Great Square of Pegasus to the faint point in the 2012 CFHT image. The animation then overlays the 2024 Chandra observations on the same patch of sky.

![Zoom into Pegasus showing 38 X-ray events in the first four visits and 29 in the last four inside the same gold circle, clustered near a faint optical source](images/pegasus.gif)

Each blue dot marks one recorded X-ray event. The gold circle stays fixed between the two groups of visits. The changing layers compare observations taken at different wavelengths. A chance alignment remains possible.

## Where to look

![First four and last four Chandra visits alongside the 2012 CFHT r-band image](images/events.png)

*Skydex submission figure. Each dot in the first two panels is an X-ray event. The circles mark the same 2″ search aperture. North is up and east is left.*

| Quantity | Value |
| --- | --- |
| Combined X-ray centroid, ICRS | RA 350.338973°, Dec +11.904141° |
| Working designation | J232121.35+115414.9, [peak 8 in the field search](analysis/peaks.csv) |
| Fixed search aperture center | RA 350.338870°, Dec +11.904224° |
| Chandra ACIS-S coverage | 7 August to 5 November 2024, 158.3 ks in 0.5–7 keV |

Chandra was observing the transient AT 2024qfm, 140.6″ away. The host redshift of that transient and the distance of the cluster in the CFHT field give us no distance for peak 8.

## Why the X-ray source looks real

We searched the first four visits on a 1″ grid within 5′ of the pointing target. We kept local maxima with at least 10 events inside 2″ and merged peaks within 5″. We then tested all 32 positions in the last four visits **without moving the apertures**. A 6–15″ annulus around each position supplied the background estimate.

| Visits | Chip | Archive events inside 2″ | Annulus events | Expected background inside 2″ | Events after VFAINT cleaning |
| --- | --- | ---: | ---: | ---: | ---: |
| Aug 7 – Sep 2 | S3 | 38 | 58 | 1.23 | 38 |
| Sep 30 – Nov 5 | S2 | 29 | 42 | 0.89 | 27 |
| **Total** | | **67** | **100** | **2.12** | **65** |

The excess stays at the same sky position as Chandra changes pointing angle and the photons land on different pixels and chips. Both halves contain events above and below 2 keV. These checks make a single faulty pixel or particle burst unlikely.

Reprocessing with CIAO and CALDB 4.19.0 retained **65 events against 1.84 expected background events**. These are the same exposures as the archival sample, so the two totals overlap. See the [observation counts](analysis/observations.csv), [detector checks](analysis/detector.csv), and [cleaned event times](data/events.csv).

## Does the optical source belong to it?

The X-ray centroids from the two halves lie 0.18″ and 0.14″ from the same CFHT *r*-band peak. The combined position is within 0.2″ of a peak in each of *g*, *r*, and *i*. These offsets are smaller than the absolute astrometric uncertainty. A compact source is also visible in the August 2024 VLT images.

![2012 CFHT and 2024 VLT cutouts with the X-ray position and an optical brightness comparison](images/optical.png)

*Crosshairs mark the Chandra centroid. Each optical panel has its own brightness scale. Differences between the CFHT and DECam measurements could reflect calibration or filter differences, so fading remains unconfirmed.*

A chance alignment is possible. In the surrounding field, 0.49% of comparison positions were within 0.5″ of a three-band match. At 2″ that fraction rose to 7.57%. These values describe local sky coverage. They cannot tell us the probability that this particular association is false.

[CFHT measurements](data/cfht.csv) · [Individual exposures](data/epoch.csv) · [VLT beam and night checks](data/fors.csv) · [Optical comparison](data/opt-difference.csv)

## What else can we measure?

### X-ray spectrum and the October dip

![Counts per Chandra visit compared with a steady source, and the grouped spectrum](images/spectrum.png)

A common absorbed power law fitted with a separate detector response for each visit gives a photon index of **1.91** (approximate 90% interval 1.46–2.37) and an observed 0.5–7 keV flux of **8.1 × 10⁻¹⁵ erg cm⁻² s⁻¹**. The [fit](analysis/fit.py) assumes a foreground hydrogen column of 4.7 × 10²⁰ cm⁻² and a common normalization.

On October 22 we counted one event where a steady source model predicted 6.80. We noticed the dip after looking at all eight visits. In [500,000 simulations](data/variability.json) conditioned on the total count, 5.45% produced at least as much variation across the visits by the deviance statistic. The result also depends on the aperture boundary. We cannot establish an eclipse or intrinsic variability.

### Independent X-ray observation

![Einstein Probe FXT field and events inside the 30-arcsecond aperture](images/einstein-probe.png)

On August 4, 2024, the two Einstein Probe FXT modules recorded 6 and 10 events in a 30″ aperture during observation 06800000028. The [combined measurement](data/fxt.csv) gives 16 events against 6.45 expected from the background. Neighboring sources fall inside this larger beam. The excess supports X-ray emission in the area but cannot isolate the optical candidate.

### Pulsation search

![Simulated noise peaks and recovery rates for injected Chandra pulses](images/timing.png)

We searched periods from 6.4 to 4,000 seconds. The strongest peak was at 6.8872 seconds. In [271 of 512 noise simulations](data/null.csv), the highest peak was at least as strong. There is no significant pulsation. [Injected signals](data/injection.csv) show how easily broad pulses can be missed, and faster periods were outside the search.

### Infrared and radio

![UKIDSS Y, J, H and K images with the X-ray position marked in cyan](images/ukidss.png)

At the Chandra position, [UKIDSS measurements](data/ukidss.csv) give 10.55 ± 4.78 µJy in H and 4.79 ± 4.30 µJy in K. The uncertainties are local field scatter. Neither band gives a secure detection. Nearby objects complicate the WISE measurements, and we found no secure radio counterpart.

## What remains open

A distant active galactic nucleus could explain the faint optical emission and X-ray spectrum. A Galactic accreting compact binary could also fit. We have no secure redshift, parallax, or resolved host. A deep optical spectrum centered on the candidate could distinguish these possibilities and test for multiple lines at a common redshift.

We found no earlier identification of this association in the [catalog searches](analysis/queries.json) and literature checks documented in the [submission](https://github.com/macrogrants/skydex/pull/1825). Different source names and gaps in coverage leave discovery priority open.

## Reproduce the submitted checks

From the Astro repository root, use Python 3.12 and a fresh working directory. The archive downloads require internet access.

```bash
project="$PWD/findings/chandra-j232121-115415"
code="$project/analysis"
python3.12 -m venv "$project/.venv"
source "$project/.venv/bin/activate"
python -m pip install -r "$project/requirements.txt"
mkdir -p xrayhunt_runs
cd "$(mktemp -d xrayhunt_runs/j232121.XXXXXX)"

python "$code/verify.py"
python "$code/visit_test.py" "$code/visits.csv" --draws 500000 --seed 20241022 > variability.json
python "$code/fxt.py"
```

- [verify.py](analysis/verify.py) checks [eight Chandra files](analysis/manifest.txt) and [three CFHT cutouts](analysis/images.json), compares both count tables, and rebuilds `chandra-j232121-verify/events.png`.
- [visit_test.py](analysis/visit_test.py) uses the [cleaned counts and response weights](analysis/visits.csv). Compare `p_any_change` with [the saved result](data/variability.json).
- [fxt.py](analysis/fxt.py) checks the [ESA inputs](analysis/fxt-files.json) and writes `photometry.csv`. Compare the J232121 row with mode `main` and module `ab` to [the saved table](data/fxt.csv).

The [analysis folder](analysis/) contains the Skydex scripts and reference tables. The [full reproduction notes](https://github.com/macrogrants/skydex/blob/1acb0548ed630f18dca312a2ae7fb4607d75b346/findings/chandra-j232121-115415.md#reproduce) cover the separate CIAO reduction and catalog checks. Use the local `code` path above for this repository. The five additional figures and [supporting tables](data/) document follow-up work. The three commands above regenerate only the submission figure, core count tables, variability test, and FXT measurements.

**Data credits** — NASA/CXC and the Chandra observing team, CFHT/MegaPipe and CADC, ESO VLT/FORS2 (113.26BF.002), Einstein Probe (CAS, ESA, and MPE) and the ESA archive, UKIDSS/WFCAM, and the DESI Legacy Imaging Surveys.

**Animation credits** — The wide view uses the Digitized Sky Survey 2 (STScI) via CDS Aladin HiPS and Pegasus line coordinates from Olaf Frohn’s [D3-Celestial](https://github.com/ofrohn/d3-celestial). The optical image is smoothed and contrast stretched for display. The blue dots show event positions, with size and glow added for visibility.
