# A single line southwest of J0100+2802

[Position and test](single.md) · [Seven measurements](fixed.csv) · [Profile models](models.csv) · [Companion tests](predictions.csv) · [Webb grism test](grism-test.csv)

**The 7421 Å feature repeats. Its identification, distance, stellar shape and novelty are open.** Look at 15.02924347°, +28.05763985° ICRS. These are grid coordinates. The scatter in individual gas centers is much larger than the printed precision. No additional emission line was confirmed.

The [seven MUSE blocks](muse.csv) contain 28 separate exposures on five UTC dates, disjoint from the [northern J0100 sample](../north-muse.csv). Neither the [initial search](protocol.md) nor the [higher-redshift search](../../../blue/protocol.md) yielded a qualifying multi-line trial. The strongest positive discovery channel lay near the edge of the grid, 10.8″ west and 10.4″ north. We selected it separately and obtained [wider native cutouts](native.csv) around it. All four later blocks had the predicted sign, with scores from 7.99 to 12.81. The combined later score was 22.79 before extra stack normalization. These scores have no calibrated global probability.

![Oxygen doublet and asymmetric profile comparison](line.png)

The early and late native maps integrate within 3.25 Å of the fixed channel. Cyan circles show the spectral aperture. Green crosses identify the comparison aperture near Webb F356W entry 2486, 1.12″ away. The comparison spectra show no similar peak. Horizontal coordinates in the right panels are observed air wavelengths. The line profiles use local sky subtraction in native instrument units.

In a two-sided Gaussian fit the peak falls at 7419.55 and 7419.41 Å. The red side is about three times wider than the blue. The constrained [O II] doublet fits hit their minimum red/blue ratio of 0.30. The asymmetric fits have smaller unweighted squared residuals. This favors further testing of Lyα near z ≈ 5.105. The resonant peak could be offset from the systemic velocity. The companion checks for [O II], [O III], Hα and Lyα are exploratory, with no strong supporting pair. Missing or severely masked pixels carry no positive evidence.

## Direct light

![Three NIRCam bands with source positions](scene.png)

The cyan crosses mark [NIRCam catalog positions](catalog.csv). The orange circle is the grid trial. The nearest [Hubble catalog](optical.csv) position is 1.65″ away. A small feature near the line and another just north of it are visible against the neighboring galaxy. Catalog separation alone cannot distinguish knots, neighbors and projections.

![Six HST images and three JWST bands](bands.png)

[Local registration](bands.csv) used the surrounding field, excluding the central 0.6″. At 0.055″ south of the trial, the Webb 0.11″ aperture contrasts are 2.54, 3.95 and 2.97 robust scatters. Of 252 other apertures, 14, 17 and 20 respectively have equal or greater contrast. Hubble gives no consistent positive signal. The controls include other objects and the filters share the same sky. No stellar profile is securely resolved. This check does not establish a Lyman break.

## Independent instrument test

![Grism predictions in two groups and the full stack](grism.png)

A targeted [grism search](wfss.md) used [48 detector strips](frames.csv) from the public [program 1243 products](grism.csv). The horizontal bars, drawn three pixels above the trace, mark the tested wavelength intervals. Red is positive. No common velocity and cross-trace position reached the criterion. Even the best second-highest response in the combined scan was only 0.75 local scatters. The expected oxygen doublet near 3.03 and 3.06 µm and Hα near 4.01 µm lie near the edges of F356W. Detector coverage is not a sensitivity guarantee. This test cannot rule out faint emission.

The trace calculation reads the first-order polynomial arrays embedded in the background-subtracted file. Reproduction uses the original broad byte ranges, then the corrected ASDF polynomial axis order. A [calibrated slit](compare.csv) gives an absolute wavelength difference below 0.00033 µm over the checked portion. Slitless overlap, positional uncertainty and omitted pipeline quality weights limit this analysis.

The [NED and SIMBAD searches](prior.csv) found no obvious entry at the line center. [Literature](papers.csv) and [additional checks](more-papers.csv) are incomplete. The [VizieR request](ancillary.csv) failed, as did OpenAlex and arXiv API requests. A public single-line detection does not establish priority.

## Replay

Use `python check.py` offline. From here, in a fresh scratch checkout using the parent metadata, run the following. To regenerate the lists, set aside both SHA manifests first. For archived lists skip the two early commands and verify both manifests before validation. The input caches are separate from Git.

```sh
python prepare.py
python gather.py
python stream.py
python screen.py early
python screen.py late
python blue.py early
python blue.py late
python single.py
python profiles.py
python scene.py
python optical.py
python bands.py
python literature.py
python ancillary.py
python grism.py
python footprint.py
python trace.py
python frames.py
python compare.py
python wfss.py
python check.py
```
