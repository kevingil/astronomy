# Background emitters toward FCC 224

[Protocol](protocol.md) · [Signed trials](trials.csv) · [Later observations](tests.csv) · [Line measurements](refined.csv)

The ESO target LEDA 74840 is FCC 224 in the Hubble headers. **Five positive and one negative prediction repeated.** All five positive positions have close Hubble catalog entries. The gas redshifts below are unrelated to the nearby foreground galaxy's distance.

![Hubble cutouts at the repeated positive positions](repeat.png)

Each panel is 4″ across. West is right and north is up. Red and blue show HST WFC3/UVIS F814W and F475X respectively. Orange circles mark MUSE trial positions and cyan crosses mark combined-filter catalog entries. The [full sample](catalog.csv) used to compute separations includes per-filter catalogs, which include additional detections and repetitions.

| Trial | Median [O III] 5007 gas redshift | Median fitted center distance to nearest HST entry |
|---|---:|---:|
| 0 | 0.81048 | 0.083″ |
| 1 | 0.81018 | 0.125″ |
| 2 | 0.85188 | 0.157″ |
| 4 | 0.35205 | 0.134″ |
| 6 | 0.81331 | 0.167″ |

Trials 0 and 1 trace one extended system. The trial 1 north coordinate hits the −0.65″ centroid bound, toward trial 0. Trial 6 lies about 14″ away. Its velocity separation from trial 0 is about 470 km/s if interpreted as local motion. Trial 7 near z = 0.8132 missed the fixed third-line cut with a score of 1.72. Neither a bound group nor a new galaxy follows from these measurements. The tabulated digits identify the fits. They exceed absolute calibration precision.

The [pilot bibliography](papers.csv) and [queries](prior.csv) did not establish earlier spectroscopy of this association. NED returned three entries in the search region, including the foreground system and two infrared sources. SIMBAD returned one entry. Neither search establishes priority. A firm group interpretation would require distinct secure members and a comparison against the expected number of projections.

## Data and replay

There are [52 unique exposures](muse.csv) in 13 blocks. Four blocks on separate dates define the [discovery sample](discover.csv), three more the [validation sample](validate.csv). The six remaining blocks were sampled only for central coverage and provenance. The [HST data](hubble.csv) use [program 17149 products](products.csv). Spatial registration maximizes correlation with a smoothed F814W image over a grid of small shifts, followed by continuous optimization. The [early](early-offsets.csv) and [late](late-offsets.csv) shifts are in 0.2″ MUSE pixels. The catalog entries can be fragments of one extended source.

![High-pass filtered F814W image with catalog markers](field.png)

Use Python and dependencies from [GS347](../../../gs347/). From this folder in a scratch checkout run the following commands. The existing manifest verifies the original analysis. To repeat discovery from scratch, keep that manifest separately and use `python screen.py early` before validating. The historical run used automate.py to start each stage once the corresponding downloads finished.

```sh
python check.py
python inventory_leda.py
python acquire.py
python hubble.py
python align.py
sha256sum -c freeze.sha256
python screen.py late
python refine.py
python display.py
python literature.py
```

The initial native follow-up excluded the last 30 Å of the nominal grid. The revised check includes the measured padding of the cutouts, retaining trial 2's predicted 9273 Å line. This change affected only exploratory fitting.
