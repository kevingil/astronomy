# Roman observations of the open fields

17 December 2026 · [Image comparison](cosmos.jpg) · [Coverage](coverage.csv) · [Measurements](measurements.csv) · [Project register](../../REGISTER.md)

**Three positions have usable Roman imaging. No separate new object or distance is established.** The Wide Field Instrument recorded the COSMOS field on 24 October and 12 November 2026 in F062 and F158. The combined images below use 16 distinct calibrated detector products from program 1049. Some overlap multiple positions. The circles show where MUSE or earlier observations place the emission.

![Roman WFI images at the three covered locations](cosmos.jpg)

| Position | F062 contrast | F158 contrast | Interpretation |
|---|---:|---:|---|
| E0489–5100 | 0.39 | −1.75 | Neither band gives a convincing counterpart. |
| E0525–5274 (B) | 1.64 | 1.13 | The optical excess in October disappears in November. The infrared measurement changes sign in the opposite direction. |
| COSMOS-Web 676074 outskirts | 1.63 | 2.99 | Extended light from the known galaxy reaches the position. Five of 40 local comparison apertures are at least as bright in F158. There is no clear second core. |

Contrasts express the difference from the median of nearby apertures in units of 1.4826 times their median absolute deviation. They are descriptive. Correlated pixels, overlapping sky annuli, source crowding and variable masks preclude interpreting them as formal detection significances. These measurements give no calibrated completeness limit. A faint counterpart remains possible. Additional spectroscopy is needed to distinguish the line identifications for E0489 and E0525.

## What is public

[NASA](https://science.nasa.gov/mission/roman-space-telescope/) released seven first images. [MAST](https://archive.stsci.edu/missions-and-data/roman) gives the launch as 30 August 2026 and states that cloud-hosted data are public without an exclusive period. The [service log](../../act-dr11/wide/identity/roman-log.csv) includes two failed secondary site requests. An independent [file test](sample.csv) read an ASDF header from a public F062 exposure released on 12 October. The [original program 1062 search](../../deblend/segments/roman-summary.csv) checked 3,870 observation records for SPT 242. It found no overlap.

## Coverage and validation

The [query log](cones.csv) records 32 sky searches across all indexed Roman programs, including one positive control. Of 59 other test positions, 45 came from 44 open register rows with explicit coordinate pairs. Three additional checks covered SPT 242, ACT 200 and the refined ACT 192 position. [Eleven more](extra.csv) cover GS347 and FCC 224 peaks and three field centers. Some positions refer to the same source. This inventory does not include every component in grouped rows. DESI pair 12, the two Swift rows and the MACS J0417/J1423 group lacked coordinates in the register and were omitted. The control returned 107 records. No indexed Roman footprints intersected the SPT or ACT search cones. This is a snapshot of the archive.

The [footprint checks](coverage.py) project polygon vertices onto each target's tangent plane. Archive counts include dark exposures and derived mosaics. [Product selection](images.csv) excludes dark exposures. Four coadds geometrically covered the REBELS northern peak, but all four 53 × 53 cutouts lacked usable weighted pixels. This is missing coverage. The three remaining positions use individual exposures, excluding overlapping coadds.

[Extraction](pixels.py) reads indexed ASDF byte ranges, checks compressed block checksums and uses each product's GWCS with a round-trip tolerance of 0.01″. It excludes pixels with either low-order quality bit set in individual exposures and nonpositive weights in coadds. The astrometry uses the archive solution without additional local alignment. [Measurements](measure.py) use bilinear resampling at 0.05″, a fixed 0.20″ radius aperture and a median sky annulus of 0.40–0.65″. Each date and band uses the median across available measurements at each position. Forty controls sample a grid with 0.45″ spacing. [Individual results](individual.csv) include block hashes and blank contrasts for missing coverage. A separate [exploratory search](offset.csv) near E0525 found no repeatable infrared signal at the optical maximum. Display panels subtract each exposure's sky level before taking the median, require a majority of exposures and smooth only for display.

## Reproduction

In this directory run python check.py to recompute the tables from the saved cutouts. Run python display.py to render the figure. For a fresh archive snapshot use a separate output copy without previous cone logs, coverage or cutouts. Run query.py, access.py, coverage.py, archive.py and pixels.py in sequence. The download used ASDF 6.0.0, GWCS 1.0.4, asdf-astropy and LZ4 alongside the project environment. Run measure.py and offset.py for the two analyses. Live archive totals can change.
