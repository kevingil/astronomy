# SPT J0411 · ultraviolet line test

**No new source passed.** One positive pattern repeated in the northeast. Its putative Lyα line is better explained by [Ne V] in the already studied z ≈ 0.431 emission complex. A second neon line outside the original search interval supports this identification.

| Field | Positive trials | Positive repeats | Negative trials | Negative repeats |
|---|---:|---:|---:|---:|
| [Northeast](results.csv) | 12 | 1 | 41 | 14 |
| [Adjacent](../../spt-core/uv/results.csv) | 9 | 0 | 24 | 2 |

The [protocol](protocol.md) reuses the original observations, with both signs tested for Lyα plus two ultraviolet groups. The adjacent field used its [own registration](../../spt-core/uv/protocol.md). Repeated negative scores, often near bright lines, show why these screens cannot establish a discovery. The [northeast](associations.csv) and [adjacent](../../spt-core/uv/associations.csv) associations give the closest template wavelength of a nearby positive optical repeat when available. They are not identifications.

## Trial 3 · resolving the apparent z ≈ 3.027 pattern

The grid position at 62.813757°, −48.310523° lies 0.185″ from a catalog center, inside the previously examined central region. We extracted the [original spectra](alternative.csv) with a 0.62″ aperture and a local background annulus. For this position, ten trial optical transitions were fitted in four MUSE blocks. The three ultraviolet assignments had relied on 4901.25, 6707.5 and 6242.5 Å. All lie near emission associated with a much closer system.

| Candidate lower-redshift transition | Median fitted air wavelength | Approximate z |
|---|---:|---:|
| [Ne V] 3346 | 4786.66 Å | 0.4306 |
| [Ne V] 3426 | 4901.52 Å | 0.4307 |
| [O III] 4363 | 6243.84 Å | 0.4310 |
| He II 4686 | 6704.94 Å | 0.4309 |
| Hβ | 6958.14 Å | 0.4313 |
| [O III] 5007 | 7164.84 Å | 0.4310 |

The weaker neon line is in the padding of the first spectrum tile, below the 4800 Å search limit. Its short blue sideband requires caution. The auroral [O III] component is weak. Line shapes and internal velocities limit precision. These follow-up fits are exploratory.

![Early and late line maps centered on trial 3](neon.png)

Each panel is 8″ across, north up, west to the right. Cyan circles mark the extraction aperture. The [centroid fits](neon.csv) for the weaker neon line, Hβ and [O III] 5007 are all within 0.13″ of [Ne V] 3426 in each block. The repeated extended light to the south is most apparent in oxygen and hydrogen. These measurements do not identify a separate galaxy or determine the source of ionization.

## Other apparent offsets

![Euclid VIS and the predicted lines of four northeast trials](offsets.png)

The four positive northeast predictions beyond 0.5″ from the combined catalog failed the three-line replication rule. The left column shows the VIS image. The other panels show offsets in Å from the predicted wavelengths, with aperture spectra scaled to local scatter. Teal shows the first two blocks and orange the last two. The strongest structures in the first panel for trial 32 are blueward of its prediction, near the bright night-sky line at 5577 Å.

Run `python review.py` offline. To reproduce in a scratch copy run `python scan.py` in each field's UV directory with the original MUSE tiles and DR11 catalog in cache. Then run `python review.py --write`, `python display.py`, `python alternative.py` and `python neon.py` here. The grid calculations remain in memory. The two discovery manifests and both science hash lists can be checked without the cache.
