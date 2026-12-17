# Exploratory dither split

The initial selection overestimated coverage beyond the direct detector. Require both the direct position on the 2048-pixel square and the three projected lines inside the 35-pixel margin. Pool both pointings by dispersion axis. Use exposures 1 and 3 per visit as seeds and 2 and 4 as tests. These groups reuse the initial search data. No inference of fresh independence from the initial trial.

Scan the same signed R peaks and wavelength grid. Require two samples per axis per half, with median strong contrast at least 3.5 in both discovery axes and weak contrast at least 1 in both and 1.8 in one. Keep the best score per 0.25 arcseconds and 5 nm. Check the other exposures at exactly those coordinates for strong at least 3 and weak at least 1 in each axis and 1.8 in one. Report Hβ. Retain the matching negative tests. Source priority uses both 7336 F200W catalogs, followed by sky databases near surviving offsets.
