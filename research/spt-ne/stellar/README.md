# SPT northeast stellar absorption pilot

**No secure new stellar system.** One of the optical peaks passed the positive calcium screen, but the inferred z = 0.3834 fails the spatial check.

[Protocol](protocol.md) · [Predictions](trials.csv) · [Results](results.csv) · [Background checks](local.csv)

The 98 starting positions are optical residuals in Euclid VIS from the [earlier search](../optical.csv). The 0.75″ clearance applied only to the catalog subset in that search and DR11. The four public MUSE blocks have already been used in other tests. This exploration saved the signed hypotheses and code hashes before evaluating the last night at those redshifts. It has no new observing nights.

| Selection | Positions | Positive trials | Repeated | Reversed trials | Repeated |
|---|---:|---:|---:|---:|---:|
| VIS residuals | 98 | 8 | 1 | 11 | 5 |
| Bright DR11 galaxies | 12 | 11 | 11 | 10 | 7 |

Of 98 optical peaks, 91 have finite extractions over 90% of the wavelength grid in every block. Six fail that coverage check throughout and one fails it in one block. The 12 controls have full coverage by this criterion. Many reversed patterns repeat in bright galaxies. Line wings, emission features and the continuum filter can mimic a different redshift. These counts measure repeatability, with no direct inference about redshift accuracy.

![Peak 83 and its neighbor in direct light and absorption maps](local.png)

**Peak 83** is the green circle at 62.813372°, −48.310519°. The cross marks DR11 0626m482-10757, 1.10″ away. In red the continuum is brighter than the line channel. Blue indicates excess flux at the predicted line. The three images use separate stretches. The strongest apparent K and H deficits lie near the bright galaxy. The proposed Hδ channel has a strong excess at the neighboring center. A 0.62″ aperture with the original sky annulus makes that channel appear in absorption at peak 83. Subtracting a reflected aperture on the other side of the galaxy reverses its sign in all four blocks and leaves a negative continuum. Restricting the background to the portion away from the neighbor also weakens the putative Hδ. Neither subtraction establishes that the peaks are distinct. The proposed line labels are hypotheses only.

This local peak number differs from the earlier emission trial numbers. Run extract.py, filtering.py, coverage.py, local.py and inspect83.py with the cached northeast cubes. Warnings about empty channels are expected in the masks. Run check.py offline.
