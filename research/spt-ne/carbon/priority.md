# Prior identification of the arc region

**Exclude trial 95 from a new-object claim.** Both the gas position and the northwestern optical light overlap an earlier Euclid strong-lensing selection. The line redshift may still be useful. The figure does not resolve whether every subcomponent was recognized or has its own published spectroscopy.

[Euclid Collaboration, Bergamini et al., Q1 XXXIII, Figure 8a, page 10](https://arxiv.org/pdf/2503.15330#page=10) shows ACT-CLJ0411.2−4819 under its ACT name. The zoom shows a heat map made from the inspectors’ rectangles. The authors discuss radial and tangential arcs in this system. This is separate from the later z ≈ 1.771 measurement at another position.

To compare the figure and the data, [render page 10](figure8.py) at 1380 pixels across using the SHA-256 in the [paper list](lens-papers.csv). Use the first 1050 rows. Image indices start at zero in the upper left. [Fit an affine transformation](figure_alignment.py) between the local Q1 optical mosaic and compact peaks in panel a. Broad shading is suppressed before locating the peaks. Exclude positions within 3″ of the target. Match iteratively with decreasing distance tolerances. The final [25 distinct reference matches](figure-matches.csv) have median residual 1.13 rendered pixels, about 0.084″ at 13.55 pixels per arcsecond. This is an internal residual, independent of the precision of the inspection rectangles.

| [Projected location](figure-targets.csv) | Horizontal pixel | Vertical pixel |
|---|---:|---:|
| Trial 95 emission peak | 867.8 | 598.4 |
| Approximate bright neighbor | 869.8 | 603.1 |
| Position 2″ northwest | 887.0 | 579.2 |
| Position 2.6″ northwest | 892.7 | 573.4 |

The first three positions are in the small green inspection region around the narrow diagonal feature in the lower left of panel a. The last is near its edge. The region contains multiple optical peaks. Color is a qualitative indicator of where inspectors drew boxes. It does not give an object identifier, an exact boundary, a redshift or proof of gravitational lensing. This is direct evidence of prior recognition at the feature level. The lack of a separate Euclid catalog centroid cannot establish priority.
