# Point-source photometry with local controls

Use this method for a small, approximately uniform image with a stable, well-sampled point-spread function (PSF). For mosaics with different depths, use each coverage zone separately. Extended sources need a suitable morphology model. Crowded sources need a simultaneous fit before assigning flux.

## Inputs and example

Supply a two-dimensional array with unusable pixels set to NaN. Convert all sky positions through the image WCS to zero-based (x, y) coordinates, for example with Astropy's `world_to_pixel`. Check the measured positions of field stars against catalog predictions before applying an image-wide adjustment. Use isolated unsaturated stars with clean quality flags and reliable reference fluxes. Collapse repeat entries within overlapping footprints. Convert magnitudes using the band-specific offset if needed, then use `flux_uJy = 3631e6 * 10**(-0.4 * mag_AB)`.

With scripts on the Python path, use the following calls. scripts/check.py supplies a complete synthetic example.

```python
from forced import template, measure

psf, stars, geometry = template(image, star_xy, star_uJy, radius=6)
out = measure(image, [target_xy], control_xy, psf, stars)
print(geometry, out["flux"], out["scatter"], out["n_ge"], sum(out["valid"]))
```

* Choose a radius in pixels with room for the stellar wings and a sky border. The implementation requires five clean complete stars and 50 valid controls as basic numerical checks. Inspect the PSF and use larger samples for tail estimates. A large centroid shift or width should prompt a registration or sampling review. Geometry contains the fitted x and y shifts and approximate Gaussian FWHM in pixels.
* Use nonoverlapping control stamps matched in depth and sampling phase where possible. Include unrelated sky sources to measure confusion. Sample the same sky positions in every band, retaining the common valid set. State how controls are selected. Estimates from overlapping or spatially correlated samples are descriptive.
* The template is a median of sky-subtracted aligned stellar profiles per input flux unit. A linear fit estimates the PSF amplitude and a constant sky. The code subtracts the median control amplitude. Scatter is 1.4826 times the median absolute deviation. Report the empirical count of controls at least as bright. The signal-to-scatter ratio alone does not establish a Gaussian probability.
* Ratios are the fitted fractions recovered when each reference star is held out. Recovery is the fraction of control-stamp trials where adding a held-out template at five times the measured scatter exceeds three times the corresponding control scatter. This checks the estimator on real cutouts. It omits registration errors, source photon noise and the survey extraction pipeline. For completeness estimates inject over a flux grid into native frames and replay the selection.
* For multiple bands compare the largest target ratio with the largest ratio at each control. If combining fluxes, state the spectral assumption and recompute scatter on combined controls. Never count the individual bands and their stack as separate discoveries.
* Fit neighboring fluxes together, including alternatives at catalog positions. Inspect signed amplitudes and covariance as the priors change. A second position optimized on the same pixels is a sensitivity test. Repeat on independent observations before reporting a second object. Do not assign a color while the deblending is unstable.

Useful references include [Astropy WCS](https://docs.astropy.org/en/stable/wcs/), [UKIDSS photometric system](https://arxiv.org/abs/astro-ph/0601592), [IRSA](https://irsa.ipac.caltech.edu/) and [MAST](https://mast.stsci.edu/).
