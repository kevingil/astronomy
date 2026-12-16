# SW core · possible inner image pair at z ≈ 0.922

**An additional lensed source is plausible and unconfirmed.** The opposing [O II] peaks and the signs of their local velocity gradients support a parity reversal. A circular isothermal lens fails. A shallower profile can reproduce the radii, but its brightness and velocity predictions are imperfect. One distorted galaxy or two nearby galaxies with similar redshifts remain viable.

![Doublet amplitude, velocity and predicted radial correspondence](diagnostic.png)

The cross marks the brightest cluster galaxy (BCG). Dashed circles mark the toy model's critical radii. Cyan × marks its central image prediction. The last panel compares observed velocities at B and at the positions predicted for A. The vertical line marks the limit beyond which this model predicts just one image. All constraints below are exploratory, chosen after inspecting this field.

## Geometry and falsifiable predictions

* Use BCG coordinates (62.7956728°, −48.32760431°). A and B in [peaks.csv](peaks.csv) are 1.477″ southeast and 4.892″ northwest. Their directions differ from exact opposition by 4.72°. Projecting B through the center misses A by 0.122″, comparable to the 0.2″ sampling and median registration residual of 0.087″. The two peaks differ by 10 km/s in a 5 km/s grid. These are sampled locations, without subpixel uncertainties.
* The [Euclid study](https://arxiv.org/abs/2611.15891) gives lens redshift 0.424, arc redshift 1.771 and a rough 7.5″ Einstein scale. Planck18 gives a lensing efficiency ratio of 0.717 between z = 0.92185 and 1.771. A singular isothermal sphere would therefore have an inner Einstein radius of 5.38″. A and B require 3.18″. A alone predicts a counterimage at 9.27″, where [the maximum within 0.5″](counter.csv) has fitted amplitude 3.29, below the adopted mask threshold of 10.
* For projected density proportional to R⁻ᵗ, set the signed radial source position to g(r) = r − 0.717 × 7.5ᵗ × r¹⁻ᵗ with angular distances in arcseconds. Solving g(A) = −g(B) gives t = 0.435, Einstein radius 3.49″ and radial critical radius 0.94″. The remaining root predicts a third image 0.52″ southeast of the BCG. Emission is present there at +15 km/s, blended with A. No distinct third peak is established. Changing the outer scale to 6.5″ or 8.5″ gives t from 0.52 to 0.38. [Geometry](geometry.csv) also tests the published center. These trials illustrate sensitivity. The slope is constructed from the two radii, so agreement is guaranteed.
* The reference profile gives multiple imaging only for B radii below 5.00″. Much of B's red wing lies farther out, explaining why a red counterpart need not appear. Of 72 bright polar samples around B, 40 predict a second image and 22 pass the same brightness threshold at its location. Their median absolute velocity difference is 10 km/s. The missing 18 predictions, especially at smaller B radii, challenge the circular mapping. [Threshold variations](sensitivity.csv) change the matched counts substantially. The samples in [pairing.csv](pairing.csv) are spatially correlated, selected on amplitude and unsuitable for an independent significance estimate.

## Parity and alternatives

Local amplitude-weighted velocity planes use common radial and tangential axes aligned to B. In 1″ apertures the A/B gradients are +14.7/+97.9 radial and −9.1/+11.8 tangential in km/s per arcsecond. The expected signs recur for both exposure halves and 0.6″ apertures. At 1.5″ the inner tangential gradient nearly vanishes. The [local lens Jacobian](parity.csv) predicts A/B ratios of +0.35 and −3.31 for identical source gradients. The measurements give +0.15 and −0.77. Finite apertures, seeing and a noncircular lens could affect both ratios.

A connected blue emission region could trace structure within a single galaxy. A pair of interacting systems could share systemic velocity without duplicating their internal structure. No likelihood comparison separates these explanations. A stronger test would constrain the cluster, BCG, member galaxies and shear with the published arc and other imaging, then predict held-out resolved line structure with matched spatial and spectral response. Require agreement in morphology and counterimages as well as velocity before claiming a second source plane.

## Reproduction

Use Python with NumPy, SciPy, Astropy, requests and Matplotlib. From this directory, run `python test.py` for offline checks. For raw replay, obtain the four [7050 blocks](../muse/core-inputs.csv) with the sibling downloader, retaining the recorded [registration](../muse/core-offsets.csv).

```bash
(cd ../muse && python -c 'import get; get.cache.mkdir(parents=True, exist_ok=True); [get.item(("core", j, 7050)) for j in range(4)]')
python model.py
python test.py
```

The fit subtracts a local linear continuum at offsets 11–31 Å from 7163.6 Å. It fits both [O II] components together within 10 Å of that center, using a common velocity relative to z = 0.92185, air wavelengths, fixed Gaussian σ = 1.5 Å and red/blue ratio 0.55–1.5. The amplitude is the sum of fitted peak heights in cube units. The threshold is a display and sampling cut. Exposure halves and widths 1.25 and 1.8 Å test sensitivity. No noise weighting, seeing deconvolution, mass posterior or absolute magnification measurement is implied.
