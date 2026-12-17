# Which spot matches the glow?

Imagine looking at two windows with a heat camera. From a distance you see one blurry patch of warmth. How do you tell which window is warmer? Line up the heat image with a sharp photo of the windows and see where the warmest part lands.

We had a similar puzzle in a small patch of sky called SPT J0411. The Euclid space telescope photographed **two spots of light**. A second instrument, MUSE, separated the incoming light into colors. That let us pick out the glow of oxygen and hydrogen gas. In the resulting maps we saw **one broad patch of glowing gas**. How could we tell which spot it went with?

[Watch the 78-second video](video/horologium.mp4) · [Share the three-panel image](images/horologium.png) · [Download the looping GIF](images/horologium.gif)

![Two windows seen with a heat camera illustrate how combining two views helps locate a glow. In the sky, the blue gas map lines up best with the fainter spot in Euclid’s photo.](images/horologium.gif)

## Why does it matter?

A photo shows where something appears in the sky. Two things can sit side by side in the picture even if one is far behind the other. The gas gives us an extra clue. From the pattern of colors it emits, we estimate that **its light traveled for about 3.7 billion years**. If we can establish which object contains the gas, we can use that clue to estimate how far away the object is.

## What did we find?

We used other objects in the area as landmarks to line up the two views. Then we tried placing the center of the glow at each of the two spots in turn. **The fainter spot, at upper right, gave the better fit.** We checked five features of the gas light in each of four observations. All 20 comparisons favored the same position. They share calibration, so the count shows consistency and doesn't give the odds that we're right.

Euclid had already recorded both spots. We still don't know what either spot is or how far away it is. Both could contribute to the glow, or the gas could extend across the area. A useful next observation would separate the starlight from each spot so we could check whether either matches the gas.

## How to read the animation

The pattern of wavelengths in the gas light is stretched by about 32% (redshift 0.32046). Using [Astropy's Planck18 model](https://docs.astropy.org/en/stable/api/astropy.cosmology.realizations.Planck18.html), `Planck18.lookback_time(0.32046)` gives 3.72 billion years. That's an estimate of the light's travel time. It doesn't establish a distance for either spot.

The windows and heat camera are an illustration. The sky sequence uses telescope data. The close-ups switch between observations of the same sky area. Blue highlights the gas in the oxygen and hydrogen maps. Each layer averages four observations and uses its own brightness scale. The last frame overlays oxygen on visible light. The changes between layers don't show the gas moving.

The sky view uses the Digitized Sky Survey (DSS2 Red, STScI via CDS) with enhanced stars and constellation lines from [D3-Celestial](https://github.com/ofrohn/d3-celestial). The close-ups use ESA Euclid VIS [imaging](../../research/spt-ne/imaging.csv), Euclid Q1 positions and [VLT/MUSE measurements](skydex/findings/code/spt0411-euclid-pair/measurements.csv) from ESO programme 116.28YT.001.

## Measurement and review

[Read the proposed report](skydex/findings/spt0411-euclid-pair.md) · [Reproduce the analysis](skydex/findings/code/spt0411-euclid-pair/) · [Research decisions](../../research/assessment/)

**Prepared for human review. No PR opened.** One observation about a known pair, with no claim of a new galaxy, unique host, lensing or priority. The target is research peak 242. The brighter peak is a comparison position.

![Gas map and twenty comparisons of residuals for two fixed optical positions](skydex/findings/assets/spt0411-euclid-pair/comparison.webp)

The earlier fits to the optical image gave a separation of 0.804″. This analysis instead fixes both centers to the [existing Euclid Q1 frame catalog](../../research/spt-ne/perimeter/priority/field/epochs/), which gives 0.777″. The prior search position, fitted light peak and frame coordinates refer to the same investigation.

The [earlier spatial fits](../../research/spt-ne/perimeter/priority/) use the same MUSE exposures. They provide a sensitivity check only. The active report excludes other northeast features and does not rely on the velocity comparison at 226.
