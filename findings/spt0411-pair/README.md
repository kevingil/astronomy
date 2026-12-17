# Which spot sent the light?

Light from glowing gas in the direction of SPT J0411 took about **3.7 billion years** to reach Earth. Euclid shows two spots of light almost on top of each other. One could be much farther away than the other. If we picked the brighter spot by eye, we could give it the wrong distance.

[Watch the 46-second video](video/horologium.mp4) · [Share the side-by-side image](images/horologium.png) · [Download the looping GIF](images/horologium.gif)

![Zoom from Horologium to two spots in Euclid. The blue oxygen and hydrogen maps peak near the fainter spot on the upper right.](images/horologium.gif)

**The fainter spot is the better match.** We mapped five features of the light from oxygen and hydrogen in each of four observations. In all 20 maps, a model centered on the fainter spot fit better than the same model centered on the brighter one. The maps share calibration, so the count tells us how consistently we got the same answer. It doesn't give the odds that we're right.

**What remains open?** Euclid had already recorded both spots. We haven't established what either one is, or whether the gas belongs to just one of them. Gas spread across the area could also produce the glow. Measuring the starlight from each spot separately would let us compare their distances with the gas estimate.

## How to read the animation

The pattern of wavelengths in the gas light is stretched by about 32% (redshift 0.32046). Using [Astropy's Planck18 model](https://docs.astropy.org/en/stable/api/astropy.cosmology.realizations.Planck18.html), `Planck18.lookback_time(0.32046)` gives 3.72 billion years. That's an estimate of the light's travel time. It doesn't establish a distance for either spot.

The diagram shows five wavelengths at rest and at the measured redshift. The close-ups switch between observations of the same sky area. Blue highlights the gas in the oxygen and hydrogen maps. Each layer averages four observations and uses its own brightness scale. The last frame overlays oxygen on visible light. The changes between layers don't show the gas moving.

The sky view uses the Digitized Sky Survey (DSS2 Red, STScI via CDS) with enhanced stars and constellation lines from [D3-Celestial](https://github.com/ofrohn/d3-celestial). The close-ups use ESA Euclid VIS [imaging](../../research/spt-ne/imaging.csv), Euclid Q1 positions and [VLT/MUSE measurements](skydex/findings/code/spt0411-euclid-pair/measurements.csv) from ESO programme 116.28YT.001.

## Measurement and review

[Read the proposed report](skydex/findings/spt0411-euclid-pair.md) · [Reproduce the analysis](skydex/findings/code/spt0411-euclid-pair/) · [Research decisions](../../research/assessment/)

**Prepared for human review. No PR opened.** One observation about a known pair, with no claim of a new galaxy, unique host, lensing or priority. The target is research peak 242. The brighter peak is a comparison position.

![Gas map and twenty comparisons of residuals for two fixed optical positions](skydex/findings/assets/spt0411-euclid-pair/comparison.webp)

The earlier fits to the optical image gave a separation of 0.804″. This analysis instead fixes both centers to the [existing Euclid Q1 frame catalog](../../research/spt-ne/perimeter/priority/field/epochs/), which gives 0.777″. The prior search position, fitted light peak and frame coordinates refer to the same investigation.

The [earlier spatial fits](../../research/spt-ne/perimeter/priority/) use the same MUSE exposures. They provide a sensitivity check only. The active report excludes other northeast features and does not rely on the velocity comparison at 226.
