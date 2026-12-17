# One galaxy or two?

In this patch of sky, the light from a brighter galaxy may have set out **nearly 900 million years earlier** than the glow beside it. From Earth the two appear so close that one Euclid catalog groups their light into a single entry.

[Watch the 73-second video](video/horologium.mp4) · [Watch the 20-second 3D reveal](video/line-of-sight.mp4) · [Share the image](images/horologium.png) · [Download the GIF](images/horologium.gif)

![A zoom from Horologium reveals two peaks in one gold catalog outline. Comparing their light suggests a nearer faint galaxy and a more distant bright one.](images/horologium.gif)

## What the pictures tell us

The gold boundary shows which pixels Euclid grouped together in one deep survey map. It doesn't trace a galaxy's physical edge. Euclid's visible-light camera already recorded two distinct peaks inside that boundary. A picture alone can't tell us whether the two peaks belong to one galaxy or whether one galaxy lies behind another.

As the universe expands, it stretches light. We measured that stretch in two different patterns recorded with the MUSE instrument on the Very Large Telescope.

| Signal | Redshift | Estimated light travel time |
| --- | --- | --- |
| Glowing gas closest to the fainter peak | 0.32046 | 3.72 billion years |
| Starlight at the brighter peak | 0.4240 | 4.61 billion years |

The difference of **0.89 billion years** is a difference in lookback time, calculated using the Planck18 model of cosmic expansion. It describes when the light left, not the age of either galaxy or the distance between them.

## How strong is the interpretation?

We compared five features of the gas light in each of four observations. All 20 maps fit the fainter position better. Two ways of matching the brighter spot's starlight to reference spectra gave the same redshift. The fainter spot also looks [compact and elongated in 11 Euclid images](../../research/spt-ne/perimeter/priority/field/epochs/).

The interpretation remains a **candidate superposition**. Light from the brighter spot leaks into the fainter one. One stellar template supports the lower redshift for the faint spot and the other usually picks up the higher redshift. A separate spectrum of the faint starlight could settle the question. We found no earlier report assigning both redshifts in the sources checked, and cannot claim to be first.

[Review the PR text](PR.md) · [Review the evidence for prior work](../../research/assessment/spt0411-pair/) · [Read the proposed SkyDex report](skydex/findings/spt0411-euclid-pair.md) · [Reproduce the measurements](skydex/findings/code/spt0411-euclid-pair/)

![Oxygen map, 20 position comparisons and redshift estimates from gas and stellar templates](skydex/findings/assets/spt0411-euclid-pair/comparison.webp)

The Euclid Q1 catalog positions are 0.777″ apart. The earlier stellar extraction uses fitted positions separated by 0.804″ for research peaks 242 and 236. Both analyses use the same MUSE observations.

## Video credits

The sky view uses DSS2 Red (STScI via CDS) with enhanced stars and constellation lines from [D3-Celestial](https://github.com/ofrohn/d3-celestial). Close-ups use ESA Euclid VIS [imaging](../../research/spt-ne/imaging.csv) and the [DR1 segmentation map](../../research/spt-ne/perimeter/priority/field/seg-16553.fits). Blue highlights oxygen emission averaged over four ESO VLT/MUSE blocks from programme 116.28YT.001. Layer changes compare wavelengths. The bars illustrate estimated travel times.

The final shot starts at the two Euclid positions. As the view turns, gold follows the brighter, likely more distant galaxy and blue follows the fainter, likely nearer galaxy. The pulses show how light that left at different times can reach Earth together. The 3D model illustrates the proposed alignment. The shapes, colors, sizes and spacing are artistic choices. The globe uses [Earth](https://github.com/mrdoob/three.js/blob/dev/examples/textures/planets/earth_atmos_2048.jpg) and [cloud](https://github.com/mrdoob/three.js/blob/dev/examples/textures/planets/earth_clouds_1024.png) textures from the three.js examples.

The videos, still and GIF belong to this investigation only. The separate SkyDex package is prepared for review and has not been submitted.
