# One galaxy or two?

In this patch of sky, the light from a brighter galaxy may have set out **nearly 900 million years earlier** than the glow beside it. From Earth the two appear so close that one Euclid catalog groups their light into a single entry.

**[Watch the full 50-second video](video/horologium.mp4)** · [Download the GIF](images/horologium.gif) · [Share the image](images/horologium.png)

![A zoom from Horologium reveals two peaks in one gold catalog outline. Comparing their light suggests a nearer faint galaxy and a more distant bright one.](images/horologium.gif)

## What the pictures tell us

The same patch of sky looks like a single glow in Euclid’s infrared image and two peaks in visible light. The gold outline in the video marks one entry in the DR1 deep survey catalog. We overlaid the catalog boundary on the infrared image to show what it encloses.

![Euclid’s H-band and visible-light images of the same 4.8 arcseconds of sky](images/euclid-bands.png)

All [13 segmentation maps](../../research/spt-ne/perimeter/priority/field/labels.csv) assign both positions to one entry within each map. The maps share exposures. Euclid’s [individual frame catalogs](../../research/spt-ne/perimeter/priority/field/epochs/) sometimes list two detections. The records show how the software grouped the light. They do not tell us which images researchers inspected or how they interpreted the pair.

As the universe expands, it stretches light. We measured that stretch in two different patterns recorded with the MUSE instrument on the Very Large Telescope.

| Signal | Redshift | Estimated light travel time |
| --- | --- | --- |
| Glowing gas closest to the fainter peak | 0.32046 | 3.72 billion years |
| Starlight at the brighter peak | 0.4240 | 4.61 billion years |

The light left at times **about 890 million years apart**. If the gas belongs to the fainter galaxy and both redshifts mainly reflect cosmic expansion, the estimated separation **today** is **about 1.2 billion light-years**. Space expanded while the light traveled, so the difference in travel times and the present separation give different numbers.

To reproduce the estimates with [Astropy Planck18](https://docs.astropy.org/en/stable/api/astropy.cosmology.realizations.Planck18.html), subtract the lookback times for the first result and the radial comoving distances for the second. The angular separation of 0.777″ makes a negligible contribution at this precision.

```python
from astropy import units as u
from astropy.cosmology import Planck18

z = [0.32046, 0.4240]
t = Planck18.lookback_time(z)
d = Planck18.comoving_distance(z)
print((t[1] - t[0]).to(u.Gyr))  # 0.8933 Gyr
print((d[1] - d[0]).to(u.lyr))  # 1.225 billion light-years
```

## How strong is the interpretation?

We compared five features of the gas light in each of four observations. All 20 maps fit the fainter position better. Two ways of matching the brighter spot's starlight to reference spectra gave the same redshift. The fainter spot also looks [compact and elongated in 11 Euclid images](../../research/spt-ne/perimeter/priority/field/epochs/).

The interpretation remains a **candidate superposition**. Light from the brighter spot leaks into the fainter one. One stellar template supports the lower redshift for the faint spot and the other usually picks up the higher redshift. A separate spectrum of the faint starlight could settle the question. We found no earlier report assigning both redshifts in the sources checked, and cannot claim to be first.

[Review the PR text](PR.md) · [Review the evidence for prior work](../../research/assessment/spt0411-pair/) · [Read the proposed SkyDex report](skydex/findings/spt0411-euclid-pair.md) · [Reproduce the measurements](skydex/findings/code/spt0411-euclid-pair/)

![Oxygen map, 20 position comparisons and redshift estimates from gas and stellar templates](skydex/findings/assets/spt0411-euclid-pair/comparison.webp)

The Euclid Q1 catalog positions are 0.777″ apart. The earlier stellar extraction uses fitted positions separated by 0.804″ for research peaks 242 and 236. Both analyses use the same MUSE observations.

## Video credits

The zoom begins after a two-second pause. The catalog outline appears at 0:05, the close-up at 0:12, the MUSE overlay at 0:19 and the redshift comparison at 0:27. The 3D view starts at 0:36.

The sky view uses DSS2 Red (STScI via CDS) with enhanced stars and constellation lines from [D3-Celestial](https://github.com/ofrohn/d3-celestial). Close-ups use ESA Euclid DR1 [NISP H and VIS imaging](../../research/spt-ne/imaging.csv) and the [DR1 segmentation map](../../research/spt-ne/perimeter/priority/field/seg-16553.fits). The infrared view uses the original H-band mosaic with a brightness stretch and no added blur. The comparison shows the same sky coordinates and scale in each band. Blue in the MUSE overlay highlights oxygen emission averaged over four ESO VLT/MUSE blocks from programme 116.28YT.001. Layer changes compare wavelengths. The bars illustrate estimated travel times.

The [final 14 seconds](video/line-of-sight.mp4) show the proposed alignment. The model starts with the galaxies lined up, then the camera swings to the side. The galaxies stay fixed in the model. Both galaxies use the same soft white and pale blue palette. The illustration does not establish their true colors, shapes or sizes. The spacing and surrounding galaxies are illustrative.

The videos, still and GIF belong to this investigation only. The separate SkyDex package is prepared for review and has not been submitted.
