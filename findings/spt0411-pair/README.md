# One galaxy or two?

In this patch of sky, the light from a brighter galaxy may have set out **nearly 900 million years earlier** than the glow beside it. From Earth the two appear so close that one Euclid catalog groups their light into a single entry.

**[Watch the full 50-second video](video/horologium.mp4)** · [Download the GIF](images/horologium.gif) · [Share the image](images/horologium.png)

![A zoom from Horologium reveals two peaks in one gold catalog outline. Comparing their light suggests a nearer faint galaxy and a more distant bright one.](images/horologium.gif)

## What the pictures tell us

The same patch of sky looks like a single glow in Euclid’s infrared image and two peaks in visible light. The gold outline in the video marks one entry in the DR1 deep survey catalog. We overlaid the catalog boundary on the infrared image to show what it encloses.

![Euclid’s H-band and visible-light images of the same 4.8 arcseconds of sky](images/euclid-bands.png)

**Euclid had already cataloged both spots in visible light.** Two of three Q1 frames and all 12 DR1 image stacks we checked list them separately. Yet all [13 merged catalog maps](../../research/spt-ne/perimeter/priority/field/labels.csv) put both positions in one entry per map. Some maps share exposures.

One galaxy can contain several bright regions. So the question is whether these two spots belong to the same galaxy or lie at very different distances. [Compare the earlier records, names and our proposed interpretation](catalogs.md).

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

[SkyDex report](https://skydex.org/spt0411-euclid-pair) · [Merged submission #2166](https://github.com/macrogrants/skydex/pull/2166) · [PR notes](PR.md) · [Review the evidence for prior work](../../research/surveys/assessment/spt0411-pair/) · [Read the local SkyDex report](skydex/findings/spt0411-euclid-pair.md) · [Reproduce the measurements](skydex/findings/code/spt0411-euclid-pair/)

![Oxygen map, 20 position comparisons and redshift estimates from gas and stellar templates](skydex/findings/assets/spt0411-euclid-pair/comparison.webp)

The Euclid Q1 catalog positions are 0.777″ apart (PA 323.6°): northwest component `Euclid DR1 J041112.805-481900.99 NW` (`J041112.76-481900.4`, VIS 3648) and southeast component `SE` (`J041112.81-481901.0`, VIS 3647). The earlier stellar extraction uses fitted positions separated by 0.804″ for research peaks 242 and 236. Both analyses use the same MUSE observations.

## Video credits

The zoom begins after a two-second hold. The catalog outline appears at 0:05. The view switches to visible light at 0:12, then the blue gas map fades in at 0:19. From 0:23, the labels pair each redshift and estimated travel time with its source. The model takes over at 0:32, starting at the same positions as the two peaks.

The opening stays in infrared light. The wide fields use 2MASS H-band images from [CDS HiPS2FITS](https://alasky.cds.unistra.fr/hips-image-services/hips2fits) with enhanced stars and constellation lines from [D3-Celestial](https://github.com/ofrohn/d3-celestial). The zoom continues into the ESA Euclid DR1 NISP H-band mosaic. The visible-light close-up uses Euclid VIS. The gold outline comes from the [DR1 segmentation map](../../research/spt-ne/perimeter/priority/field/seg-16553.fits). The two images above have the same field of view and separate brightness stretches. No blur was added to the Euclid infrared image.

Blue in the MUSE overlay highlights oxygen emission averaged over four ESO VLT/MUSE blocks from programme 116.28YT.001. The labels distinguish the redshift of gas near the faint peak from the stellar redshift at the bright peak.

<details>
<summary>Opening image sources</summary>

The 2MASS fields use the H band at 1.66 μm, centered at RA 62.803185802°, Dec −48.3167906344° (ICRS). Each TAN projection is 1450 × 1450 pixels.

- [42° field](https://alasky.cds.unistra.fr/hips-image-services/hips2fits?hips=CDS%2FP%2F2MASS%2FH&width=1450&height=1450&fov=42&projection=TAN&coordsys=icrs&ra=62.803185802&dec=-48.3167906344&format=fits)
- [5° field](https://alasky.cds.unistra.fr/hips-image-services/hips2fits?hips=CDS%2FP%2F2MASS%2FH&width=1450&height=1450&fov=5&projection=TAN&coordsys=icrs&ra=62.803185802&dec=-48.3167906344&format=fits)
- [0.45° field](https://alasky.cds.unistra.fr/hips-image-services/hips2fits?hips=CDS%2FP%2F2MASS%2FH&width=1450&height=1450&fov=0.45&projection=TAN&coordsys=icrs&ra=62.803185802&dec=-48.3167906344&format=fits)

The wider Euclid crop uses bytes 65040960–154800959 inclusive of the H mosaic in the [imaging manifest](../../research/spt-ne/imaging.csv). SHA-256 is `5ef164c446c1c8d0d1b5d84dca8016594c5fa1d1c2dd50d4c2a7e992f3d136d3`. The overlapping pixels match the archived cutout.

</details>

The [final 14 seconds](video/line-of-sight.mp4) show the proposed alignment. The model starts with the galaxies lined up, then the camera swings to the side. The galaxies stay fixed in the model. Both galaxies use the same soft white and pale blue palette. The illustration does not establish their true colors, shapes or sizes. The spacing and surrounding galaxies are illustrative.

The videos, still and GIF belong to this investigation only. The separate SkyDex report was merged in [PR #2166](https://github.com/macrogrants/skydex/pull/2166) and is live at [skydex.org/spt0411-euclid-pair](https://skydex.org/spt0411-euclid-pair).
