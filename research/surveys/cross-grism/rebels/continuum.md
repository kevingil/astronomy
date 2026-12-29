# Fixed continuum measurement

Use the mean of the two 6036 grism solutions for each peak. Test F150W and F200W as rest-frame ultraviolet continuum proxies at the oxygen redshift. Check F090W separately for blue flux. Do not optimize the positions in the direct images. Measure local-background-subtracted aperture fluxes in 0.06″ and 0.12″ radii with an annulus from 0.20″ to 0.28″. Report observed apertures without correction for missed light. Estimate contrast by sampling the same set of sky offsets, 0.85″ to 2.5″ from the northern peak and at least 0.65″ from the southern peak, in all bands. Use a 0.20″ grid. Controls overlap and some contain real sky signals.

Estimate the increase in enclosed flux outside the inner aperture expected from the [compact comparison set](psf.csv). Use the median ratio in each band and program. Test the excess over that ratio with the same sky samples. Also report sensitivity to each compact reference. A radial excess can reflect a centering error, the southern neighbor or structured background. It does not establish a separate galaxy. All measurements reuse previously viewed images.

## Results

The [measurements](continuum.csv) use nJy. Here are the northern fluxes in the smaller aperture. The scatter is 1.4826 times the median absolute deviation of 421 [comparison apertures](apertures.csv).

| Program | F090W | F150W | F200W |
| --- | ---: | ---: | ---: |
| 6036 | −1.62 ± 1.05 | 5.68 ± 0.77 | 9.37 ± 0.74 |
| 6480 | 1.16 ± 2.35 | −1.41 ± 3.18 | 7.90 ± 2.32 |

F200W repeats at the northern gas position. No local comparison aperture is brighter in that band in either program. The two F150W results disagree in sign, and F090W shows no convincing flux. The lack of significant F090W light is consistent with a high redshift but does not measure it. These scatter estimates exclude registration and calibration uncertainties. The controls overlap, so the ranks do not give a false alarm probability for the search.

Of 23 [comparison profiles](psf.csv) in F150W and F200W, 19 have finite aperture measurements in the available images. The [individual reference tests](growth.csv) show how the result depends on that choice. Using the median profile, F200W excesses are just 0.43 and 0.50 times the local scatter. A counterpart is plausible, but its intrinsic size is unresolved in this test.

![Webb images and flux by program](continuum.png)

Each panel spans 1.10″ with north up and west right. Orange and cyan circles mark the northern and southern 0.06″ apertures. Error bars show local scatter.
