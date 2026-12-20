# J0148 peak 8 • Two light peaks, one galaxy or two?

[← Research](../) · **Hold** · ICRS 27.170682°, +6.019328° · allow at least 0.1–0.2″ for registration

Seven VLT/MUSE blocks from ESO 116.28RR.001 favor the northeast peak over nearby JWST F200W entry 5988 for [O III] 5007. Oxygen and Hβ support gas near **z ≈ 0.49958**. This is a different site from [the 7382.5 Å line](../surveys/lines/) and [Webb 5201](../surveys/redshifts/).

![MUSE maps, two-source fits and first-order residuals](deblend.png)

**Why the original failure matters.** In the four later blocks the original [O II] grid test gave 2.24 local scatters. Moving only the aperture 0.281″ to the early [O III] centroid raised it to 4.88. The [aperture comparison](bridge.csv) is exploratory. It reuses the same observations. The [two-source fits](combined.csv) and [profile alternatives](shape.csv) help assess blending and a possible lower-resolution doublet.

**Is there light beyond the lines?** The northeast peak is 0.725″ outside the nearest edge of 5988's catalog box. The [bounding boxes](boxes.csv) do not delineate the entire host. HST ACS F775W gives [44.35 nJy with 9.29 nJy local scatter](photometry.csv). Folding the fitted optical lines through the filter [predicts 7.60 nJy](budget.csv) under the aperture assumptions. More light is plausible, including a second star-forming region in the same galaxy.

**Follow up.** Start with the [ESO cutouts and hashes](cutouts.csv). Seek independent spectra resolving the two peaks 0.86″ apart, including Hα near 9844 Å. Compare continuum centroids and velocities. Recover Pan-STARRS image 57051534 and its mask before trusting the nearby single detection at a detector boundary. Neither a separate galaxy nor an active nucleus has been established.
