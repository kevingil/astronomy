# DES J0603−3558, two-night MUSE test

Use the public wide-field products 4054805 and 4054808 for prediction. Use 3954277 and 4054811 on a separate night for the fixed tests. Check all 16 input identifiers for overlap. Register against Legacy Surveys DR11 i, use nearest air channels from 4800 Å to below 9300 Å every 1.25 Å. Use the [western field rules](../spt-west-b/protocol.md) with the following changes.

* Search 93 by 93 positions spaced by 0.4″ centered at (90.987398°, −35.969564°), masking the targeted 3″ and the sodium interval 5778.75–5990 Å. Use program 16773 point and segmentation catalogs in the optical and infrared to flag possible counterparts.
* Test both signs. Require the same signed optical and carbon pair directions in each of the two later blocks, and the same blue and UV rules as in the western field. Store all four sets of hypotheses before opening later spectral data. Record exposure history, sky offsets, URLs and hashes of all science arrays. Central 7400–7410 Å coverage checks already exist for both halves.
* Check later line positions including those near Hubble detections. Review wider apertures for any apparent offsets. Require direct evidence of the proposed form, confirmed redshift and priority review before a discovery claim.

The first early block exceeded the initial ±12 pixel registration window. No trial table was made. A 7100–7145 Å continuum FFT alignment across all blocks found a shift of (−22, −34) native pixels. Recenter the extraction of this block, refine all offsets around the observed continuum translations, and require correlation >0.45 before using any spectra.
