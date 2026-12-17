---
name: infrared-vet
description: Test a proposed infrared counterpart at a fixed sky coordinate with archival imaging, forced photometry, field-star calibration, injection tests and blend controls. 适用于红外对应体核查、测光及混叠排查。
---

# Check an infrared counterpart

For an existing shortlist, start with [finding-review](../finding-review/SKILL.md). Claim one related group, follow its recorded next test and return evidence to the coordinator. Keep the search footprint fixed.

Start with a position, coordinate frame, epoch, confidence region and a claim to test. Accept a catalog entry or coordinates from any discovery method. Ask which signal could plausibly be blended or missing. Keep the result useful when no source is detected.

1. **Write the test before inspecting new pixels.** Freeze the primary position, surveys, bands, significance criteria, quality masks, sky estimator and control sampling. Log any previous search or offset. Register additional trial positions as secondary. Keep a record of the actual order of decisions.
2. **Establish coverage.** Query relevant survey footprints and archive images. Try WSA for UKIDSS/UHS, VISTA, IRSA for WISE, 2MASS and Spitzer, and MAST for HST and JWST. Check dates, passbands, depth, seeing, masks and whether catalog and image releases match. Separate unavailable data, empty cones and measured limits. Prefer native exposures for final verification. HiPS maps are resampled and can combine frames.
3. **Calibrate locally.** Read the FITS WCS and photometric convention. Register on field stars with proper motions propagated when needed. Confirm Vega or AB zeropoints, units, aperture corrections and saturation. Inspect sky gradients and near-edge coverage. See [the photometry recipe](references/photometry.md) for the optional offline script.
4. **Test the position and alternatives.** Keep signed fluxes, including negative results. Measure comparison positions with the same extraction and use a matched experiment for all bands and trial positions. Test recovery on real backgrounds and sensitivity to aperture, registration and neighbor priors. Check the image and model residuals. Report the consequences of changing the fit.
5. **Decide three questions separately.** Is there light above the background? Can the position be distinguished from nearby sources? Does any property constrain the class? Verify independent repeats, local chance alignment, epochs, motion, source extent and competing hypotheses. Never infer an AGN from a color dominated by a blend or a weak flux. Reused exposures cannot supply independent confirmations.

Return a table of signed fluxes, uncertainty convention, local comparison ranks, calibration scatter, recovery, offsets and limits. Record survey releases, IDs, queries, times, file hashes, scripts, exclusions and failed checks. State what would falsify the preferred explanation and which observation could resolve the ambiguity. Obtain authorization before sharing externally.

The checklist can be used offline with supplied images. The script requires Python 3, NumPy and SciPy. It performs no network access. Run `python scripts/check.py` from the skill folder. No astronomy project installation is needed.
