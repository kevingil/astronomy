---
name: xray-vet
description: Vet archival X-ray candidates, especially faint repeated Chandra detections, possible transients and pulsar associations. Check catalog identity, instrumental artifacts, spectra, variability and counterpart evidence before drafting a discovery claim. 可用于核查钱德拉低计数 X 射线源、变源及脉冲星候选体。
---

# Vet one X-ray candidate

For an existing shortlist, start with [finding-review](../finding-review/SKILL.md). Claim one related group, follow its recorded next test and return evidence to the coordinator. Keep the search footprint fixed.

Start with coordinates, frame, epoch, positional uncertainty and its confidence level. Accept an event search, a catalog row, or a row of `candidates.json` with a parent Fermi source. Identify the proposed claim first. A source can be real while its novelty, variability, counterpart and physical class all remain unresolved.

## Select the checks

1. **Record selection.** Freeze discovery cuts, observation IDs, coordinates, aperture, energy range, quality filters, background, trial counts and an independent confirmation set. Preserve the rejected rows. When the split was chosen after inspection, label it exploratory.
2. **Search for prior work.** With the optional xrayhunt CLI run `xrayhunt known RA DEC --err E` and `xrayhunt cone CAT RA DEC --radius R` in degrees and arcseconds. Otherwise use archive interfaces or supplied tables. Expand beyond the combined error region, e.g. SIMBAD 30″, ATNF 2′ and mission-specific cones. Check current XMM, CSC, Swift and eROSITA releases and sky coverage. Save the actual table, release, flags, query, date and result. Resolve aliases against live metadata. A service failure, missing coverage or stale catalog leaves a gap. Search ADS and arXiv by coordinates, host, target field and aliases.
3. **Validate the detection.** Compare independent observations and local controls. Inspect catalog confusion and quality flags, exposure, PSF wings, edges, readout streaks, bad pixels, grades and arrival times. For Chandra event lists, spectra or suspected dips, follow [the detector and statistics protocol](references/low-count.md). Keep counts and exposure per visit, including zero-count visits.
4. **Test the counterpart.** Combine positional uncertainties including systematic offsets and proper motion. Compare offsets with local source density or shifted positions. Inspect images, beam size, masks, neighbors and residuals. Measure at the fixed position, then record any displacement in a free fit. Check calibration on field sources before combining epochs. A continuum non-detection cannot exclude radio pulsations.
5. **For Fermi or pulsar claims**, compare ellipse counts with matched annuli and field controls. Search the 4FGL name, radio survey papers and recent timing results including TRAPUM, GBNCC, FAST, MeerKAT and Parkes. Compare band-matched X-ray and gamma-ray fluxes as context. Inspect Gaia astrometry and optical variability for stellar alternatives. Follow the [sparse timing checks](references/low-count.md#test-a-periodic-signal-in-sparse-chandra-observations). Require adequate time resolution, barycentric times, window and alias checks, trial correction and independent timing evidence for a spin claim.
6. **Return a decision.** Give a verdict of `survives | known | artefact | chance | undecided` for the stated claim. Report detection significance, novelty scope, variability, counterpart and physical class separately. List the strongest alternative, missing checks, and one observation that could distinguish the explanations. Provide source links, versions, hashes, scripts and numerical outputs. Disclose AI assistance and obtain authorization before any external submission.

Two reductions of the same photons or agreement between reviewers supply checks on method. Count each independent exposure once.

## Review harness outputs

Follow the [run guide](../../xrayhunt/README.md) for column meanings and units. Verify the run, inspect raw responses and requeue incomplete checks. A successful empty table still requires evidence of footprint, sensitivity and date coverage. Compare prior upper limits with the expected counts in the same band and exposure before inferring variability.

- **Fermi.** Inspect each member of `detections` and the catalog-specific confidence radii. A 60″ ATNF neighbor is a review flag. Check whether Gaia parallax, color, an unrelated radio source or a crowded field explains the coincidence. Compare the X-ray and gamma-ray fluxes in stated bands.
- **Chandra.** Use `field` plus peak `id` within the recorded run. Check the complete peak list and the survey-wide trial count. Repeat photometry on cleaned event files, retain zero visits and distinguish image boundaries from detector exposure. Register against independent field objects, leave the candidate out and repeat after dropping each reference in turn. A shifted galaxy control requires the surrounding comparison sample and its selection function.
- **Physical interpretation.** Use `xrayhunt hardness` only with specified soft and hard bands, on/off counts and matched exposure scaling. Model low counts and background uncertainty. For a credible host, compare band-matched luminosity with `xrayhunt stellar`. Test stellar binaries, hot gas and a projected background source. Check redshift quality and prior AGN identifications. Keep the host association and compact-object classification as separate claims.

## Offline use

The checklist works with supplied files. Without live access, date the supplied catalog snapshots and leave current novelty open. The [visit diagnostic](scripts/visit_test.py) uses Python 3, NumPy and SciPy. Run `python scripts/check.py` from this folder to check the installation. The diagnostic accepts a CSV and has no archive, CIAO or xrayhunt dependency. Generating calibrated input from raw Chandra files requires CIAO and the relevant CALDB products.
