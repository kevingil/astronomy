# Ten targeted follow-ups

[SkyDex observation review of the original 50 positions](../../skydex/) · Object novelty and publication eligibility are separate decisions.

17 December 2026 UTC · [Decision ledger](../ledger.csv) · [Protocol](protocol.md) · [Existing reports](../../../../findings/queue.csv)

**Object novelty review completed for all ten.** All ten remain shelved on that question. Nine are now included in [queued observation reports](../../skydex/final.md). E0525 B appears only as a failed comparison. No entire source was disproven. Several specific identifications failed. The four repeated X-ray detections merit retention. No new source has a defensible distance, physical classification and discovery priority together. The three previously queued reports remain unchanged.

## Decisions and reopening conditions

| Position | What the test established | Reopen when |
|---|---|---|
| [ACT 192](../../../act-dr11/wide/identity/) | Oxygen remains the preferred interpretation of the doublet on both nights. No Euclid DR1 line entry within 3.6″, targeted MAST spectrum or additional ESO near-IR spectrum identified. The earlier Euclid slitless calibration failed validation. z ≈ 1.14654 and 8.04 Gpc remain conditional. | Calibrated spectra test Hβ and [O III] at 1.044–1.075 µm or Hα near 1.409 µm. |
| [E0489](../../lines/5100/) | 5100 Å repeats in three blocks. Neither HST G141 nor the additional MUSE fields identifies another line. Closest assigned source in the two inspected JWST masks is 7.32″ away. | On-target spectroscopy tests both the 1.30–1.34 and 2.04–2.11 µm alternatives. |
| [E0525 B](../../lines/5274/) | 5274 Å gives combined contrast 3.59, below 5. [O II] predicts lines near 6878, 7016 and 7084 Å. None passes. HST does not confirm C III]. JWST source 37101 lies 3.63″ away. | A second line is resolved at B independently of its neighbors. |
| [J0148 at 7382.5 Å](../../lines/7382/) | The original line beats every spatial control in all seven blocks. Reject the proposed 5578 Å oxygen confirmation. See below. | MAST lists [JWST 6827](https://www.stsci.edu/jwst-program-info/program/?program=6827) observation 7 for 16 January 2027 at 23:43 UTC. Verify release, dispersed trace and sensitivity at 3.99 µm. |
| [H in SN Nancy](../../lines/nancy/) | Both wavelengths repeat on both nights. No compatible additional transition identifies either peak. The nearby ERIS observations of SN2026NGR are imaging. A shared redshift and lens geometry remain unproven. | Resolved spectra distinguish the two peaks and test the 8226 Å alternatives at 1.11 and 1.45 versus 3.39 and 4.44 µm. |
| [J0100 southwest](../../more-muse/j0100/) | 7421 Å repeats in seven blocks. The earlier 48-strip test and this companion search leave the line ambiguous. No distance from either nearby continuum peak. | MAST lists JWST 6827 observation 6 for 1 May 2027 at 19:30 UTC. Verify release, trace and Hα sensitivity near 4.01 µm. |
| BOSS1244 SW peak 6 | All 75 events survive the edge cut. Legacy r-band contrast falls from 3.16 at the selection coordinate to 1.55 at the X-ray centroid. Pan-STARRS gives 1.26 there. | Deeper imaging verifies a counterpart and a spectrum establishes its distance. |
| AT 2024qfm field peak 14 | 32 of 33 events survive the edge cut. Neither Legacy nor Pan-STARRS verifies an optical association. The CFHT cutout service returned HTTP 503. | Registered MegaCam or equivalent imaging resolves the optical field, followed by a counterpart spectrum. |
| F15-031 | The X-ray aperture has 32 events and a separate aperture on the DES neighbor 2.62″ away has 3. Reject transferring the neighbor's identity or distance. | Deblended imaging and spectroscopy identify the source at the X-ray centroid. |
| F13-027 | 29 events versus 2 at the CatWISE position 3.85″ away. A separate concentration roughly 15″ away complicates the local background. No secure host. | A resolved optical or infrared counterpart has an on-target spectrum. |

## Spectroscopy

The [archive results](archives.csv) cover all ten positions. SDSS DR17 returned no spectrum in the tested boxes. The nearest DESI DR1 fibers for E0489 and Nancy are 13.55″ and 8.91″ away. No fiber was returned in the other eight boxes. ESA Euclid DR1 wide and deep line joins produced no row within 3.6″ at any of the six line positions. ESO raw pointing centers do not establish slit or IFU coverage. An empty catalog does not establish discovery priority. The [prior catalog checks](../) and [SkyDex comparison](../../../skydex-review.md) still apply.

[MAST records](spectroscopy.csv) separate field coverage, returned product counts and access rights. MAST returned zero products for each of 32 NIRSpec field records from programs 10361, 11371 and 9886 despite PUBLIC labels. These records supply no usable spectra in this check. The two JWST 6827 grisms are under exclusive access as of this check. Release dates are catalogue estimates. For program 6368 I checked the [assigned sources in the shutter files](shutters.csv) directly. For [eight HST G141 exposures](g141.csv) I used the [G141 V4.32 configuration](https://github.com/gbrammer/grizli-config) to test Hβ and both oxygen wavelengths predicted by C III]. I also tested offsets of ±2 cross-trace pixels. No repeatable three-line pattern survives. This diagnostic lacks a complete contamination model and flux completeness limit. It cannot exclude faint emission. One nominal Hβ aperture had too few usable pixels.

[ESO coverage](coverage.csv) includes 27 individual MUSE products. Five additional COSMOS footprints lacked usable extraction pixels. I retained the [original-coordinate tests](line_tests.csv). The [field registration](alignment.csv) compares continuum images with Legacy DR11 outside the central 5″. Each half of the field provides a separate shift estimate. All 22 usable observations passed the registration limits of split disagreement below 0.4″, correlation above 0.15 per half and above 0.25 overall. The recorded shifts take sky positions into each MUSE frame. No source peak was used to choose a shift. This correction followed inspection of the first extraction. The [registered results](registered_line_tests.csv) and [per-block contrasts](registered_coverage.csv) are follow-up diagnostics on the same exposures. Five re-fetched original ESO requests had different file hashes from their historical manifests. For each, all 48 common wavelength planes around the tested line matched the new cutout pixel for pixel in the overlap. See the [comparison](cutouts.csv).

The single companion above the numerical cut was 5578.28 Å at J0148 under an Hα interpretation. Its window contains the 5577 Å atmospheric line. [Nearby apertures](sky.csv) equaled or exceeded it in six of seven blocks. The expected stronger [O III] 5007 partner at 5632.20 Å had contrast 0.56. This fails the oxygen identification. It does not establish a different redshift. Contrasts are robust local diagnostics, without a survey-wide false-alarm calibration.

## X-ray remeasurement

| Target | Early + late events | Estimated local background | Retained after edge cut |
|---|---:|---:|---:|
| BOSS1244 SW 6 | 34 + 41 | 0.57 | 75 |
| AT 2024qfm field 14 | 20 + 13 | 1.28 | 32 |
| F15-031 | 12 + 20 | 2.39 | 32 |
| F13-027 | 16 + 13 | 1.92 | 29 |

The [22 Chandra visits](events.csv) reproduce all twelve original pilot hashes after decompression. The [fixed-coordinate counts](xsummary.csv) use a 2″ radius, 0.5–7 keV and a 5–12″ background ring scaled by area. This differs from the original screening background. F15-031 has one more event than the earlier survey total under this extraction. Both totals remain recorded. Changing rolls and chip positions and repeat counts support a sky signal. These are level 2 event checks without a new exposure map, PSF fit, aspect solution or blind survey trial correction.

[Neighbor apertures](nearby.csv) can overlap the target and do not provide independent probabilities. [Legacy controls](optical.csv) and [Pan-STARRS and Legacy comparisons](photometry.csv) use nominal archive astrometry and 1″ apertures at the original and measured positions. DR10 and DR11 share data. No optical match is strong enough to assign a distance. The Canadian archive and one supplementary spectrum service were unavailable. The OpenAlex search was rate-limited. The report makes no claim of exhaustive literature coverage.

## Reproduction

For an offline check, run `python research/review/build.py` and `python -m unittest discover -s tests` from the repository root. For a new live review use a separate working copy, Python 3.10+, requests, NumPy, SciPy and Astropy. Set `TEN_CACHE` to a fresh scratch directory with at least 8 GB free. Run from this directory in order. Inspect HTTP errors, archive release changes and product coverage before interpreting a refresh.

```sh
python fetch.py
python spectra.py
python deeper.py
python euclid.py
python imaging.py
python registration.py
python verify_soda.py
python archives.py
python xcheck.py
python align.py
python lines.py
python lines.py --aligned
python compare.py
python spatial.py
python grism.py
```
