# X-ray search harness

Install with `pip install -e '.[mcp]'` from the repo root. Use a new output directory for every attempt. Large files stay under ignored `xrayhunt_runs/`. Archive access is required for live TAP queries and downloads.

## Offline checks before a search

```sh
python -m unittest discover -s tests -v
python results/blind_psr/check_rank.py
```

The saved control has 46 detections in ten bright pulsar fields. All ten include at least one detection within 3″ of the associated ATNF position. After hiding ATNF and pulsar-typed SIMBAD records, the first group representative is within 3″ in seven fields (previous row ranking, five). This fixed tolerance is illustrative. These fields informed development and cannot measure performance on new fields. The benchmark prints each miss. The separate `blind_check.py` makes live queries.

For an optional recovery test, supply a local checkout of [byrohan/black-hole at 3ba8a0c](https://github.com/byrohan/black-hole/tree/3ba8a0c64fe3f60ec5953f38839c10e92f7f659b). The test checks the seven image hashes, uses the field 57 images alone for detection, then checks the resulting list against J094807.

```sh
python tests/check_j094807.py /path/to/black-hole
```

The first prototype's radial cut excluded usable image corners. After switching to aperture coverage, the screen recovered this known peak on four later visits. This is a development check. The 270 image counts can differ from event-level measurements because positions, registration and apertures differ. The [published study](https://github.com/byrohan/black-hole/blob/3ba8a0c64fe3f60ec5953f38839c10e92f7f659b/DATA.md) inspired the image and shifted-position checks. Our separate implementation uses the chronological split from [our Chandra work](../findings/chandra-j232121-115415/analysis/search.py).

## Chandra recurrent source screen

For offline work use a CSV with `field,obs,file` and optional `sha256`. Each row identifies one distinct ObsID and the basename of a standard Chandra ACIS 0.5–7 keV center counts image (`*_cntr_img2.fits.gz`). Group at least three visits of the same pointing per field. All visits in one field stay together. Check the manifest for overlapping pointings and duplicate products before starting.

```sh
xrayhunt hunt chandra-recurrent-agn --manifest visits.csv --images images \
  --out xrayhunt_runs/acis-local
xrayhunt verify xrayhunt_runs/acis-local
```

For a future **live** run, `--download` fetches HEASARC primary products. Supply a manifest with ObsIDs (filenames optional) or a public-release window with a field limit. Dates include the start and exclude the end. The window selects archived, positive-exposure, ungrated ACIS visits, grouping within 60″ of each group's first pointing. It can miss overlapping visits or releases outside the window. An absent or ambiguous image stops the run and leaves a failure record. Use an explicit manifest for exceptions.

```sh
xrayhunt hunt chandra-recurrent-agn --since YYYY-MM-DD --until YYYY-MM-DD \
  --download --limit 5 --catalog-check --out xrayhunt_runs/acis-live
```

1. Sort by DATE-OBS. Use the first floor(N/2) visits for discovery on a 1″ sky grid around the first image. Find 3″ aperture maxima of at least ten counts, refine once by centroid and merge within 5″. Hold positions fixed thereafter.
2. Record every trial in `peaks.json`, including zeros. Null counts mark incomplete image boundaries. Measure a 3″ disk and an 8–14″ background annulus on the same visits. Require ten covered discovery counts, at least two later visits each with on ≥ 4 and on > expected, and an adjusted pooled validation tail below 0.001. The one-sided conditional binomial test assumes uniform exposure and background, with on probability 9/141. Multiply by the number of discovery peaks in **this run**. For multiple shards recompute with the total trial count before vetting. Include other searches and parameter choices in any broader claims.
3. Inspect `recurrent.json`. By default sources are `unchecked`. Optional `--catalog-check` queries CSC, XMM, 2SXPS and eRASS1 within 8, 10, 15 and 25 arcseconds respectively. Failed checks yield `incomplete`. Neighbors require positional review. Even `no_catalog_match` leaves coverage, release dates and prior publications open.
4. Optional `--spectra spectra.csv` takes unique `specobjid,ra,dec,class` rows (ICRS degrees, optional z and flags). Include the comparison population out to at least 56″ around each source. The screen records all spectra within 1″ and the mean number of GALAXY spectra within 1″ across 8,192 random offsets uniform in area from 15–55″. Inspect duplicates, footprint, clustering and redshift warnings. This is an expected match count for the supplied sample. A cropped shortlist invalidates the control.
5. Follow [xray-vet](../skills/xray-vet/SKILL.md). Image boundaries do not establish detector coverage. Check exposure maps, chip gaps, PSF, aimpoint targets, diffuse gas, pileup, streaks, roll angle, event lists and astrometry. The screen alone cannot classify an AGN or establish novelty.

## Fermi counterpart screen

`xrayhunt hunt fermi-unassoc --limit 10 --offset 0 --seed 0 --out xrayhunt_runs/fermi-01` uses live catalogs. The DR4 default requires absolute latitude ≥10°, 95% semimajor axis ≤0.08°, variability index ≤27.69, curvature ≥3, empty association and empty or unknown class. Check the active release first. For multiple shards use disjoint offsets and verify target lists against a common snapshot.

- Compare **catalog rows** inside the ellipse with the area-scaled 1–2× annulus and 128 shifted ellipses centered 2–3 semimajor axes away, uniform in area. Both controls need comparable coverage. Check exposure differences before interpreting an excess.
- `candidates.json` now contains one proposed group per field and position. Its representative is the most precise row. Inspect all `detections`. Grouping requires different catalogs and pairwise separations within the quadrature combination of quoted radii, clamped to 1–5″. Check each survey's confidence convention. The heuristic can split or blend objects.
- The heuristic adds one for cross-catalog agreement and two for empty SIMBAD checks. Nearby pulsars and extragalactic classifications reduce the score. Gaia rows remain available for review. Use `eligible` and inspect the evidence. A wide ATNF match alone cannot identify a source.
- Failed cones or SIMBAD, Gaia or ATNF checks exclude the entire field from totals. Inspect `errors.json` and `retry_fields`. An empty successful cone still needs a coverage check.

## Evidence and replay

Hunts preserve configuration, versions, input references, per-query status and raw TAP responses, including empty responses and overflows. CLI hunts return exit code 2 on incomplete lookups. MCP clients should check `n_lookup_errors`. A fatal error during processing leaves `failed.json`. Keep the Git revision and a trusted copy of `sha256.json` with the research notes. `verify` checks the run inventory for changes. Local images remain external and are checked against `visits.csv` on reuse.

Append `--replay-tap OLD_RUN` to repeat exact saved queries without contacting archives. Missing, changed or ambiguous responses cannot supply a match. For Chandra, use the original run's `visits.csv` and local image directory, omit the original offset, use `--catalog-check` for recorded checks and pass the saved `spectra.csv` if applicable. Write to a fresh directory. Compare the scientific tables, excluding timestamps and paths. For Fermi, keep the same arguments and seed.

MCP exposes `hunt_chandra_recurrent_agn`, `hunt_fermi_unassociated`, `verify_run`, `hardness` and `stellar_comparison`. Use the same units and give each worker a separate output directory.

## Physical checks

```sh
xrayhunt hardness --soft 24 --hard 50 --off-soft 19 --off-hard 10 --alpha 0.06818
xrayhunt stellar --z 0.4 --mass 1e11 --sfr 12 --luminosity 1e43
```

These are illustrative inputs. Use matched effective exposure-area ratio alpha (source divided by background) for both bands. Hardness is (H−S)/(H+S) after background subtraction and is null for nonpositive net counts in either band. Use a low-count model for inference. The [Lehmer et al. 2016](https://arxiv.org/abs/1604.06461) comparison needs rest-frame 2–10 keV luminosity in erg/s, stellar mass in solar masses and SFR in solar masses/year. Propagate redshift, response, host and population uncertainties separately. A luminosity excess alone cannot confirm a black hole.
