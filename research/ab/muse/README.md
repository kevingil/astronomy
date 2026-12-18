# Three MUSE pointings

[← Tracks A and B](../) · [Selection protocol](protocol.md) · [Additional tests](followup.md) · [Catalog checks](../catalog/)

We tested 959 signed extrema. A trial is a location and a wavelength, so one galaxy can produce several. The two strongest submission candidates are the [ACT emission knot](../../../research/act0414-200/) and the [SPT inner pair](../../../research/spt0411-inner/). Their line evidence and novelty checks support different claims.

| Field | Initial + / − | Repeated + / − | Files |
|---|---:|---:|---|
| Northeast SPT | 178 / 259 | 117 / 14 | [Inputs](ne-inputs.csv) · [Trials](ne-tests.csv) · [Line tests](ne-hypotheses.csv) |
| Central SPT | 136 / 140 | 36 / 17 | [Inputs](core-inputs.csv) · [Trials](core-tests.csv) · [Line tests](core-hypotheses.csv) |
| ACT J0414 | 120 / 126 | 8 / 17 | [Inputs](act-inputs.csv) · [Trials](act-tests.csv) · [Line tests](act-hypotheses.csv) |

We masked strong atmospheric regions, measured continuum shifts before comparing spectra and used held-out nights at fixed trial positions. Negative repeats include galaxy absorption and sky residuals. The line tests are a screening tool. A high score can come from the wing of a bright line, and different line hypotheses can pass for the same position. Scores use locally scaled median absolute deviations. They do not account for all trials. The resolved oxygen tests in the three `*-doublets.csv` files were added after inspecting the central field. They test both member assignments. Broad residuals trigger them too.

## Additional signals to retain

- **Northeast 224, 223 and 226.** The brightest oxygen peak, 224, has a Legacy Surveys counterpart even though the nearest Euclid wide center is 4.64″ away. Peak 223 connects to 224 in the line map. At 226, 2.61″ from 224, [O III] 5008 is shifted by +165 to +170 km/s in all four blocks and Hα by +163 to +167 km/s. The weaker lines have larger scatter. [Fits](ne-knots.csv) support a distinct gas velocity. Projected light from a foreground system near z ≈ 0.262 and the uncertain host preclude a separate galaxy claim.
- **Northeast 14 and 236.** [O II] extends south from the vicinity of WISEA J041115.33−481837.8. Hβ supports gas near z ≈ 0.431 at 14. Other nearby line sources and optical knots complicate the interpretation. A resolved map of the individual doublet components is needed before identifying stripped gas. The displayed first moment also depends on their relative intensity.
- **Central 258.** A resolved doublet suggests z ≈ 1.4736. Euclid DR1 source −627962631483309532 already has SPE z = 1.47354, reliability 0.650. The 0.37″ offset and wavelength agreement make this a useful recovery. Northeast 403 lies near a previous SPE solution around 1.31.
- **ACT 191/192.** The 7999 and 8004 Å features have a possible [O II] interpretation near z ≈ 1.1465. A [faint VIS peak](../catalog/ACT.md) lies about 0.19″ away. Neither [Ne III] nor Hδ gives a robust second transition. Retain for follow-up. ACT 228–230 have an apparent doublet near z ≈ 1.486 beside a known Legacy source with a lower photometric estimate. The other diagnostic lines are beyond the search range. The features near 5577 Å are vulnerable to sky residuals.
- **Other trials.** Keep all scores for review. The negative ACT trial 201 also passes a two-line screen. Its associated hydrogen tests fail. The [SPT lens test](../model/) evaluates why the inner oxygen pair stands out beyond wavelength agreement.

![Northeast 223, 224 and 226 mapped in the continuum and several species](ne-223.png)

![Northeast 14 and adjacent oxygen structure](ne-14.png)

The axes are 0.2″ pixels with north up and east left. Line panels use independent stretches. The last panel is an exploratory first moment in km/s with a ±160 km/s color range and a brightness mask. It is unsuitable for quantitative gas velocities in blends.

## Reproduction

Use a scratch copy. The scripts overwrite local tables. Install the packages in the [ACT requirements](../../../research/act0414-200/skydex/findings/code/muse-act0414-200/requirements.txt). Set `MUSE_CACHE` to a directory with at least 4 GB free per active field. Each field transfers about 5–7 GB. From here run `bash pass.sh ne`, `bash pass.sh core` or `bash pass.sh act`. The signed search order is independent of file arrival. Compare the science-array hashes to the original inputs before interpreting any differences. ESO may regenerate transport metadata. Run `python knots.py` and `python maps.py` after the northeast pass. The two findings have smaller standalone replays.

One ACT product is shifted by about 8.3″. The initial search for small offsets failed and extraction stopped at an image boundary. The revised registration uses full-image correlation to initialize large displacements. Pixels without full aperture support are missing, so those measurements cannot satisfy the all-products rule. The single Euclid anchor on this product is unreliable. We use the first product for absolute positions. Each set of continuum images is saved for audit. Spectral channels are matched by wavelength, including small rounding differences at band boundaries. The central-field fit uses the original wavelengths for individual spectra.
