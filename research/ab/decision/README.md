# SPT J0411 · submission decision

[Candidate dossier](../../../findings/spt0411-inner/) · [SkyDex text](../../../findings/spt0411-inner/skydex/findings/muse-spt0411-inner.md) · [Earlier reconstructions](../inversion/) · [Prior identifications](../catalog/)

**Ready for review as a paired gas redshift and candidate association. Hold the counterimage claim.** Four nights give [O II] and supporting Hβ at z ≈ 0.9219 in two regions 6.53″ apart. A lies in foreground glare. B is near a previously flagged spiral. The light left the gas about 7.61 billion years ago. The measurements do not establish the identity of the stars producing the light near B, the number of galaxies, their intrinsic shape or a new multiply imaged source plane.

![Three MUSE maps at the same scale showing the cluster, outer absorption arc and inner oxygen](../../../findings/spt0411-inner/images/two-redshifts.png)

Each panel covers 20″. North is up. The cross marks the foreground center. The middle panel shows the absorbed light near the Mg II doublet, averaged over four nights and smoothed by 0.18″ for display. The third shows continuum-subtracted oxygen, excluding the redshifted outer arc in wavelength. These are different transitions from two redshifts. The outer arc redshift was published by [Euclid DR1](https://arxiv.org/pdf/2611.15891#page=4).

## Tests that changed the model

1. **Foreground stellar motion.** New [ESO cutouts](spectra.csv) from the same MUSE blocks cover calcium H and K, the G band and the region of the outer arc's C III] lines. The four 7050 Å [spectral blocks](../muse/core-inputs.csv) supply a second stellar window and the Mg II and Fe II tests. These wavelength intervals are additional information from the original exposures. No independent telescope confirmation is implied.
2. **Mass range.** At 1″ radius the [calcium-window fits](stellar.csv) give 303 and 304 km/s for the two halves. The redder window gives 334 and 343 km/s. Excluding calcium H and K gives 289 km/s on all four nights. These approximate stellar widths depend on the window, stellar templates, seeing, sky lines and instrument resolution. An isothermal sphere with dispersion 304 km/s would have a deflection scale of 1.76″ for the outer source, larger than the 1.65″ cap in the first model. We tested 1.00–2.35″. The stars respond to the combined galaxy and cluster potential. The conversion is a sensitivity scale and cannot isolate the central galaxy's mass.
3. **Outer arc.** We extracted spectra in 0.7″ radius apertures at west/north offsets (7.60, 2.48) and (4.08, −5.84) arcsec. Both show Mg II absorption near z = 1.770 and Fe II near 1.772 on both pairs of nights. C III] is weak. The [line checks](outer.csv) optimize a shared redshift within the published range. The scores are relative to 96 comparison apertures including real arc light, with signed controls. These are exploratory contrasts, without a global significance interpretation. The iron window can overlap oxygen. The magnesium-only fit avoids this overlap.
4. **Independent mass constraint.** Instead of imposing correspondence between two outer knots, we fit the shape of the absorption across a 3–9.5″ annulus with a lensed Gaussian source. We used the same cored halo, shear, central galaxy and four possible neighbors as the earlier model. We kept the mass fixed at the outer fit while estimating the inner light and velocity field. A separate set fits both maps together. No model in this comparison explicitly forces A and B to agree.

## Why the lens remains unresolved

| Central scale at z = 1.771 | Later Mg II map RMS | Does peak B repeat somewhere on A's side? | Later inner spectral RMS |
|---|---:|---|---:|
| 1.00″ | 0.5002 | No | 1.876 |
| 1.55″ | 0.5001 | No | 1.714 |
| 1.75″ | 0.5001 | Yes | 1.663 |
| 2.05″ | 0.5000 | Yes | 1.625 |
| 2.35″ | 0.5001 | Yes | 1.717 |

[Magnesium-only mass fits](mg.csv) agree almost equally well with the outer arc regardless of whether B repeats. The presence of an image somewhere in A's half of the field is a geometric test. It does not establish that the observed peak is that image. The fitted source positions of the two peaks differ by at least 0.237″ in these models. In the [combined iron and magnesium runs](combined.csv), the nearest [predicted image](locations.csv) to the opposite peak misses by at least 0.495″ when a root is found. The seeing is 0.72–0.94″. That offset merits a resolved-knot test. Seeing width alone is not a positional uncertainty.

A [four-clump model with two independent flows](../inversion/kinematic.csv) scores **1.633**. The best magnesium-only mass fit scores **1.625**, a difference of 0.5%. Joint fitting reaches **1.587**, a difference of 2.8%, with the halo core near its allowed minimum and substantial external shear. These are comparisons of best fits across different parameter families. There are correlated errors, uncertain priors and no adjustment for model complexity or for testing several mass scales. A single disturbed galaxy can contain two flows. We cannot reject either an extended source or a pair.

Training uses 21–22 October 2025 and scoring uses 24–25 October. The line centers, field and all nights had already been inspected. The outer and inner RMS columns are measured in different observables. Compare down each column only. [Grid initialization](grid.csv) retains an unconverged trial for transparency. All reported final arc and joint fits met the numerical stopping criteria. Local optimization cannot exclude other solutions.

## Priority and scope

* [Euclid Q1 Fig. 8b](https://arxiv.org/pdf/2503.15330v1#page=10) already calls attention to the lensed spiral. The [ECLIPSE candidate tables](https://arxiv.org/pdf/2611.20166) contain no matching J0411−4819 entry. The [existing survey review](../catalog/) covers the known lens, older arcs, SIMBAD, NED, Legacy, and earlier spectra. The VizieR table gives a foreground redshift of 0.419479. We could not retrieve its individual GMOS spectrum from the CDS file links, so it supplies no independent test of the inner gas here.
* [Supplementary queries](literature.csv) recovered SPT-GMOS by the foreground galaxy alias. The targeted INSPIRE searches did not locate the paired redshift. OpenAlex returned HTTP 429. This leaves coverage gaps. We found no explicit earlier paired measurement and make no priority guarantee.
* We checked [2,272 Markdown files](skydex.csv) at [SkyDex cb371266](https://github.com/macrogrants/skydex/tree/cb371266b6e478f4d660b5ddba67adc74f955b47) for textual matches. Keyword hits included unrelated coordinate fragments and dates. GitHub PR searches for J0411, 0411-4819, 116.28YT, 62.7961 and SPT-CLJ0411 returned no match. The [SkyDex guide](https://github.com/macrogrants/skydex/blob/cb371266b6e478f4d660b5ddba67adc74f955b47/report-astro-discovery.md) recognizes links between existing observations. [An existing spectroscopy example](https://skydex.org/euclid-dr1-four-dspl-nisp-redshifts) reports redshifts for known systems. That example and the checker do not guarantee acceptance.
* The [current checker](checker.md) found no internal match across 1,320 entries. Its SIMBAD and NED calls failed, among other unavailable services. A [direct SIMBAD search](catalog_queries.csv) returned [11 records](catalog_hits.csv), including the previously reported foreground lens. NED returned 503 on refresh. The [42-row NED snapshot](ned_snapshot.csv) comes from the earlier successful query on the same day, checked against the SHA-256 in the [catalog request log](../catalog/requests.csv). Neither list shows a z ≈ 0.9219 identification at A or B.
* Before filing, refresh the catalog, literature and open-PR checks on the submission date. To reopen the lens claim, test multiple resolved knots with independent mass constraints and predicted parity and velocities. High-resolution imaging with foreground subtraction and a second resolved emission line would be especially useful.

## Reproduction

Use the [candidate environment](../../../findings/spt0411-inner/skydex/findings/code/muse-spt0411-inner/requirements.txt) with Python 3.12. Run from this directory. The standalone candidate includes its own spectrum and fixed-model checks. The full analysis below also needs the Astro repository.

```sh
python3 verify.py
sh run.sh
```

The first command checks committed results offline. The second downloads ESO cutouts when absent, regenerates the fits and overwrites the corresponding tables and exported lens cases. Run in a scratch checkout for comparisons. It uses the [E-MILES templates](https://github.com/micappe/ppxf_data) from the pPXF data repository, verified by SHA-256. The fits use nonnegative mixtures of 16 templates with a low-order continuum, Gaussian broadening, a nominal 2.6 Å instrument width, iterative clipping and a single approximate velocity step per window. They do not use a fully dynamical stellar model. The final script independently scores the fixed coefficients on later oxygen cutouts. The live literature searches are optional and can change.
