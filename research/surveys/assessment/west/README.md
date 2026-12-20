# J0224 west matches the reported emitter LE3

18 December 2026 UTC · **Shelve the [original candidate](../../../archive/j0224-gas/). Keep the independent measurements in research.** [Review of all 15 drafts](../) · [Discovery data](../../../repeat-ifu/) · [Timeline and data sources](timeline.md) · [PDF](timeline.pdf) · [Replay](#search-limits-and-replay)

Webb sees a compact concentration of glowing gas about 9.5 kiloparsecs west of the quasar in projection. Two observing programs place the strongest oxygen line at nearly the same velocity as the quasar. A small galaxy forming stars could produce these lines. So could gas illuminated by the quasar. Neither the true three-dimensional separation nor a distinct stellar host has been established.

**Identity.** [Prieto-Jiménez et al., GA-NIFS, arXiv:2612.28618v1](https://arxiv.org/abs/2612.28618v1) describe this emitter in §4.4.2, [Fig. 10](https://arxiv.org/pdf/2612.28618v1#page=12), Fig. 11 and Table D.1. Their pink LE3 aperture lies about 1.7″ west and slightly north of J0224. They report 9.6 kpc in projection, −37 ± 6 km/s relative to the quasar, [O III], Hβ and Hα, with no [N II] detection. Our position, redshift and line pattern match. This identification uses the figure and spectroscopy. The paper gives no precise coordinates for our crossmatch. The authors also mention possible emission east of LE3. The authors submitted the preprint to arXiv on 17 December, the date of our initial work. We make no discovery priority claim.

**SkyDex.** [Merged PR #2166](https://github.com/macrogrants/skydex/pull/2166) concerns a possible superposition in SPT J0411 near RA 62.80319°, Dec −48.31679°, roughly 17.9° away. Our J0224 aperture is RA 36.10992°, Dec −47.19147°. [SkyDex snapshot](sky.csv) found zero entries within one arcminute among 1,179 parsed positions across 1,455 Markdown files. Some files lack coordinates. Searches of PR titles and bodies for J0224, J0224-4711, jw04691, 6.5211 and 2612.28618 returned no hits. The literature match rules out presenting the original peak as new regardless of the SkyDex search.

**What this work adds.** The preprint uses program 4528. Our 4691 observations independently recover LE3 and excess oxygen on its eastern side. A confirmation could be described as such on SkyDex. The original draft would repeat a reported identification and our additional data do not settle the nature of the gas. Under our significance standard there is no submission to queue. Reopen with a separately resolved stellar counterpart, distinct kinematics in multiple lines, or a reproducible flux comparison with the authors' precise aperture and reduction.

![Two independent JWST maps and spectra](west.png)

## How well does the signal repeat?

| Fixed measurement | Program 4691 | Program 4528 |
|---|---:|---:|
| Visit start, UTC | 30 Sep 2024 | 11 Oct 2024 |
| [Position west, north](../../../repeat-ifu/gas.csv) | 1.702″, 0.060″ | 1.710″, 0.062″ |
| [O III] λ5008 redshift, 0.20″ radius | 6.52131 | 6.52111 |
| Velocity relative to z = 6.5222 | −35.6 km/s | −43.5 km/s |
| Observed FWHM | 160 km/s | 154 km/s |
| Oxygen flux, 0.20″ radius | 2.42 ± 0.19 | 2.40 ± 0.15 |
| Oxygen flux, 0.30″ radius | 3.34 ± 0.36 | 3.54 ± 0.34 |
| Usable individual exposures positive / tested | 8 / 8 | 13 / 13 |
| Above three local noise estimates | 8 | 11 |

Units of flux are 10⁻¹⁸ erg s⁻¹ cm⁻². [Full cubes](downloads.csv) match the original science-array hashes. We retained finite science and positive errors, positive weight, and no DO_NOT_USE flag. Apertures were fixed relative to the quasar continuum at 1.705″ west and 0.061″ north, with no recentering on lines. Integrate ±185 km/s around z = 6.52109 and subtract local continuum. Multiply MJy/sr by the FITS pixel solid angle and channel bandwidth in Hz. Quoted noise uses the larger of propagated pipeline errors and scatter in translated windows through the same pixels. These are descriptive contrasts. Neighboring samples are correlated, the target was selected previously and flux calibration and aperture losses are additional uncertainties.

[Line tests](lines.csv) cover 12 transitions, four radii and two alternative backgrounds. Scaled nuclear subtraction and local annulus subtraction both preserve the main line. In the 0.20″ aperture the weak oxygen line, Hβ and Hα exceed three local scatters in both visits. The later Balmer signals drop below three with annulus subtraction. No stable [N II], [S II], [O I], He II, [Ne III], Hγ or temperature-sensitive [O III] λ4364 detection emerged. The line ratios allow star formation but do not uniquely identify the ionizing source. [Gaussian fits](gauss.csv) use injected lines in adjacent spectral windows for noise checks. The two widths are observed values and should not be equated with intrinsic motion.

[Individual detector files](exposures.csv) represent 22 exposures, each with two detectors. [Dither tests](dithers.csv) drop one 4691 exposure at the main oxygen position for insufficient coverage. Dithers are constituents of the two cubes. [Offset sky and shutter imprint controls](blanks.csv) give no comparable 5008 or Hα excess in the tested apertures. The blank fields test comparable positions in the reconstructed frames. [Earlier simulations](../../../repeat-ifu/velocity.md) did not establish intrinsic size or rotation. The apparent blue-to-red axis changes by 14° as the aperture orientation changes by 16°.

### Unresolved flux discrepancy

Table D.1 of the preprint lists **40.9 ± 3.3** for LE3 in the same stated flux units. Our 0.30″ radius, close to the plotted aperture, gives about **3.5**. Their Fig. 11 appears to peak near 1.3 × 10⁻¹⁹ erg s⁻¹ cm⁻² Å⁻¹. If this is per observed Å, a Gaussian of their stated 200 km/s width at 37,667 Å integrates to about 3.5 × 10⁻¹⁸. This is a visual consistency check only. Their custom 0.05″ sampling, quasar removal, flux convention and exact extraction differ from our public 0.10″ cubes. We cannot establish the origin of the discrepancy or a correction. Do not infer a star formation rate, variability or a publication error from it.

## Is there another object just east of LE3?

The [flank test](flanks.csv) sees λ5008 at 1.305″ west of the quasar in both visits, about 0.40″ toward the quasar from LE3. Oxygen is positive in 22 of 22 separate exposures there. The authors had already flagged possible eastern emission. Their text does not give its coordinates. This aperture probes that direction without assuming it is exactly their feature.

* [Spatial and velocity tests](structure.csv) find excess oxygen above an empirical point-source model. The patch fails to outshine the intervening emission with the same spatial weights. Its fitted velocity differs from LE3 by only about 9 and 22 km/s, comparable to the errors. The Hα profile is unstable.
* [Cross-visit models](models.csv) fit a core plus elongated gas and compare predictions with and without an extra compact patch in the other visit. For 0.18–0.24″ blur, the extra component reduces squared oxygen residuals by 7–21%. A [more flexible ridge](flex.csv) with adjustable centroid and thickness changes this to −1.7% through +11%. One prediction gets worse. Neither the weak doublet member nor Hα gives consistent independent support for a separate peak.
* Blank-window injections test sensitivity conditional on the fitted models. Both visits informed the exploratory geometry, so this is not a blind discovery test. The westernmost flank at 2.105–2.305″ lacks adequate repeat coverage. No extra galaxy can be claimed on either side.

## Other instruments

| Evidence | Result |
|---|---|
| [NIRCam ASPIRE grism](../../../repeat-ifu/slitless/) | Six dithers in one 2022 visit. Registered oxygen contrasts are 5.35 overall and 4.36 and 1.06 in the fixed halves. The second half misses the original threshold of 2. [All subsets](subsets.csv) give 17 of 20 triples above 2. [Post-registration injections](sensitivity.csv) return 16 of 19 above 2 in the last half. These overlapping tests do not replace the split. |
| [NIRCam continuum](continuum.csv) | Omitting one reference star at a time leaves a weak excess in F115W and F200W. It depends on aperture, the quasar spike crosses the site and F356W changes sign with the template. No robust stellar detection at the eastern patch. |
| [ALMA](radio.csv) | Three independent [C II] projects give fitted contrasts +1.42, +1.43 and −0.86. Five windows are partitioned to avoid counting overlaps twice. CO(3–2) gives +0.78 in a 2.71″ beam, too broad to cleanly separate the quasar. No three-scatter detection in 16 continuum maps. These point-source tests use a two-beam fit, ring background and empirical controls. Extended gas can be missed. The fifth project in the [inventory](catalogs.csv), 2025.1.00805.S, lists release on 13 November 2027. |
| [VLT/MUSE](lyman.csv) | Five exposures, one from 2020 and four from 2023. No positive three-scatter Lyα signal at offsets 0, +250, +500 or +750 km/s, using a continuum template or the opposite side of the quasar. [Combined results](lymanstack.csv) are relative to surrounding emission. Absorption can suppress Lyα. |
| [Gemini South](gmos.csv) | Four GMOS spectra at PA 90°. Relative west-minus-east test using the continuum trace and OH features matched to the MUSE sky variance, with correlations near 0.92. No repeatable positive Lyα excess. This is an approximate, unfluxed check. The 16 [Flamingos-2 spectra](slits.csv) at PA 328.77° miss the offset in a centered narrow slit. |
| [VLT/X-shooter](trace.csv) | Seven [two-dimensional spectra](aux.csv). Two nominal 0.9″ slits intersect the position for a quasar-centered slit. Check both spatial signs and air/vacuum conventions. A +250 km/s excess in one direction depends on [extraction weights](robustness.csv). After comparison with [flanking rows](localized.csv) 0.70″ either side, that excess falls below two local scatters in both slits. A broad residual near the quasar cannot be assigned to LE3. |

## Search limits and replay

[MAST and INSPIRE](downloads.csv) · [arXiv, Crossref and data repositories](other.csv) · [Preprint receipts](priority.csv) · [Catalogs](catalogs.csv) · [NED retry](links.csv) · [Footprints](archive.csv) · [Further searches](finalsearch.csv) · [ESO slit retry](retry.csv)

SIMBAD and NED return VDES J0224−4711. VizieR Harvard VII/292 and VII/294 return counterparts about 1.7″ from our aperture at the quasar. No separate match was established for LE3 in those checks. The primary CDS endpoints failed here. VizieR keyword lookups did not resolve an ASPIRE or Q-IFU object list. OpenAlex was rate-limited, CADC was unavailable and one Crossref query was rate-limited. The successful preprint and program checks outweigh these catalog gaps for identification. No claim of complete archive coverage or first detection is warranted.

Run `python research/assessment/west/verify.py` for offline checks. For a full replay use a scratch checkout with Python 3.12, NumPy, SciPy, Astropy, Matplotlib, requests and pdftotext. Populate the [existing caches](../../../repeat-ifu/replay.md) for repeat-ifu and j0224-grism. Run `bash research/assessment/west/replay.sh fetch` from the repo root. Omit `fetch` to use cached products. Set WEST_CACHE to a scratch directory and optionally U to a SkyDex checkout containing the pinned revision. Public data and search results can change. Keep historical receipts when comparing reruns. Failed direct and cutout X-shooter downloads are preserved as logs. The replay uses working one-dimensional SODA and ancillary file routes. No bulk FITS files belong in the submission queue.

Data from JWST programs 4691, 4528 and 2078 via MAST, ALMA, ESO and Gemini South GS-2016B-FT-8. Analysis assisted by OpenAI Codex.
