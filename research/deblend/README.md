# SPT J0411 · separating superposed light

**[Updated identification check](../spt-ne/perimeter/priority/field/epochs/)** · Euclid Q1 contains separate detections of 242, 84 and 89. Earlier reports describe the search before the frame catalogs were inspected. Prior spectroscopy remains a separate question.

[Secondary peaks in the two SPT fields](segments/) · 61 positions with repeat lines, 13 with localized emission. Includes the Roman footprint and southern catalog checks for peak 242.

[Two-page report](plume.pdf) · [Protocol](protocol.md) · [Early predictions](NE-trials.csv) · [Later observations](NE-results.csv) · [Audit](check.py)

**Resolved ionized gas at z ≈ 0.431. Discovery priority and physical identity remain open.** The strongest follow-up in this pass concerns the earlier [northeast 14 and 236](../surveys/ab/muse/) association. This is a measurement of an extended structure. A separate new galaxy is unproven.

![Southern extension in independent MUSE blocks, profiles and velocities](plume.png)

The cross is WISEA J041115.33−481837.8 at the direct VIS position (62.813832°, −48.310491°). The blue circle marks a separate projection near catalog source DR11 0626m482-10857. The dashed tracks bound the main [aperture](track.md). The 11″ bin is about 64 projected kpc from the center. With Planck18 the luminosity distance is 2.447 Gpc and the scale 5.79 kpc per arcsecond at z = 0.431. These are cosmological estimates for the gas. The 13″ bin includes another galaxy. Interpreting this as the length of one continuous tail is unsafe.

## Evidence and alternatives

* The [line profiles](profiles.csv) use a local continuum and subtract the median at the same projected radius across [24 directions](rotations.csv). The two oxygen lines share a fitted velocity and width with a free 3729/3726 ratio of 0.35–1.55. Several fits hit the upper ratio bound. The oxygen velocity changes from −15 to −193 km/s in the first pair of blocks and from −10 to −222 in the second between 3″ and 11″, relative to z = 0.431. [Fixed ratios and varied directions](robust.csv) all retain a shift exceeding 110 km/s. Absolute velocities depend on the adopted zero point. The unmasked Hβ profile also shifts blueward.
* The inner [transverse widths](widths.csv) are larger than the field reference in all four blocks. These are observed Gaussian widths across the selected strip. The outer fits are sensitive to source overlap and the fitting range. The comparison object is VIS peak 0, a compact DR11 point source. A single symmetric seeing profile and scattered nuclear light do not readily explain the length, width and velocity trend together.
* With [compact sources masked](masked.csv) at 0.75″ and 1.1″ around VIS peaks above 20 field scales, [O II] and Hβ have the largest positive matched amplitudes in the plume direction in both groups, both masks and both 3–7″ and 7–11″ bins. This uses the descriptive velocities of −60 and −155 km/s, with no claim of a blind p-value. Fitted outer velocities are more sensitive to masking. [Other lines](support.csv) support the inner extension. Outer Hγ fails in both groups. [O III] 4959 is weak outside. Results use the same spectra throughout. See the [additional checks](support.md).
* In the far bin, [source 41](stamps.csv) matches DR11 0626m482-10835. Its [stellar template fits](absorption.csv) agree at z ≈ 0.4294–0.4296 and [oxygen emission](extraction.csv) is near 0.4294. A bridge between two galaxies, a projected sequence of separate emitters and material stripped from a galaxy remain plausible. The nearby [previously reported high-ionization nucleus](../spt-ne/uv/) complicates any assignment of the ionizing source.
* The visual reference for [the side knot and the full field](wide.png) uses simple channel sums. The plume [figure](plume.png) uses those images. Velocity fits instead use the native air wavelength calibration. The two later blocks share one date. Earlier data are from October 25 and 30, 2025. No independent confirmation by another spectrograph is claimed.

## Peak 89

[Optical profile and stellar follow-up](peak89/) · [One-page brief](peak89/peak89.pdf)

![Nearby Euclid sources in the visible and infrared](stamps.png)

Peak IDs are local to this search. The compact source at **62.814962°, −48.313324°** lies 1.45″ from the closest entry in the existing [comparison table](../surveys/ab/catalog/catalog.csv) and 1.58″ from the closest primary DR11 position in the brick. VIS widths vary with background from about 0.22″ to 0.25″. The source is present in H. It sits on the plume. A joint Gaussian extraction at 0.43″ dispersion gives [O II] velocities near −159 and −177 km/s in the two groups, while Hβ is unstable and the aperture-only extraction changes the inferred velocity. The [stellar cross-correlation](absorb.md) does not repeat. Template 023 prefers z = 0.6184 in the first sample and ≈0.431 in the second. Template 024 prefers 0.6188 then 0.2046. It is unsafe to assign the gas redshift to this light peak. Source 78, shown beside it, has a stronger template 024 match at 0.7766 and coincident oxygen lines for that different redshift. These fields can contain unrelated sources along the same sightline.

## Full search

[Positions](NE-positions.csv) · [Central field positions](SW-positions.csv) · [Central predictions](SW-trials.csv) · [Central tests](SW-results.csv) · [Map associations](features.csv)

| Pointing | Tested VIS peaks | Clear by 0.65″ | Positive trials there | Repeated | Reversed trials there | Repeated |
|---|---:|---:|---:|---:|---:|---:|
| Northeast | 308 | 98 | 31 | 28 | 30 | 20 |
| Central, SW | 279 | 77 | 6 | 3 | 1 | 0 |

The clearance criterion uses only the compiled field table and one Legacy DR11 primary brick. Positions are direct VIS peaks. Neighbor positions in the simultaneous fit are direct VIS peaks within 2.4″. Both signs use the [same selection code](testlines.py). Of the 175 flagged positions, 152 had finite spectra in at least 85% of channels in both early blocks. The raw counts include incomplete edge positions. The 31 positive repeats at 21 positions group into the four associations below. A single optical position can contain more than one redshift. Reversed trials can reproduce part of a bright source when projected with negative weights. Reported contrasts are empirical, without Gaussian probability calibration.

![Three northeast redshifts and the central arc in early and later observations](features.png)

Cyan circles are flagged positions. Green crosses show VIS peaks near the comparison catalog. The foreground z ≈ 0.262 galaxy has ring-like hydrogen emission. [Sector fits](annulus.csv) give a velocity change from about −126 to +168 km/s with position angle, consistent with rotation. Central Hβ absorption and the different nitrogen profile limit interpretation of the apparent hole. The z ≈ 0.409 gas overlaps the foreground disk. The SW group coincides with the [previously discussed arc region](../surveys/ab/decision/). See also the [line comparison](tracers.png).

## Prior checks and reproduction

[INSPIRE searches](queries.csv) · [Other aliases](alias-queries.csv) · [Titles](aliases.csv) · [Catalog requests](counterpart-queries.csv) · [Spectrum searches](spectra.csv) · [Retries](retried.csv) · [Template provenance](templates.csv)

Earlier searches already listed the host and the gas. Additional searches checked host and cluster aliases, the MUSE program, sky coordinates and stripping terminology. The saved ESO bibliography response to a program search reported no results. The cluster query returned 20 records, but the targeted phrases yielded no secure earlier plume identification. INSPIRE coverage is incomplete. The SIMBAD cone returned one cluster entry. The ALMA query returned no cubes at the tested point. Fresh VizieR transfers ended prematurely. Fresh NED, ESO and alternate SIMBAD requests failed. Failed requests are not exclusions. The [file-name check](prior-paths.csv) in a previously cached skydex tree has limited coverage. No priority claim follows from these searches.

Run `python check.py` offline. The project environment and cached northeast and central raw cubes, catalog tables and VIS/H mosaics are needed to regenerate results. From here run positions.py, project.py, testlines.py, maps.py, layers.py, lineshow.py, large.py, track.py, robust.py, bridge.py, transverse.py, annulus.py, knots.py, stamp.py, localfit.py, templates.py, absorb.py, plume.py and brief.py. Literature and footprint lookups use literature.py, priority.py, spectra.py and recheck.py. The [frozen manifest](freeze.sha256) applies only to the joint discovery predictions. All spatial follow-ups are exploratory.
