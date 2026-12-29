# Redshift measurements at known positions

[← Research](../../) · [Catalog comparisons](matches.csv) · [Coverage of the additional MUSE observation](coverage.csv)

These positions are already cataloged. No matching earlier spectroscopic measurement surfaced in the searches recorded here. The comparison is incomplete. Some rows list distant neighbors, whose redshifts apply only to those neighbors.

| Case and position in degrees | Evidence | What to resolve |
|---|---|---|
| **J0148 F200W 5201** · 27.166057, +6.013396 | Oxygen, neon and Hγ support z ≈ 1.0913. The 2010 [Hubble Source Catalog](https://catalogs.mast.stsci.edu/hsc/) entry 89173818 lies 0.092″ from Webb. | Seek [O III] near 1.047 µm in separate spectroscopy. MUSE observation 3383187 has no usable oxygen pixels here. |
| **COOL J0335 foreground** · 53.770215, −19.464430 | Hα, Hβ and [N II] place DR10 0538m195-2311 near z ≈ 0.2601 in three exposure groups. | Check earlier spectroscopy under DR11 0538m195-1628 too. This is distinct from the published z ≈ 5.04 lensed source. |
| **COOL J0542 foreground** · 85.738838, −21.424659 | Oxygen emission near DR11 0857m215-7883 gives z ≈ 0.4003–0.4004 depending on aperture. | Fit the neighboring light jointly, accounting for wavelength-dependent registration, before assigning a redshift to a particular galaxy. |

![MUSE line maps and NIRCam images of 5201, with split spectra](5201/evidence.png)

For 5201, the [fixed test](5201/protocol.md) used [seven blocks](5201/inputs.csv) in two groups. [Ne III] and Hγ pass the primary comparison in both. Hγ weakens in an alternate aperture and Hδ fails the split criterion. See the [line scores](5201/scores.csv) and [centroids](5201/fits.csv). The [observed light profile](5201/radius.csv) gives roughly 0.19″ for half the light inside 0.6″ in both Webb bands. No intrinsic radius, lens correction or AGN classification follows.

For the two COOL sources, use the [identifiers](cool/identifiers.csv), [observations](cool/raw.csv), [centroids](cool/centroids.csv) and [J0335 competing-source tests](cool/templates.csv). Cite the imaging catalogs in any follow-up.
