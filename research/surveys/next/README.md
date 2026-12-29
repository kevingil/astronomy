# Next searches • 16 December 2026

[← Research](../../) · [Earlier decisions](../../REGISTER.md) · [Archive queries](queries.csv) · [Prior work](papers.csv)

**Start with the ALMA UDS16442 field for novelty and the second SPT pointing for a better chance of measuring a redshift.** The names below identify telescope pointings. None is a new detection. The purpose is to find previously unreported sources away from the named targets.

## 1. Look for carbon monoxide away from ALMA's primary targets

We previously checked ALMA at selected quasar positions. The register has no blind search for unrelated 3 mm emission across these two fields. Both are from [CONDOR, project 2024.1.00100.L](https://almascience.eso.org/aq/?projectCode=2024.1.00100.L). The primary targets are already known.

| Field center in degrees | Archive exposure | Webb products whose footprints intersect a 30″ search circle |
|---|---:|---|
| [UDS16442](UDS16442.csv) · 34.336700, −5.221070 | 9.15 h | 32 NIRCam, 49 NIRSpec MSA and 2 MIRI |
| [UDS28473](UDS28473.csv) · 34.422382, −5.181045 | 6.30 h | 53 NIRCam, 54 NIRSpec MSA and 6 MIRI |

The [ALMA records](alma.csv) list frequency windows, release dates and member IDs. We counted the repeated spectral-window entries once per member. The Webb counts describe intersecting products. Several can come from the same observation, and slit geometry still needs checking.

1. Start with UDS16442. Mask the known target, primary-beam edges and poor channels. Fix the sensitivity region and line widths before searching the cube. Search positive and inverted cubes with identical filters. Measure recovery by injecting sources of different widths and offsets.
2. Reject sidelobes and continuum-subtraction residuals. Check distinct execution blocks separately when available. A new reduction of the same visibilities cannot supply an independent observation.
3. Check all aliases and published line catalogs, including the CONDOR target lists. Register each surviving position on the [Webb images](https://mast.stsci.edu/portal/Mashup/Clients/Mast/Portal.html). Verify the actual NIRSpec shutter and wavelength coverage before testing another transition.
4. Keep multiple line identifications open. For example, **a hypothetical line at 96 GHz** would imply z ≈ 1.40 for CO(2–1) or 2.60 for CO(3–2). The corresponding [O III] 5008 predictions are about 1.20 or 1.80 µm. A single millimeter line cannot decide between them. Require a second line or independent spectrum for a distance.

## 2. Search the neighboring MUSE field before interpreting arcs

Our earlier inventory included these fields. The [cluster search](../../sources.csv) concentrated on other pointings. We checked the actual headers and small central samples for 16 public MUSE products. Each returned finite pixels in the sampled 7480–7520 Å window. Full spatial and spectral coverage, local depth and registration still require testing.

| First pass | Center in degrees | Independent inputs to check |
|---|---|---|
| **SPT-CLJ0411−4819, northeast pointing** | 62.814926, −48.315190 | Four observing blocks on three UTC dates, eight raw exposures. Discover with 4468235 and 4468238. Reserve 4468241 and 4468244 from the last night. |
| SPT-CLJ0411−4819, central pointing | 62.798511, −48.327225 | Four blocks on four dates. Use the previously studied central arc as a recovery test. |
| ACT-CLJ0414.2−4612 | 63.547849, −46.208236 | Five products from four blocks on two dates. Two files share block 4468206. Keep them together. |

[Euclid DR1, Table 1](https://arxiv.org/pdf/2611.15891) already places the SPT deflector at z ≈ 0.424 and the prominent arc at z ≈ 1.771. The [Euclid Q1 cluster catalog](https://arxiv.org/abs/2503.15330) includes ACT. Cross-match published image positions and redshifts first. Look for **additional emission-line sources**. A nearby arc alone does not establish lensing.

Use a blind search for [O II], Hβ and both [O III] lines over roughly 0.28 < z < 0.85, where all four fall within the nominal MUSE range. Mask sky lines and check actual throughput. For higher redshifts, keep isolated, asymmetric Lyα candidates separate and actively test a lower-redshift oxygen doublet. Register against the central field, reserve a night and keep all negative peaks. Apply the [line and lens tests](../../../skills/emission-line-vet/SKILL.md) before claiming a separate object.

## 3. Try a different object class

**Planetary nebulae in the outskirts of FCC 120** offer a small, nearby pilot in Fornax. This would use oxygen and hydrogen to find individual compact nebulae instead of assigning distant galaxy redshifts. Two products at 53.3945°, −36.5995° have the same block number (4424233) but different dates and six distinct raw exposures. The third points elsewhere. First measure the local velocity from the galaxy, then look for unresolved [O III] peaks at consistent velocities. Check Hα, [N II], [S II], continuum and earlier Fornax catalogs to eliminate compact H II regions, remnants and background galaxies. Host membership would give a conditional distance.

**Untested in the register** are a blind neutral-hydrogen search in [WALLABY](https://wallaby-survey.org/) cubes and a dedicated search for compact nebulae in the FCC 120 data. HI clouds can lack visible stars. Exclude cataloged detections, tidal debris, beam contamination and processing artifacts before suggesting a galaxy. No WALLABY cubes were inspected in this review.

## How we chose these fields

- [SkyDex snapshot](https://github.com/macrogrants/skydex/tree/c431f3a7d9757d01c8c4bef598348cbb4648c8eb/findings) covered 1,255 top-level pages, 10 marked withdrawn. Among 1,245 remaining pages, 110 mentioned MUSE, 22 ALMA and 8 the planetary-nebula search terms anywhere in the text. None matched the tested field strings. The [file list and flags](skydex.csv) and [patterns](landscape.py) document what was counted. Mentions overlap, aliases can be missed and this measures SkyDex activity only. It does not measure scientific novelty or yield.
- ESO returned 212 MUSE records for the stated release and exposure limits. The [selected inputs](muse.csv) exclude combined products. Each row records the actual cutout URL, content hash, finite fraction and contributing raw filenames. ALMA returned 330 Band 3 cube records in a different release window. This is a targeted shortlist, not an exhaustive ranking of all observations.
- [Literature requests](searches.csv) cover selected names and project IDs. Review the [matching papers](papers.csv), recent releases, aliases, coordinates and machine-readable tables before promoting any object. A missing keyword is insufficient.
- To refresh, run `python inventory.py`, `python prior.py` and `python landscape.py c431f3a7d9757d01c8c4bef598348cbb4648c8eb` from this folder in a scratch copy. These use Python 3.12, requests, NumPy, Astropy, PyYAML and read access through GitHub CLI. The last script accepts a local SkyDex checkout as a second argument and verifies each Git blob. Without it, it downloads the Markdown files. The scripts overwrite snapshot tables.
