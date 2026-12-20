## skydex check summary

### `findings/muse-spt0411-inner.md` (`id: muse-spt0411-inner`, `kind: Spatially resolved gas redshift and candidate association`, `sha256:a12afc1378137897…`)

| Check | Result | Detail |
| --- | --- | --- |
| Internal skydex dedup | **CLEAR** | 0 matches across 1320 existing finding(s) |
| Viewer schema | **CLEAR** | `viewer: figure` validated for `skydex.org/muse-spt0411-inner` |
| Code & calculations | **CLEAR** | 25 file(s) attached (714 KB total) |
| UAT topics | **CLEAR** | `Spectroscopy` (1558), `Galaxy clusters` (584), `Gravitational lensing` (670) |
| Readability (advisory) | **OK** | 418 words |
| SIMBAD (host / object class) | **UNAVAILABLE** | SIMBAD timeout/error: HTTP Error 404: Not Found |
| Gaia DR3 (all-sky star / blend) | **UNAVAILABLE** | Gaia DR3 timeout/error: The read operation timed out |
| Gaia DR4 BH candidates (126) | **CLEAR** | 0 of 126 Gaia DR4 BH candidates (`gaiadr4.bh_two_body_orbit`) within 20" |
| Gaia DR3 & DR4 NSS orbits | **CLEAR** | 0 Gaia DR3/DR4 NSS two-body orbits within 15" |
| Gaia DR4 exoplanets (9,595) | **UNAVAILABLE** | Gaia DR4 exoplanets TAP error: The read operation timed out |
| NASA Exoplanet Archive | **CLEAR** | 0 confirmed exoplanets within 30" |
| AAVSO VSX (variable stars) | **UNAVAILABLE** | VizieR VSX timeout/error: HTTP Error 404: Not Found |
| ALeRCE / ZTF (transients/alerts) | **CLEAR** | 0 ZTF/ALeRCE alert objects within 15" |
| NED (extragalactic / lenses / AGN) | **UNAVAILABLE** | NED timeout/error: The read operation timed out |
| Literature (OpenAlex / arXiv) | **SKIPPED** | no standard catalog designation in `identifiers` to search |
| IMCCE SkyBoT (Solar System at epoch) | **SKIPPED** | stationary entry (`moving: false`) |

> **Scope note:** External checks above are advisory context only (never hard-fail CI). `HOST_CATALOGUED` means the host star is in the survey catalogue as expected, not that the claimed companion or phenomenon was already reported. Automated queries cover only the specific catalogues listed in this table (they do not exhaustively search full-text papers under alternate designations or unpublished survey queues); domain-specific checks belong in `known_check:`.

- **Data / code receipt** `findings/assets/muse-spt0411-inner/field.webp` — `sha256:d528c2de30f34fac…`
- **Data / code receipt** `findings/assets/muse-spt0411-inner/spectra.webp` — `sha256:d1f61839b93b7070…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/alignment.csv` — `sha256:ebcbf0c359abc615…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/archive.py` — `sha256:a3b7560452a80c52…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/continuum.csv` — `sha256:54ccd2ad54b48d0f…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/controls.csv` — `sha256:8b2e1a5bc41c0481…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/coordinates.csv` — `sha256:a44b4938cd7d394e…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/counter.csv` — `sha256:678989317fa95b8a…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/discovery.csv` — `sha256:f1e6c96da44f469b…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/figure.py` — `sha256:83c00c0eac3d121d…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/geometry.csv` — `sha256:d33da98dc25d8b2e…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/geometry.py` — `sha256:c3d22f04eceb23a9…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/inputs.csv` — `sha256:3a1365580dc859cf…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/lens_cases.csv` — `sha256:39746595944d77fd…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/lens_check.py` — `sha256:3a246152ebaf0544…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/measure.py` — `sha256:d08e2db6f76c91fd…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/methods.txt` — `sha256:d1f73590f3716dd5…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/oxygen.csv` — `sha256:5783ec344eaae907…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/pairing.csv` — `sha256:f5266eeb6eb1eb01…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/parity.csv` — `sha256:0e3e9a860cbefcda…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/peaks.csv` — `sha256:30897d1b01ebda72…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/requirements.txt` — `sha256:a82684feaf31c5e4…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/results.csv` — `sha256:b27614e73577cd8c…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/selection.csv` — `sha256:523a605cc0526fff…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/sensitivity.csv` — `sha256:1baea5cdf024a6aa…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/spectra.csv` — `sha256:046ccf5f600e3c1c…`
- **Data / code receipt** `findings/code/muse-spt0411-inner/verify.py` — `sha256:cbdaf311257f8594…`
