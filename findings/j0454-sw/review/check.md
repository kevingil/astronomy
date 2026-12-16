## skydex check summary

### `findings/jwst-j0454-sw.md` (`id: jwst-j0454-sw`, `kind: Compact emission-line source`, `sha256:2948ef4988bfcca3…`)

| Check | Result | Detail |
| --- | --- | --- |
| Internal skydex dedup | **CLEAR** | 0 matches across 1255 existing finding(s) |
| Viewer schema | **CLEAR** | `viewer: figure` validated for `skydex.org/jwst-j0454-sw` |
| Code & calculations | **CLEAR** | 35 file(s) attached (337 KB total) |
| SIMBAD (host / object class) | **MATCH_FOUND** | VDES J0454-4448 (QSO) @ 1.8" |
| Gaia DR3 (all-sky star / blend) | **CLEAR** | 0 Gaia DR3 sources within 15" |
| Gaia DR4 BH candidates (126) | **CLEAR** | 0 of 126 Gaia DR4 BH candidates (`gaiadr4.bh_two_body_orbit`) within 20" |
| Gaia DR3 & DR4 NSS orbits | **CLEAR** | 0 Gaia DR3/DR4 NSS two-body orbits within 15" |
| Gaia DR4 exoplanets (9,595) | **CLEAR** | 0 Gaia DR4 sources / exoplanet candidates within 15" |
| NASA Exoplanet Archive | **CLEAR** | 0 confirmed exoplanets within 30" |
| AAVSO VSX (variable stars) | **UNAVAILABLE** | VizieR VSX timeout/error: HTTP Error 404: Not Found |
| ALeRCE / ZTF (transients/alerts) | **CLEAR** | 0 ZTF/ALeRCE alert objects within 15" |
| NED (extragalactic / lenses / AGN) | **UNAVAILABLE** | NED timeout/error: HTTP Error 503: Service Unavailable |
| Literature (OpenAlex / arXiv) | **SKIPPED** | no standard catalog designation in `identifiers` to search |
| IMCCE SkyBoT (Solar System at epoch) | **SKIPPED** | stationary entry (`moving: false`) |

> **Scope note:** External checks above are advisory context only (never hard-fail CI). `HOST_CATALOGUED` means the host star is in the survey catalogue as expected, not that the claimed companion or phenomenon was already reported. Automated queries cover only the specific catalogues listed in this table (they do not exhaustively search full-text papers under alternate designations or unpublished survey queues); domain-specific checks belong in `known_check:`.

- **Data / code receipt** `findings/assets/jwst-j0454-sw/oxygen.png` — `sha256:94d20d38c8f1494a…`
- **Data / code receipt** `findings/assets/jwst-j0454-sw/sky.png` — `sha256:01fbb7d4baec3abc…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/apertures.csv` — `sha256:4b998929356aef54…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/archive.py` — `sha256:80bc58582c18c4c6…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/atlas.py` — `sha256:bb262b562cdf7727…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/centers.csv` — `sha256:431cacab5d36e85b…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/confirm.py` — `sha256:9360362812cc21c1…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/controls.csv` — `sha256:8b1fe45cc93b6e4c…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/counts.csv` — `sha256:e007358fc574d904…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/detector-requirements.txt` — `sha256:0306cafbd3ea7303…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/detector.csv` — `sha256:d7250962a0e6eee0…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/detector.py` — `sha256:39db3724a76169e2…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/dither.py` — `sha256:a501eb8922248437…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/doublet.csv` — `sha256:473f2832551bd6ac…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/fits.csv` — `sha256:4d43d6f47e78de68…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/glare.csv` — `sha256:5c39a89eb57eda00…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/glare.py` — `sha256:6d5d93e2bbeb21fb…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/ifu.csv` — `sha256:46a7a0a77b8c7832…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/interior.csv` — `sha256:33d92b13830dae5a…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/interior.py` — `sha256:cd6a6feab41a4228…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/lines.csv` — `sha256:4f7726e6366f4963…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/lines.py` — `sha256:bc46025fa88b1b93…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/maps.py` — `sha256:fa5fff3ea7bf36dc…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/mask.csv` — `sha256:f3861ededa3de21a…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/measure.py` — `sha256:82265283e69464b4…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/native.csv` — `sha256:d16fe78bb89ad0a0…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/native.py` — `sha256:4ed5a6489b57a5b2…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/pairs.csv` — `sha256:b2a166e0fcf2da9e…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/parts.csv` — `sha256:ee6d11b53a673a03…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/repeat.py` — `sha256:a6f92bbab139b94a…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/requirements.txt` — `sha256:243bcf23f180c0db…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/rotations.csv` — `sha256:88a926694e84b3ac…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/scale.csv` — `sha256:ab6d54aef003c738…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/shuffle.py` — `sha256:efaf51d9713ebc4a…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/spectral_controls.csv` — `sha256:ca5ba08f1e4037ae…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/survey.py` — `sha256:a9777bb4293814ec…`
- **Data / code receipt** `findings/code/jwst-j0454-sw/verify.py` — `sha256:9baad6bb2f186c9f…`
