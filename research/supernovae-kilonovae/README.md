# Supernova & Kilonova Archival TESS Research

Leakage-free transient detector hillclimbing harness and pre-registered archival searches for faint kilonovae and missed/uncataloged supernovae in TESS Full-Frame Images (FFIs), integrating Villar et al. ([arXiv:2010.11194](https://arxiv.org/abs/2010.11194), [arXiv:2103.12102](https://arxiv.org/abs/2103.12102), [arXiv:1710.11576](https://arxiv.org/abs/1710.11576)).

## Subprojects

| Folder | Scope & Detector | Coverage | Key Results |
|---|---|---|---|
| [`tess-transients/`](tess-transients/) | Core `tesshunt` package (`v0` → `v19.2`), immutable Dev/Lockbox benchmarks, and **Waves 1–3** nuclear southern sky sweep (`v17`–`v18`) | **`4,226 / 4,226`** pre-ATLAS-South southern massive galaxy-sectors (`1,103` GLADE+ hosts, `10–100 Mpc`, Sectors `1–13` & `27–39`, **`~317.0` galaxy-years**) | **`100%` (`2/2`) blind recall** on in-aperture Fausnaugh+2023 SNe (`SN 2020xyw` at `25.97`, `SN 2018fpm` at `11.73`, 9 d pre-discovery); live detections of `UGSU` CV `SSS_J134850.1-310835` (`VRAENN z = 12.0`) and Changing-Look AGN `ESO 362-G18` (`27.77`); `0` uncataloged KNe/SNe ([`WAVE3_REPORT.md`](tess-transients/WAVE3_REPORT.md)) |
| [`tess-wave4-offnuclear/`](tess-wave4-offnuclear/) | **Wave 4** expanded **off-nuclear (`r ≤ 3.5 px ≈ 73.5"`)** search on **post-Sector-39** Cycle 5–8 (`S61–69`, `S87–106`, 200s cadence) southern sectors (`v19.2` + exact TESSCut WCS astrometry) | **`200 / 200`** Wave 4A nearby (`dL ≤ 60 Mpc`, `~15.0` gal-yr) cubes completed out of `5,253` queued post-S39 galaxy-sectors (`~394.1` gal-yr) | Blindly recovered off-nuclear **`SN 2020tld`** (`sep = 55.0"`, missed by nuclear `v18`) at **`score = 12.52`** (`inv = 0.59`, `VRAENN z = 12.0, mono = True`); `0` uncataloged KNe/SNe in first 200 cubes ([`WAVE4_REPORT.md`](tess-wave4-offnuclear/WAVE4_REPORT.md)) |
| [`tess-astroloop/`](tess-astroloop/) | **Looped Spatiotemporal Differential Transformers** (`snkn` `v5.1`: `AstroLoop1D max` 12.86M + `AstroLoopCube large` 3.07M, quiet-CPM + `[P, ∂x I₀, ∂y I₀]` deshifting, multi-scale `3×3+5×5` 3D masking) pretrained on **`49,119`** real TESS Cycles 1–8 cubes | **`4,678 / 4,678`** deduplicated nearby massive Cycles 5–8 GLADE+ galaxy-sectors (`10–100 Mpc`, `S56–89`, **`~350` gal-yr**) + Sealed `Lockbox-Bench v2` (`864` unseen trials) | Sealed Lockbox @ 1% FAR: **`23.6%` unseen real SNe** (`26.7%` bright = **`4×` Classical**), **`88.1%` nuc KN** (`m50=18.63`), **`64.8%` off-nuc KN** (`m50=17.93`, `2.5×` Classical), **`69.3%` nuc SN**, `84.1%` flare rej; blindly found **8 ZTF/S77-confirmed AGN flares** (`NGC 4151/4051`, `Mrk 79`, `UGC 3478`, `Mrk 993`, `NGC 5804`, `UGC 6728`, `Mrk 359`) + `NSV 16003` ([`RESULTS.md`](tess-astroloop/RESULTS.md)) |

## Quick Verification

```bash
# Run all 6 offline unit & synthetic KN/asteroid injection tests (nuclear + off-nuclear)
PYTHONPATH=research/supernovae-kilonovae/tess-transients .venv/bin/python -c \
  "import tests.test_tesshunt as m; [getattr(m, n)() for n in dir(m) if n.startswith('test_')]"
```
