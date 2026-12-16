# ACT J0414 and SPT J0411 · 16 December 2026

Both drafts were staged together against [SkyDex cb371266](https://github.com/macrogrants/skydex/tree/cb371266b6e478f4d660b5ddba67adc74f955b47). Each comparison includes the other draft. This offline check covers the ledger, viewer, files and advisory feedback. See [ACT](../catalog/ACT.md) and [SPT](../decision/) for the external searches and their limitations.

## skydex check summary

### `findings/muse-act0414-200.md` (`id: muse-act0414-200`, `kind: Compact emission-line source`, `sha256:35d3e5890238fc41…`)

| Check | Result | Detail |
| --- | --- | --- |
| Internal skydex dedup | **CLEAR** | 0 matches across 1321 existing finding(s) |
| Viewer schema | **CLEAR** | `viewer: figure` validated for `skydex.org/muse-act0414-200` |
| Code & calculations | **CLEAR** | 24 file(s) attached (544 KB total) |
| UAT topics | **ADVISORY** | no `uat:` concepts listed — consider adding 1–4 Unified Astronomy Thesaurus terms (https://vocabs.ardc.edu.au/viewById/119) |
| Readability (advisory) | **ADVISORY** | body is 955 words (target ~250-500 words; move exhaustive tables/logs to findings/code/<id>/) |
| External catalogues | **SKIPPED** | offline mode |

### `findings/muse-spt0411-inner.md` (`id: muse-spt0411-inner`, `kind: Spatially resolved gas redshift and candidate association`, `sha256:a12afc1378137897…`)

| Check | Result | Detail |
| --- | --- | --- |
| Internal skydex dedup | **CLEAR** | 0 matches across 1321 existing finding(s) |
| Viewer schema | **CLEAR** | `viewer: figure` validated for `skydex.org/muse-spt0411-inner` |
| Code & calculations | **CLEAR** | 25 file(s) attached (714 KB total) |
| UAT topics | **CLEAR** | `Spectroscopy` (1558), `Galaxy clusters` (584), `Gravitational lensing` (670) |
| Readability (advisory) | **OK** | 418 words |
| External catalogues | **SKIPPED** | offline mode |

- **Data / code receipt** `findings/code/muse-act0414-200/Hb.csv` — `sha256:72443a80d297d54a…`
- **Data / code receipt** `findings/code/muse-act0414-200/Hg.csv` — `sha256:bf99dc95b8de84ab…`
- **Data / code receipt** `findings/code/muse-act0414-200/O2.csv` — `sha256:f8a4b767150ebbb2…`
- **Data / code receipt** `findings/code/muse-act0414-200/O3.csv` — `sha256:1db8914036ebba89…`
- **Data / code receipt** `findings/code/muse-act0414-200/alignment.csv` — `sha256:7a08e36a8829d298…`
- **Data / code receipt** `findings/code/muse-act0414-200/archive.py` — `sha256:a3b7560452a80c52…`
- **Data / code receipt** `findings/code/muse-act0414-200/continuum.csv` — `sha256:45e915af7b6969c4…`
- **Data / code receipt** `findings/code/muse-act0414-200/contrast.csv` — `sha256:292095bbd544a00c…`
- **Data / code receipt** `findings/code/muse-act0414-200/contrasts.py` — `sha256:54ee13013725bf53…`
- **Data / code receipt** `findings/code/muse-act0414-200/controls.csv` — `sha256:9fd726588c75ecb5…`
- **Data / code receipt** `findings/code/muse-act0414-200/discovery.csv` — `sha256:9dafe7e1936ccf98…`
- **Data / code receipt** `findings/code/muse-act0414-200/field.csv` — `sha256:17acc102c9a14911…`
- **Data / code receipt** `findings/code/muse-act0414-200/field.py` — `sha256:2c056251f4de1ecf…`
- **Data / code receipt** `findings/code/muse-act0414-200/figure.py` — `sha256:b128888c292461d6…`
- **Data / code receipt** `findings/code/muse-act0414-200/hypotheses.csv` — `sha256:c8847eb997a289c7…`
- **Data / code receipt** `findings/code/muse-act0414-200/inputs.csv` — `sha256:c00706bc485d962a…`
- **Data / code receipt** `findings/code/muse-act0414-200/measure.py` — `sha256:9013dc32a5d18a86…`
- **Data / code receipt** `findings/code/muse-act0414-200/position.csv` — `sha256:8a2c57341f75ad0e…`
- **Data / code receipt** `findings/code/muse-act0414-200/requirements.txt` — `sha256:a82684feaf31c5e4…`
- **Data / code receipt** `findings/code/muse-act0414-200/results.csv` — `sha256:c2e15ede9c90502b…`
- **Data / code receipt** `findings/code/muse-act0414-200/selection.csv` — `sha256:3acd820241eec20b…`
- **Data / code receipt** `findings/code/muse-act0414-200/spectra.csv` — `sha256:4f8069304681f348…`
- **Data / code receipt** `findings/code/muse-act0414-200/verify.py` — `sha256:2391ba0bd40fbb5c…`
- **Data / code receipt** `findings/code/muse-act0414-200/weak.csv` — `sha256:97c2948664227b11…`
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
- **Data / code receipt** `findings/assets/muse-act0414-200/field.webp` — `sha256:60c17021112042ed…`
- **Data / code receipt** `findings/assets/muse-act0414-200/spectra.webp` — `sha256:5d5083d4254458f2…`
- **Data / code receipt** `findings/assets/muse-spt0411-inner/field.webp` — `sha256:d528c2de30f34fac…`
- **Data / code receipt** `findings/assets/muse-spt0411-inner/spectra.webp` — `sha256:d1f61839b93b7070…`
