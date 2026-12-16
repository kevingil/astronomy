# J0454 SW verification record

[Investigation](README.md) · [Candidate page](skydex/findings/jwst-j0454-sw.md) · [Submission manifest](SHA256SUMS)

**16 December 2026.** The data support a candidate emission-line source southwest of VDES J0454−4448. We cannot establish an independent stellar host, AGN, lens, morphology, discovery priority or a galaxy formation age.

## Checking the signal

A fresh MAST download reproduced the combined IFU cube, eight detector-placement cubes and calibrated detector measurements. The eight detector files represent two detectors at four placements during **one visit**. They do not constitute eight independent confirmations. The replay used calibrated data. It did not repeat ramp fitting. ASDF warned about relative metadata URLs, but the coordinate transforms ran and agreed with the wavelength arrays.

Only two placements have full coverage around every predicted line. Placement 4 fails the Hα slice test. Hβ missed the original search threshold. Hα influenced the exploratory selection. The oxygen flux ratio varies with extraction. See the [signed search](skydex/findings/code/jwst-j0454-sw/counts.csv), [interior fits](skydex/findings/code/jwst-j0454-sw/interior.csv), [ratio tests](skydex/findings/code/jwst-j0454-sw/doublet.csv) and [detector results](skydex/findings/code/jwst-j0454-sw/native.csv).

After fitting the foreground continuum, both oxygen lines and Hα exceed every usable control at equal separation from the quasar. The [test design](review/glare.md) and [all signed results](skydex/findings/code/jwst-j0454-sw/rotations.csv) retain the coverage failures. The test reuses the discovery data.

## Prior work

The [SkyDex checker](review/check.md) flagged the known quasar and found no internal duplicate among 1,255 entries at [revision 503df90](https://github.com/macrogrants/skydex/tree/503df9052d10fd1432e9016bd940b2658267b17b). It validated the figure and 35 declared reproduction files. Those checks cover format and duplication, not scientific priority.

The automated NED lookup failed. Separate searches within 9″ of the [JWST position](review/jNED.txt) and [Euclid registration](review/qNED.txt) each returned the quasar alone at z = 6.0581. The [SIMBAD match](data/sim.txt) is also the quasar. See [VizieR matches](data/recentered.csv), [paper screen](data/papers.csv) and [INSPIRE titles](review/titles.csv). Hubble requests returned empty bodies, OpenAlex was rate-limited, VSX was unavailable and ExoFOP supplied no useful exclusion. Alternate names, incomplete coverage, figures and bulk tables remain gaps.

## Reproduce and check the files

Run the [JWST replay](README.md#reproduce-the-jwst-analysis). With PyYAML installed, run `python3 review/package.py` from this directory to compare the proposed files to the validation receipts. From `skydex/`, run `sha256sum -c ../SHA256SUMS` for the full hashes. The 38 upload files consist of the page, two images and 35 supporting files. The other investigations and review notes stay in Astro.

Recheck [the live guide](https://skydex.org/submit.txt), prior reports and catalog updates on the filing date. If the same source is already reported, credit that work and reassess the claim.
