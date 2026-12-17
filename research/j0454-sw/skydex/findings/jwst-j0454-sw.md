---
id: jwst-j0454-sw
name: "J0454 SW"
short_description: "Three spectral lines reveal a candidate emitter behind a known quasar in the early universe."
claim: "Archival JWST spectra show compact emission 1.78″ southwest of VDES J0454−4448. The [O III] doublet and Hα support a gas redshift of about 6.333."
claim_type: candidate
kind: "Compact emission-line source"
moving: false
discoverer: "Kevin (@kevingil)"
discovered_date: "2026-12-16"
coords: {ra_deg: 73.507276, dec_deg: -44.809120}
identifiers: []
viewer: figure
images:
  cutout: findings/assets/jwst-j0454-sw/oxygen.png
  cutout_label: "JWST NIRSpec · [O III] 5008 · 28 Dec 2024 · N up, E left"
  fov_arcsec: 1.7
  scale_label: "1.7″ field"
  figure: findings/assets/jwst-j0454-sw/sky.png
  figure_caption: "The gold ring marks the same sky position in the continuum and oxygen maps. The three spectra are centered on the expected wavelengths at z = 6.33306."
summary_rows:
  - {label: "Gas redshift", value: "≈ 6.333"}
  - {label: "Foreground quasar", value: "z = 6.0581"}
  - {label: "Offset from quasar", value: "0.58″ west, 1.68″ south"}
  - {label: "Lookback time", value: "12.92 Gyr", dim: "Planck18"}
  - {label: "NIRSpec coverage", value: "4 placements in 1 visit"}
reproduce:
  command: "python3 findings/code/jwst-j0454-sw/verify.py"
  data_inputs: "MAST JWST GO 5645 observation 097. Combined G395H/F290LP cube, eight dither cubes and optional calibrated detector products. Byte ranges and SHA-256 in ifu.csv, parts.csv and detector.csv."
  files:
    - {path: findings/code/jwst-j0454-sw/verify.py, label: "Verify published numbers or replay from public MAST inputs"}
    - {path: findings/code/jwst-j0454-sw/requirements.txt, label: "Python 3.12 environment for sky cubes"}
    - {path: findings/code/jwst-j0454-sw/detector-requirements.txt, label: "Additional packages for detector replay"}
    - {path: findings/code/jwst-j0454-sw/archive.py, label: "Fetch the combined cube with byte range validation"}
    - {path: findings/code/jwst-j0454-sw/ifu.csv, label: "Combined science array URL, byte range and SHA-256"}
    - {path: findings/code/jwst-j0454-sw/survey.py, label: "Signed oxygen doublet search and selection"}
    - {path: findings/code/jwst-j0454-sw/counts.csv, label: "Both signs at each selection cut"}
    - {path: findings/code/jwst-j0454-sw/pairs.csv, label: "All 21 candidate pairs, including negative peaks"}
    - {path: findings/code/jwst-j0454-sw/dither.py, label: "Retrieve individual detector placement cubes"}
    - {path: findings/code/jwst-j0454-sw/parts.csv, label: "MAST URLs, timestamps and hashes for all eight cubes"}
    - {path: findings/code/jwst-j0454-sw/confirm.py, label: "Line fits in the combined and individual cubes"}
    - {path: findings/code/jwst-j0454-sw/fits.csv, label: "Line centers, redshifts, widths and aperture checks"}
    - {path: findings/code/jwst-j0454-sw/interior.py, label: "Repeat fits using well-covered exposures"}
    - {path: findings/code/jwst-j0454-sw/interior.csv, label: "Interior-only spectral measurements"}
    - {path: findings/code/jwst-j0454-sw/mask.csv, label: "Distance to a missing pixel by line and placement"}
    - {path: findings/code/jwst-j0454-sw/maps.py, label: "Line maps and translated aperture checks"}
    - {path: findings/code/jwst-j0454-sw/controls.csv, label: "Local control scores and aperture counts"}
    - {path: findings/code/jwst-j0454-sw/spectral_controls.csv, label: "Displaced spectral window measurements for weak-line tests"}
    - {path: findings/code/jwst-j0454-sw/measure.py, label: "Position, aperture fluxes and cosmology"}
    - {path: findings/code/jwst-j0454-sw/centers.csv, label: "Sky positions and offsets from the quasar"}
    - {path: findings/code/jwst-j0454-sw/apertures.csv, label: "Fluxes across aperture sizes and velocities"}
    - {path: findings/code/jwst-j0454-sw/scale.csv, label: "Distance and lookback calculations"}
    - {path: findings/code/jwst-j0454-sw/atlas.py, label: "Render the cutout and comparison figure"}
    - {path: findings/code/jwst-j0454-sw/lines.py, label: "Spatially weighted spectral extraction"}
    - {path: findings/code/jwst-j0454-sw/lines.csv, label: "Weak lines and sensitivity to model widths"}
    - {path: findings/code/jwst-j0454-sw/repeat.py, label: "Oxygen ratio and shifted-wavelength controls"}
    - {path: findings/code/jwst-j0454-sw/doublet.csv, label: "Per-exposure ratio tests including failures"}
    - {path: findings/code/jwst-j0454-sw/glare.py, label: "Fit quasar continuum and test equal-radius comparison apertures"}
    - {path: findings/code/jwst-j0454-sw/glare.csv, label: "Line amplitudes against equal-radius controls"}
    - {path: findings/code/jwst-j0454-sw/rotations.csv, label: "All tested angles, signed measurements and coverage exclusions"}
    - {path: findings/code/jwst-j0454-sw/shuffle.py, label: "Shifted line-pattern diagnostic on both signs"}
    - {path: findings/code/jwst-j0454-sw/detector.py, label: "Fetch native detector pixels using wavelength and GWCS"}
    - {path: findings/code/jwst-j0454-sw/detector.csv, label: "Calibration versions, byte ranges and hashes"}
    - {path: findings/code/jwst-j0454-sw/native.py, label: "Quality masks and leave-one-slice-out tests"}
    - {path: findings/code/jwst-j0454-sw/native.csv, label: "Detector residuals, coverage and slice omissions"}
credit:
  observed_by: "JWST GO 5645 (Aether survey), NASA, ESA and CSA"
  measured_by: "Kevin (@kevingil), with AI-assisted analysis using OpenAI Codex"
  found_by: "Kevin (@kevingil), with OpenAI Codex"
data:
  survey: "JWST NIRSpec IFU G395H/F290LP"
  release: "MAST public data, observation 097 on 2024-12-28, released 2025-12-28"
  usage_rules: "Public JWST archival observations from MAST. Credit the original observing team, the JWST project and STScI."
known_check:
  date: "2026-12-16"
  sources: ["SIMBAD", "NED", "VizieR", "Euclid DR1", "Legacy Surveys", "INSPIRE", "arXiv", "Zenodo", "SkyDex"]
  result: "The foreground quasar is known. No separate identification surfaced for the southwest emitter in the records checked. Priority remains uncertain."
reported_to: "not yet"
---

## Evidence

The quasar dominates the ordinary continuum image. Select a narrow band around 3.6726 μm and another compact peak appears southwest of it. We see a second line of doubly ionized oxygen nearby in wavelength and hydrogen emission at the same sky position on the other NIRSpec detector.

The quasar has a [published carbon-line redshift of 6.0581](https://arxiv.org/pdf/1801.02641#page=22). The three lines place the candidate farther away. The small angle between them alone gives no reason to claim a companion or gravitational lens.

[Program 5645](https://www.stsci.edu/jwst-program-info/program/?program=5645) observed this field for 5,252 seconds in one visit. All four placements show the stronger oxygen line. Placements 1 and 3 have the best coverage. In those two, the mean residual for each of the three lines stays positive after removing all flagged detector samples and omitting each contributing instrument slice in turn.

## Measured

The fitted oxygen peak is at ICRS 73.507276°, −44.809120°. Its relative offset from the fitted quasar is 0.583″ west and 1.682″ south. Registering to the Euclid quasar shifts the estimate by 0.14″. Allow at least 0.1–0.2″ for absolute registration.

| Line, vacuum | Fitted center in combined cube | Fitted redshift | Aperture flux |
|---|---:|---:|---:|
| [O III] 5008 | 3.672568 μm | 6.33305 | 2.48 ± 0.27 |
| [O III] 4960 | 3.637272 μm | 6.33277 | 0.83 ± 0.31 |
| Hα | 4.814190 μm | 6.33355 | 1.85 ± 0.37 |
| Hβ, tentative | 3.566013 μm | 6.33343 | 0.56 ± 0.23 |

Fluxes are in 10⁻¹⁸ erg s⁻¹ cm⁻² in a 0.16″ aperture over ±150 km/s. Errors describe robust scatter in displaced windows. Windows overlap and systematic errors remain. The fits use separate Gaussian lines with local linear backgrounds. The position and line search used the same cube. No aperture, dust or magnification correction has been applied.

## Inferred

The four [O III] 5008 measurements span z = 6.33285–6.33321. Their median is 6.33306. Calibration, instrument sampling and motion of the gas can add uncertainty. At z ≈ 6.333, Planck18 gives a lookback time of 12.92 billion years and a cosmic age of about 867 million years at emission. The galaxy’s age, size and power source remain unknown.

## Confidence

The agreement in wavelength and position makes the redshift persuasive. The evidence for a separate stellar host is much weaker. We cannot establish a galaxy morphology or active nucleus.

The search inspected signed peaks between 0.4″ and 1.9″ from the quasar, over 5 < z < 9.5. Eleven positive and ten negative oxygen pairs passed the first cuts. **None passed the extra Hβ cut.** This candidate scored 1.97 against a threshold of 2. We followed it because of the oxygen lines and visible Hα. Hα therefore contributed to selection. In a later diagnostic, four of 2,000 shifted line patterns matched or beat the original score somewhere in the field. That count cannot establish a survey-wide false-alarm probability.

The oxygen ratio depends on extraction. The aperture gives 3.01, close to the [atomic expectation of 2.98](https://doi.org/10.1046/j.1365-8711.2000.03184.x). A spatially weighted fit gives 2.23. In placement 3 alone the narrower baseline gives 1.67, about 3.2 local control scatters from expectation, changing to 2.15 with a wider baseline. This is a reason to repeat the observation.

### Could the light be from the quasar?

We fitted a tilted background and the local continuum image of the quasar field to each wavelength plane, masking the candidate and the comparison aperture. The template uses channels 600–1200 km/s from each line on both sides. We fitted a Gaussian of fixed velocity dispersion 51 km/s plus a straight line within ±500 km/s. Line amplitudes were free. We also tested a plane alone. Each comparison position was rotated in 12° steps at the same quasar separation, at least 0.5″ from the candidate. We required full aperture coverage within the fitting window.

In a 0.16″ aperture after template subtraction, the strong oxygen line, weak oxygen line and Hα measure 2.49, 0.90 and 1.45 in the flux units above. The highest values in 20, 21 and 19 usable comparison apertures are 0.13, 0.27 and 0.69 respectively. All three lines still exceed the controls at 0.21″. The oxygen ratio changes from 2.76 to 3.28 with aperture size in this test. Simple quasar glare is disfavored. These comparisons reuse the same cube, have different edge coverage and cannot exclude every detector artifact. They provide no independent significance. Hβ remains tentative.

## Left out

Placements 2 and 4 have missing coverage near the peak. We retain them in the full comparison and exclude them from the interior test. Only 21 of 70 Hα samples pass in placement 4 at 0.20″ and its slice-omission test fails. The detector checks reuse the original visit. We did not refit raw detector ramps.

Euclid DR1 tile 102024510 shows no convincing visible or near-infrared counterpart there. A faint or diffuse host could escape detection. The ESO MUSE Lyα check was inconclusive. ALMA program 2015.1.01115.S misses the predicted [C II] frequency near 259.18 GHz.

## Open questions

SIMBAD within 10.8″ and the [NED cone search](https://ned.ipac.caltech.edu/cgi-bin/objsearch?search_type=Near+Position+Search&in_csys=Equatorial&in_equinox=J2000.0&lon=73.507276d&lat=-44.80912d&radius=0.15&of=xml_main) within 9″ returned the quasar alone at both registrations. The automated NED check failed, and the Hubble Source Catalog requests returned empty bodies. A 3″ VizieR search at the Euclid-registered position returned constellation and telescope pointing records near the emitter. The Euclid spectrum belongs to the quasar. A screen of 22 PDFs and a text search across [SkyDex revision 503df90](https://github.com/macrogrants/skydex/tree/503df9052d10fd1432e9016bd940b2658267b17b/findings) found no separate identification. OpenAlex was rate-limited and ExoFOP gave no usable exclusion. Failed requests, unindexed papers, figures, bulk tables and unpublished work limit any priority claim.

A second spectrum with the peak farther from the detector edge and at another orientation could test the line ratios and redshift. Deep continuum imaging could establish whether the gas has a distinct stellar host.

## Reproduce

Use Python 3.12 from the repository root. Install the packages in `findings/code/jwst-j0454-sw/requirements.txt`. Run `python3 findings/code/jwst-j0454-sw/verify.py` to fetch the [MAST cube](https://mast.stsci.edu/api/v0.1/Download/file?uri=mast%3AJWST%2Fproduct%2Fjw05645-o097_t097_nirspec_g395h-f290lp_s3d.fits) and individual placements, verify input hashes, repeat the signed search, reconstruct the extractions and quasar glare test, and compare the outputs. Use `--out new-directory` to keep the figures and intermediate files.

For the native detector test, install `detector-requirements.txt` from the same folder and add `--detector`. For a quick offline consistency check of the supplied tables only, add `--tables` instead. The archive checks cover the JWST claim. Supporting catalogs, ancillary images and literature require separate checks.

## Corrections

No corrections recorded.
