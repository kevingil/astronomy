# Two background emission candidates in ACT-CL J0414.2−4612

[Catalog checks](README.md) · [MUSE trial positions](../muse/act-trials.csv) · [Neighbors within 10″](act-near.csv) · [Archive requests](act-archives.csv)

**Peak 200 has multi-line evidence for z ≈ 0.7108. Peak 192 has a possible [O II] doublet at z ≈ 1.1464.** Neither has a prior spectroscopic identification at the line position in the searches below. Both lie behind the cluster if the line identifications hold. The images do not establish lensing, a second source plane or discovery priority.

![Positions on Euclid and Legacy imaging](act.png)

| Trial | MUSE position in degrees | Catalog and image check |
|---|---|---|
| 200 | 63.54765062, −46.20721579 | The nearest DES detection lies 3.06″ away. Euclid wide, deep and Q1 centers are all more than 3″ away. A faint curved structure in the light between bright galaxies crosses the aperture. The nearest local peak in the smoothed deep VIS image is 0.43″ away. |
| 192 | 63.55375165, −46.20732676 | A faint VIS peak lies 0.19″ away at 63.55375149°, −46.20737851°. The nearest LS DR10 object is 2.17″ away, with strong blending. Its photometric estimate cannot be assigned to this emitter. |

The [MUSE hypotheses](../muse/act-hypotheses.csv) and [doublet checks](../muse/act-doublets.csv) give the spectral context. In particular the bright member of [O III] predicted by 4959 Å at peak 200 is present in both groups. The companion to 8003.7 Å at peak 192 falls near 7997.7 Å. The two lines in a resolved doublet count as one species.

## Was this already known?

[Euclid Q1, Fig. 6 and Table 2](https://arxiv.org/pdf/2503.15330v1#page=7) already identify the cluster as a secure strong lens. The figure shows the central galaxies and several structures, without a redshift or individual identification for either MUSE location. The cluster-level lens classification cannot be transferred to every background source.

* [VizieR spectroscopy](act-spec.tsv) and SIMBAD give the prominent 6dF galaxy at 63.5499167°, −46.2083056°, z ≈ 0.1898. The projected distances of 200 and 192 from this reference are 6.87″ and 10.18″. A nearby 2dF entry also has z ≈ 0.1898. These measurements apply to foreground light.
* [Selected VizieR lens catalogs](act-lens.tsv) returned no rows in a 20″ cone centered between these positions. [Infrared tables](act-vista.tsv) include the bright neighboring 2MASS and AllWISE sources. Gaia and Euclid Q1 have no catalog center within 3″ of either peak. The CADC HST, JWST, Gemini and CFHT footprint query returned no records at the midpoint. That single-point check cannot exclude partial coverage.
* [INSPIRE full-text searches](act-priors.csv) returned no hits, even missing the known Euclid Q1 paper. These searches have low recall. [Earlier cluster literature queries](../../next/papers.csv) supplied that paper. A check with the MUSE program team and a search of newer catalogs would materially improve the priority assessment.

## How strong is the arc interpretation?

![Euclid VIS detail in DR1 and Q1 with local contrast](act-detail.png)

Gold circles have radius 0.5″ in these 11″ square panels. North is up, east left. The left panel uses DR1 VIS smoothed with a Gaussian σ of 0.09″. The center subtracts a 0.6″ smooth background and divides by its square root with a floor, making curved structures easier to see. This filter can also produce dark rings and false edges. The right panel uses Q1 VIS smoothed at 0.115″. The two Euclid releases can share observations. [Local peaks](act-peaks.csv) have no significance threshold. All sampled pixels have [nonzero OR-combined VIS flags](act-flags.csv). No absolute photometry or upper limit follows from the plots. The [registration table](../muse/act-offsets.csv) also includes one observation with a single positional anchor.

A simple [shape check](act-geometry.csv) measures the long axis of positive VIS residuals in circular apertures after subtracting a smooth background. At 200 the expected tangent about the 6dF galaxy is 34.8° east of north. The DR1 estimates are near 0° in a 1″ aperture and near 95° at 1.4″. Nearby knots affect the estimates. At 192 some small-aperture DR1 angles approach the tangent, but this is unstable across aperture and release. These checks neither establish nor exclude a lens. A continuum-subtracted line map, resolved velocity structure and predicted counterimages from a mass model would help distinguish these possibilities.

## Reproduction

In this directory with the parent catalog dependencies installed, run the following commands. The first three require archive access. The [input manifest](act-inputs.csv), [tile URLs](act-tiles.csv) and [byte-range hashes](act-ranges.csv) identify the images. The deep products use Euclid tile 101292159 and Q1 uses 102023479. The separate Legacy Surveys DR10 cutout covers the same field.

```sh
python act_inputs.py
python act_vis.py
python act_query.py
python act_plot.py
python act_detail.py
python act_geometry.py
```
