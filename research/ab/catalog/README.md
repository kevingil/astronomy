# Track B · Which parts of these fields were already identified?

[Source index](catalog.csv) · [Matches within 5″](associations.csv) · [Successful requests](requests.csv) · [Literature searches](prior-search.csv) · [MUSE analysis](../muse/)

**The cluster and the appearance of a lensed spiral were already reported.** A potentially new result is the spectroscopy of the inner emission features and their relationship to one another. The catalog checks below do not by themselves establish that relationship or discovery priority.

## Central SPT-CL J0411−4819

![Euclid DR1 VIS, H and a 180-degree VIS subtraction with earlier arc positions and MUSE peaks](sw.png)

Gold circles mark the two MUSE peaks at 7166.28 Å. The pink cross marks the Euclid wide catalog center of the foreground galaxy. Blue squares mark the two earlier DES arc positions. North is up and east left. The last panel subtracts a rotated copy around the cross. Miscentering, unrelated neighbors and asymmetric foreground light all create residuals.

| MUSE peak | Position in degrees | Previous evidence |
|---|---|---|
| 189 | 62.79612676, −48.32793786 | In the light of the central galaxy. The foreground redshift 0.419479 applies to that galaxy. The MER center lies 1.62″ away. |
| 190 | 62.79437212, −48.32654893 | Legacy Surveys DR10 object 10995204493427146 lies 0.388″ away and NSC DR2 171821_4661 lies 0.479″ away. The LS photometric median is 1.018 with a 68% interval of 0.915–1.163. The variant including i gives 0.944 with 0.905–0.981. Both accommodate [O II] near z = 0.922. The r-band neighbor contamination statistic fracflux_r is 1.45. LS lists no spectroscopic redshift. |

These peaks lie about 1.62″ and 4.91″ from the MER center, respectively, on nearly opposite sides. A shared wavelength could also arise from different parts of one extended structure or from multiple physical objects at similar velocities. A lens interpretation requires checking the spatial and velocity structure and a mass model. Neither the angular separation nor the photometric estimate establishes multiple imaging.

The [Euclid VIS flag map](flags.csv) has nonzero values in every pixel within 0.5″ of each peak. The mosaic combines flags by a bitwise OR. The header does not supply a bit dictionary. We use VIS for context only and avoid deriving flux ratios or treating catalog gaps as evidence of invisible sources.

![Independent Legacy Surveys DR10 imaging around the two line peaks](legacy.png)

The Legacy Surveys cutouts show the 190 overdensity most clearly in i and z. Peak 189 remains blended with the deflector. This is a check independent of Euclid using the same survey as the LS catalog.

### Prior identifications

* [Bayliss et al. 2016](https://arxiv.org/abs/1609.05211) and [SPT-GMOS Tables 3 and 4](SW-BRS2.tsv) give the central galaxy at 0.419479 and a neighbor at 0.433958. Arc A.1, 6.17″ from the query center, had weak continuum and a redshift bound of 0.84–2.3. The two earlier spectra within 10″ of the center carry the foreground redshifts.
* [Diehl et al. 2017, Table 3](SW-DBL2.tsv) lists A, 1 and 2. Components 1 and 2 are at 62.793877°, −48.329051° and 62.792547°, −48.327271°, respectively. Both are distinct in position from 189 and 190. The estimates 0.75 and 0.87 are photometric.
* [Jacobs et al. 2019, Table 1](https://arxiv.org/abs/1905.10522) lists [DESJ0411−4819, ID 400940211](SW-Jac2.tsv), grade 2.7, centered on the deflector at 62.79569°, −48.32768°. [DES Bright Arcs](https://arxiv.org/abs/2110.02418) lists the system once with radius 7.08 ± 0.54″. Its four explicit double-source examples exclude J0411. Its letter D refers to Jacobs et al.
* [Euclid Q1, Fig. 8b](https://arxiv.org/pdf/2503.15330v1#page=10) explicitly labels a **lensed spiral** and giant arcs. A [ten-point registration](register.py) to DR1 VIS places peak 190 about 0.39″ from a bright knot near the annotation and 1.80″ from the arrow tip. Peak 189 lies 6.45″ from that knot. The figure registration residual is 1.15 printed pixels or about 0.07″ RMS. This excludes MUSE astrometry and the ambiguity of hand-reading a heatmap. The figure already suggests lensing in this area. It supplies no specific counterpart assignment between the two peaks.
* [Euclid DR1, Fig. 1](https://arxiv.org/pdf/2611.15891#page=4) places the giant arc at z = 1.771 ± 0.006 using Hα, [O III] and Hβ. The tabulated 62.79574°, −48.32765° specifies the foreground center. The existing giant arc redshift cannot be transferred to the inner peaks.
* [COWLS](https://inspirehep.net/literature/2899517) covers COSMOS-Web, outside these pointings. The [ESO bibliography](https://telbib.eso.org/?programid=116.28YT) returned no papers for the program on 16 December 2026. The [INSPIRE searches](prior-search.csv) yielded no verified prior paired redshift. One hit on 0.921–0.923, [arXiv 1502.06020](https://arxiv.org/abs/1502.06020), uses those values in other clusters' rows. Search coverage is incomplete. For example, several full-text queries missed Euclid papers found by other means.

## Northeast SPT field

![Euclid DR1 deep VIS and H around candidate line knots](ne.png)

* **236 and 14.** WISEA J041115.33−481837.8 lies 0.80″ from peak 236. Its NED row has no redshift. Clumpy optical light extends south of the center. Peak 14 has no source closer than 2.08″ in the seven survey tables. Nearby projected galaxies, gas from an encounter and stripped gas remain possible explanations. No specific prior jellyfish identification turned up in the field-name searches. These searches do not exhaust morphology catalogs.
* **224, 223 and 226.** The Euclid image contains obvious light at 224 even though the nearest wide MER source is 4.64″ away. Legacy Surveys 10995204493428767 and NSC 171821_200 are within 0.38″. The LS source is extended with a fitted radius of 0.58″, maskbits 0 and fracflux_r 0.57. No close catalog center appears at 223. The GALEX source 0.99″ from 226 may blend several components. Treat the three peaks as possible substructure until distinct continua and kinematics establish otherwise.
* **250.** Euclid wide −628169806483140169 at 0.085″ has a photometric median of 0.21 and a 70% interval of 0.09–0.54. DES DR2 lists 1461198341. Hα near z = 0.174 is compatible with the photometry. The line identities require the MUSE spectrum.

## ACT-CL J0414.2−4612

[Follow-up of peaks 200 and 192](ACT.md) covers prior reports, nearby redshifts, Euclid and Legacy Surveys imaging, and tests of possible arc morphology.

## Coverage and replay

The index retains overlapping pointings and multiple surveys. MER and MOD are the Euclid DR1 wide and deep catalogs. The ESA and IRSA wide source ID sets agree. VIS is the 2 FWHM aperture flux and H is a template fit, both in µJy. Euclid photo-z intervals enclose 70%. The SPE columns show the rank-zero galaxy solution, reliability and probability. No reliability reaches 0.9. A large probability alone is insufficient. LS fluxes are nanomaggies and DES magnitudes are MAG_AUTO. NSC gives positions. SIMBAD and NED values include catalog types, photometric estimates and foreground objects. Keep flags and bibliographic references with them. Missing values include empty cells, -- and −99.

Euclid and SIMBAD use 55″ cones, NED 0.92′ and NOIRLab rectangular windows spanning approximately ±55″ per axis. DESI DR1 zpix and SDSS DR17 SpecObjAll returned zero rows in these windows. ESA HST footprint checks returned zero at the three query points. CADC reported [93 Gemini GMOS-S products](SW-GMOS.csv) at the central point, including 69 images from GS-2017B-Q-48 and ten 2012-program spectra. A footprint does not establish slit coverage. The other known strong lens, ACT-CL J0414.2−4612, appears alongside J0411 in [Euclid Q1 Table 2](https://arxiv.org/abs/2503.15330). No new classification follows from that entry.

From this directory with Python, requests, Astropy, NumPy, SciPy and Matplotlib installed, run the following commands. The first works offline. The remainder rebuild the index and figures from archive responses and the adjacent MUSE trial tables.

```sh
python near.py 62.79437212 -48.32654893 5
python near.py
python vis.py
python flags.py
python register.py
python map.py
python sw.py
python legacy.py
```

[Archive URLs](requests.csv) include successful requests only. VizieR rows count returned tables. The Harvard mirror supplied the three literature tables. Broad unfiltered VizieR queries timed out or failed and OpenAlex rate-limited literature searches. The replay checks counts and reports changed response hashes. [VIS and H inputs](tiles.csv) are IRSA Euclid DR1 deep mosaics for tile 101284308. The code verifies 206 byte-range responses and [NE](ranges.csv) and [central](sw-ranges.csv) hashes before use. Each cutout spans 40″ with 0.1″ pixels. Figures use smoothed asinh stretches with independent brightness scales. The external cache lives under xrayhunt_runs/ab/catalog.
