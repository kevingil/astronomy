# Were both redshifts previously assigned to this pair?

[Independent redshift check](independent/) · Euclid infrared spectra and optical slit coverage

17 December 2026 · [Candidate report](../../../../findings/spt0411-pair/) · [Request log](requests.csv) · [Earlier catalog work](../../../spt-ne/perimeter/priority/)

**No source located in this review identifies both components at these redshifts. Priority remains unestablished.** The optical detections predate our analysis. Our proposed contribution is a candidate association between a measured gas spectrum and a particular peak, considered alongside the neighboring stellar spectrum. No evidence here suggests that an observer made an erroneous measurement.

## What earlier catalogs recorded

* [Euclid Q1 VIS](../../../spt-ne/perimeter/priority/field/epochs/) had already resolved 3648 and 3647 on frame 3607-00-1, detector 3-6.E. Twelve DR1 stacks also list two peaks. A separate [Euclid MER analysis](../../../spt-ne/perimeter/priority/field/) grouped the two positions under one segment per map. We reread the pixels at both **catalog coordinates** in all 13 maps, including deep segment 101284308016352. These maps reuse observations. A shared segment is a processing decision, not a prior physical classification.
* The earlier Euclid DR1 deep [photometric solutions](../../../spt-ne/perimeter/priority/phot-deep_survey.csv) included modes near 0.340 and 0.421 for the same entry. They are alternatives for one catalog record. We found no assignment to two different components in the Q1, wide and deep Euclid spectral candidate tables previously checked. VizieR VII/292 gives Legacy DR8 object 8000084129001416 at 0.646″ from 3648 with photometric z = 0.361 ± 0.042. That record also does not separate two spectra.
* [SIMBAD velocities](vel.csv), [references](simbad-ref.csv), [NED](ned.csv) and the Harvard VizieR mirror of [SPT-GMOS](https://arxiv.org/abs/1609.05211) recover J041113.22−481905.5 at z = 0.433097, **6.805″** from 3648. This positive control is outside the pair. It is one publication indexed multiple times. The other NED source within 10.8″ lacks a redshift.

## Spectra and papers

The [ESO footprint query](eso-obs.csv) returned eight MUSE blocks and two combined products, all 116.28YT.001. The [previous direct pixel check](../../../spt-ne/perimeter/priority/overlap.csv) found no usable samples at the pair in four southwest blocks. Only the four northeast blocks provide measurements here. ESO telbib returned no record for the full programme identifier. A coadd or reuse of the cubes is not independent confirmation.

[Euclid DR1 NISP spectroscopy, Table 1](https://arxiv.org/abs/2611.15891) reports z = 0.424 ± 0.006 for the **cluster** and 1.771 ± 0.006 for a lensed source. Its cluster center is 42.97″ from 3648. The agreement with our bright component is plausible in this field but cannot establish its membership. The [SuperBIT study](https://arxiv.org/abs/2603.18376) lists the cluster at 0.418. The [SPT study](https://arxiv.org/abs/1102.2189) concerns the cluster too.

The audit includes searches under the cluster aliases, program number, coordinate fragments, merged object IDs and segment numbers. DataCite and Zenodo metadata and INSPIRE full text returned no specific identifier hit for this assignment. Exact-string searches missed even known field papers. Direct review of the cluster papers and references therefore carries more weight. No matching entry appeared among 1,433 SkyDex reports or in our search of SkyDex PRs.

## Boundaries

The SIMBAD primary endpoint and broad VizieR queries failed. A VizieR HTTP 200 with a database error was discarded. OpenAlex rate-limited requests. The successful SIMBAD mirror, targeted VizieR, ESO and NED checks cover particular indices. Unpublished analyses, tables without searchable identifiers and other surveys remain possible. The request log includes failed attempts and retries, not 60 independent exclusions. Check the URLs and response status before drawing an inference.

The decisive physical check would be a spectrum that resolves the faint stellar absorption independently of the brighter neighbor. A previous table with both positions and redshifts, if found, would change the credit to recovery or confirmation even if the measurements stay the same.

## Source replay

All 13 re-downloaded Euclid segment arrays matched the archived pixel digests. Reading each map at the catalog coordinates gave the same pixel labels as the earlier fitted positions. Regenerated FITS headers can include a new creation time. The SDSS template files matched their original hashes.

Four fresh [small ESO cutouts](../../../../findings/spt0411-pair/skydex/findings/code/spt0411-euclid-pair/compact.csv) reproduced all eight extracted spectra per block at the tabulated precision and all 48 template maxima. The last download used a slightly smaller footprint to avoid an archive error, retaining the complete extraction area. These are new downloads of the same exposures, not independent measurements.
