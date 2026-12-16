# Research register

[Research home](README.md) · [Machine-readable table](cases.csv) · [Report codes](sources.csv) · [Findings](../findings/)

72 research decisions, including grouped searches. Positions are ICRS in degrees unless marked as offsets. A dash indicates an unavailable or inapplicable value. Redshifts can refer to gas, a catalog object or a tested hypothesis. Read the decision before using them.

[Reopen (10)](#reopen) / [Watch (3)](#watch) / [Hold (24)](#hold) / [Gas only (4)](#gas-only) / [Known (21)](#known) / [Control (3)](#control) / [Rejected (7)](#rejected)

## Reopen

A specific follow-up could resolve the ambiguity.

| Case | Evidence | Why it stopped | Next test |
|---|---|---|---|
| **[BOSS1244 SW peak 6](xray/)**<br>X-ray<br>190.826076 +35.881096 | 34 + 41 raw events in the original field0. The nearest entry in that Legacy screen is 8.45″ away. | Strong repeat, incomplete vetting. The early screen alone cannot establish novelty. | Check broad X-ray catalogs, detector coverage and local counterparts before assigning a class. |
| **[AT 2024qfm field peak 14](xray/)**<br>X-ray<br>350.290023 +11.990885 | 20 + 13 raw events in original field2. Legacy screen separation 8.49″. | Separate from J232121, which was peak 8. Lower counts and incomplete vetting. | Recheck the detector, catalogs and deep optical alignment independently. |
| **[J0148 7382.5 Å](lines/)**<br>Distant emitters<br>27.170135 +6.016730 | A spatially elongated line recurs in seven blocks on five nights. The southern infrared peak is a tentative association. | One line admits several distances. Weak slitless Hα failed the threshold. This is a different position from peak 8. | Check JWST GO 6827 observation 7. The recorded release date is 16 January 2027. Verify coverage and trace overlap before testing Hα near 3.99 μm. |
| **[H in SN Nancy field](lines/)**<br>Distant emitters<br>209.599807 -3.045109 | 4863 and 8226 Å recur on two nights, with the blue centroid about 0.25″ east. F277W has two peaks. | Only two of six image splits favor two components. No demonstrated common redshift or lens geometry. | Resolve both positions independently and measure another transition for each. Test the 8226 Å line at 1.11 and 1.45 μm versus 3.39 and 4.44 μm. |
| **[E0489–5100](lines/)**<br>Distant emitters<br>150.087085 +2.305920 | 5100.23 Å recurs in three MUSE blocks. Nearest catalog center found 1.25″ away. | The proposed carbon companion depends on one exposure and the Hubble hydrogen hint is unstable. | Test Hβ and [O III] at 1.30–1.34 μm for carbon or 2.04–2.11 μm for Lyα. |
| **[E0525–5274 (B)](lines/)**<br>Distant emitters<br>150.135339 +2.284396 | Three blocks over two nights. No entry within 1″ in the searches. | A corrected fit revived the oxygen option. Lyα, C III] and [O II] fit similarly. The infrared excess depends on one visit. | Measure another transition, testing the low-redshift [O II] interpretation alongside the distant options. |
| **[F15-031](xray/)**<br>X-ray<br>355.3031536 0.320394 | 12 + 19 events against 2.095 expected. 19 later events after edge cut. | Survives the 32-pixel edge test. Check DES neighbor at 2.62″ and local bright structures. | Obtain an on-target spectrum only after source checks. |
| **[F13-027](xray/)**<br>X-ray<br>181.5380544 52.6724381 | 16 + 13 events against 1.757 expected. 13 later events after edge cut. | Survives the 32-pixel edge test. Separate the CatWISE neighbor at 3.85″. | Obtain an on-target spectrum only after source checks. |
| **[UDS16442 and UDS28473 blind patches](ab/alma/)**<br>Millimeter<br>— | Two continuum annuli and 10.6 square arcseconds in spectral patches. | No new line above the adopted threshold in those patches. Remaining areas unsearched spectrally. | Tile remaining frequency cubes with the same signed controls and injection tests. |
| **[ACT J0414 trials 191 and 192](ab/muse/)**<br>MUSE<br>63.553752 -46.207327<br>z = 1.1465? | Features near 7999 and 8004 Å. A faint VIS peak is 0.19″ away. | Possible [O II] doublet. Other species lack independent support. | Obtain infrared Hβ and [O III] spectroscopy. |

## Watch

Wait for a relevant data release.

| Case | Evidence | Why it stopped | Next test |
|---|---|---|---|
| **[F15-035](xray/)**<br>X-ray<br>355.2656399 0.3042762 | 11 + 28 events against 5.735 expected. 28 later events after edge cut. | Survives the 32-pixel edge test. Model wings of the nearby bright target and elevated background. | Obtain an on-target spectrum only after source checks. |
| **[F13-032](xray/)**<br>X-ray<br>181.6125079 52.7059846 | 13 + 15 events against 2.73 expected. 15 later events after edge cut. | Survives the 32-pixel edge test. Strong diffuse galaxy light and bright offset apertures. | Obtain an on-target spectrum only after source checks. |
| **[F14-030](xray/)**<br>X-ray<br>169.9773905 18.2874789 | 10 + 10 events against 0.847 expected. 10 later events after edge cut. | Survives the 32-pixel edge test. Deblend WISE neighbor and check off-axis PSF. | Obtain an on-target spectrum only after source checks. |

## Hold

Evidence is incomplete or a competing explanation remains.

| Case | Evidence | Why it stopped | Next test |
|---|---|---|---|
| **[J0148 peak 8](peak-8/)**<br>Distant emitters<br>27.170682 +6.019328<br>z = 0.49958 | All seven [O III] blocks favor the northeast peak over JWST 5988. Moving only the aperture 0.281″ raises later [O II] contrast from 2.24 to 4.88. Hβ agrees. Lookback 5.19 Gyr. | Hold. The northeast peak is beyond the 5988 catalog box. HST F775W gives 44.35 nJy versus 7.60 from fitted lines. Could still be one host. Original grid failed, Pan-STARRS detection suspect and mask unavailable. | Reopen for independent resolved spectroscopy of both peaks. Inspect original Pan-STARRS pixels if recovered. |
| **[F02-003](f02-003/)**<br>X-ray<br>9.487617 -6.920391 | Ten Chandra visits. Original 77 counts against 2.14 background. Reprocessing retains 76 against 1.86. Dither and wavelet checks support a sky source. Six tested stellar models require observed X-ray flux ≥3.7% of bolometric flux under our assumptions. A steady corona is disfavored. | Hold. All visits were released after the CSC 2.2 cutoff. Even severe trial penalties leave an excess. No secure counterpart, spectrum, class or distance. DESI z = 0.80457 lies 23.89″ away. | Reopen for independent deep imaging near AB 26, followed by a spectrum at a secure position. |
| **J2236 ID 2**<br>Distant emitters<br>339.184264 +0.547918 | Compact 5370.57 Å line. No brighter signal among 433 local comparisons. | One line and no clear JWST counterpart. Local controls cannot demonstrate repetition. | Obtain an independent spectrum at the same position before further interpretation. |
| **SN Nancy x37y128**<br>Distant emitters<br>209.602645 -3.040887 | 6635 Å line centers agree within 0.08 Å on two nights. | No second transition or secure infrared match. A Pan-STARRS entry is 0.84″ away. | Inspect the Pan-STARRS image and seek a companion line. |
| **MACS J0138 peak 70**<br>Lensing<br>24.521735 -21.961137 | 7618.9 Å recurs in three blocks on two nights. | Atmospheric oxygen affects this wavelength. Cluster proximity gives no proof of lensing. | Check with independent spectroscopy free of the atmospheric band. |
| **DESI pair 2**<br>Quasar pairs<br>176.745966 +4.361975 and 176.746292 +4.357354<br>z = 1.20751 | Broad Mg II and narrow oxygen agree. Projected separation 142 kpc. | Both quasars are cataloged. Meets a wider published pair survey’s cuts. Exact inclusion and binding remain open. | Cross-check both DESI target IDs against the full pair sample. Only the association could be new. |
| **DESI pair 12**<br>Quasar pairs<br>—<br>z = 1.34761 | Two broad Mg II lines, projected separation 173 kpc. | Known objects. Narrow oxygen uncertain, prior pair coverage possible. | Check published pair membership and systemic velocities. |
| **Swift J162215.4−720308**<br>Pulsars<br>— | Ten aperture counts against 1.72 expected and two blind detections. | Already a catalog source. An AllWISE source lies inside its error circle. No measured pulses. | For a pulsar claim, resolve the counterpart and obtain timing-capable data with enough photons for a trial-corrected search. |
| **Swift J161204.9 and J161208.8**<br>Pulsars<br>— | Two cataloged Swift candidates compete in the same Fermi field. | Nearby Gaia sources include a likely quasar. No pulse identification. | Localize each source and test the gamma-ray association independently. |
| **MACS J0417 and J1423**<br>Lensing<br>— | Sixty positions in total tested with four JWST slitless spectra per position. | The top three lack MUSE oxygen support. No lens configuration is demonstrated. | Require conjugate images, common source spectra and a viable mass model. |
| **[F13-011](xray/)**<br>X-ray<br>181.5790018 52.6830278 | 37 + 17 events against 1.968 expected. 1 later events after edge cut. | Fails the 32-pixel edge test. Exposure loss may contribute. Chip edge limits later visits. Reprocess XMM 0601780701. Older Chandra excess falls short. HST F336W inconclusive. | Obtain an on-target spectrum only after source checks. |
| **[F13-016](xray/)**<br>X-ray<br>181.6951067 52.6698441 | 27 + 13 events against 1.651 expected. 4 later events after edge cut. | Fails the 32-pixel edge test. Exposure loss may contribute. Edge sensitive. Check off-axis PSF and separate the CatWISE source 4.15″ away. | Obtain an on-target spectrum only after source checks. |
| **[F12-014](xray/)**<br>X-ray<br>187.2771062 47.5861781 | 17 + 16 events against 1.905 expected. 9 later events after edge cut. | Fails the 32-pixel edge test. Exposure loss may contribute. PS1 single detection at 2.038″. Check edge losses and A1550 background. | Obtain an on-target spectrum only after source checks. |
| **[F13-026](xray/)**<br>X-ray<br>181.6779447 52.6628697 | 16 + 11 events against 1.947 expected. 7 later events after edge cut. | Fails the 32-pixel edge test. Exposure loss may contribute. Revisit JWST program 7140 when accessible. Check edge effects and PSF. | Obtain an on-target spectrum only after source checks. |
| **[F09-004](xray/)**<br>X-ray<br>205.9861513 41.916626 | 45 + 14 events against 1.016 expected. 14 later events after edge cut. | Near a catalog entry. Association uncertain. Subaru archive R+ catalog entry 0.77″ away in one reduction. | Validate the catalog pixels and registration. |
| **[F14-009](xray/)**<br>X-ray<br>170.0536587 18.3788198 | 34 + 24 events against 1.397 expected. 24 later events after edge cut. | Near a catalog entry. Association uncertain. Pan-STARRS DR2 single detection at 1.641″. | Validate the catalog pixels and registration. |
| **[F15-032](xray/)**<br>X-ray<br>355.2773374 0.3482411 | 12 + 31 events against 1.249 expected. 31 later events after edge cut. | Near a catalog entry. Association uncertain. DES DR2 entry at 1.97″. DR11 entry at 2.17″. | Validate the catalog pixels and registration. |
| **[F00-012](xray/)**<br>X-ray<br>15.1034676 28.0693899 | 23 + 19 events against 1.101 expected. 13 later events after edge cut. | Near a catalog entry. Association uncertain. Pan-STARRS DR2 single detection at 0.897″. | Validate the catalog pixels and registration. |
| **[F06-023](xray/)**<br>X-ray<br>158.6248913 59.9862053 | 14 + 16 events against 2.476 expected. 16 later events after edge cut. | Near a catalog entry. Association uncertain. Pan-STARRS DR2 single detection at 0.494″. | Validate the catalog pixels and registration. |
| **[F10-022](xray/)**<br>X-ray<br>173.3858054 48.2629638 | 13 + 14 events against 1.27 expected. 14 later events after edge cut. | Near a catalog entry. Association uncertain. Pan-STARRS DR2 single detection at 1.787″. | Validate the catalog pixels and registration. |
| **[F07-024](xray/)**<br>X-ray<br>162.909267 58.3139481 | 10 + 12 events against 1.46 expected. 12 later events after edge cut. | Near a catalog entry. Association uncertain. Pan-STARRS DR2 single detection at 0.707″. | Validate the catalog pixels and registration. |
| **[SPT northeast 14 and 236](ab/muse/)**<br>MUSE<br>62.814444 -48.311696<br>z = 0.431 | Extended oxygen south of WISEA J041115.33−481837.8. Hβ supports the gas redshift near 14. | Clumpy light and neighboring emitters complicate a stripped-gas interpretation. | Fit resolved doublet velocities and compare stellar continuum and gas. |
| **[ACT J0414 trials 228–230](ab/muse/)**<br>MUSE<br>63.542834 -46.209827<br>z = 1.486? | Multiple peaks around 9269 Å near Legacy 0635m462-5807. | Possible [O II] beside a known object. Conflicting photometric estimate and limited wavelength range. | Check second transition in infrared and deblend the source. |
| **[SPT J0411 A and B identity](ab/inversion/)**<br>MUSE<br>62.796127 -48.327938<br>z = 0.9219 | Two oxygen peaks and a faint curved bridge recur across four nights. Separate source reconstructions allow partial lensing. | Changing the foreground mass changes whether B’s peak repeats. Two gas velocity fields also predict the spectra. | Constrain the lens from other arcs and resolve matching stellar or gas knots on opposite sides. |

## Gas only

Line emission is supported. A separate object is unproven.

| Case | Evidence | Why it stopped | Next test |
|---|---|---|---|
| **J1319 southeast**<br>Quasar environments<br>199.797234 +9.847367<br>z = 6.128 | All six detector placements retain the oxygen excess. It is about 200 km/s bluer than inner gas. Emission at a cosmic age of about 904 Myr. | The connection to the host is inconclusive. A known eastern companion complicates priority. A missing bridge cannot demonstrate separation. | Look for a separate stellar core and a resolved independent gas tracer. Compare to the published companion coordinates. |
| **P184+01 east**<br>Quasar environments<br>0.349″ E 0.073″ N from QSO<br>z = 6.2136 | JWST oxygen and independent ALMA carbon both shift east with velocity. | Gas motion in the system is supported. No distinct continuum core. Rotation, outflow and interaction remain viable. | Obtain matched-resolution kinematics and stellar or dust imaging. |
| **COSMOS-Web 676074 outskirts**<br>Galaxy measurements<br>150.127744 +2.292665<br>z = 0.27893 | Five lines agree 1.54″ from the galaxy center. | Extended light connects to the galaxy and no second core is visible. | Reopen only if distinct stellar or kinematic evidence appears. |
| **[SPT northeast 224, 223 and 226](ab/muse/)**<br>MUSE<br>62.814360 -48.317362<br>z = 0.40975 | At 226 the strong oxygen and Hα lines are displaced by about +166 km/s relative to 224 across four blocks. | A separate galaxy is uncertain in the overlapping foreground light. Peak 223 appears connected to 224. | Resolve the continuum and compare a common velocity field with separate gas knots. |

## Known

Cataloged object or published association. Some measurements might merit further work.

| Case | Evidence | Why it stopped | Next test |
|---|---|---|---|
| **J0525 east**<br>Quasar environments<br>—<br>z = 6.5353 | Hydrogen and oxygen emission near the quasar. | JWST already lists the patch in two filters. J0525−2406.C1 may be the same feature. | Test the association against calibrated millimeter positions before any measurement claim. |
| **DESI pair 57**<br>Quasar pairs<br>—<br>z = 1.66432 | 34 kpc projected. Both target IDs match J1436+0512 in Jing et al. | Already published as a pair despite an empty initial catalog search. | Retain as a test for priority searches. |
| **Field2 peaks 11, 21 and 5**<br>X-ray<br>— | Public DESI quasar fits at 1.34159, 1.39253 and 0.71158 respectively. Peak 21 is less secure. | These are distinct from J232121. Peak 11 softness loses significance after 28 comparisons. Some zero-count visits missed the detector. | Use as association and coverage controls. Priority for the associations is open. |
| **COOL J0335−1927 peak 7**<br>Lensing<br>53.764756 −19.463879<br>z = 5.044 | Two MUSE programs recover the reported 5.1 line near 7347 Å in vacuum. The redshift is from SkyDex PR 1790. | Same archival data as the earlier report. F444W entry 572 at 1.204″ triggered our isolation cut. Pairing with 5.2 is conditional. | Retain as a blend-test control. No new discovery or lens claim. |
| **MACS J2129 systems 8 and 10**<br>Lensing<br>— | Multiple images recovered near 6576 Å (z ≈ 4.41) in a known lensed field. | Published lens identifications. No new image system or second source plane verified. | Keep as a positive control for future model tests. |
| **COSMOS-Web 688485 and 688484**<br>Lensing<br>— | Two cataloged galaxies 0.82″ apart at 0.2497 and 1.86747. The low redshift may add information. | A projection explains the alignment. No repeated images. A nearby X-ray source does not identify the foreground object. | Audit prior spectra of 688485 before any redshift claim. |
| **COSMOS-Web 688155, 688154, 688221**<br>Lensing<br>— | Three cataloged galaxies at 0.60739, 0.72933 and 0.72996. | Different line ratios in the farther pair and a demanding lens mass argue against repeated images. | Use for physical-size comparisons. Do not report a lens. |
| **N002 and N025**<br>Galaxy measurements<br>— | Candidate gas redshifts 0.80796 and 0.69404 north of J0100. | Both have JWST entries. Neither is one of the Chandra shortlist positions. | Review previous spectroscopy and blends if reporting a measurement. |
| **CANDELS UDS 5073**<br>Galaxy measurements<br>—<br>z = 0.80262 | Repeat oxygen emission gives a 7.04 Gyr lookback. | Cataloged imaging source. Measurement priority unresolved. | Search earlier spectroscopy by ID and position. |
| **[COOL J0542 foreground 7883](redshifts/)**<br>Galaxy measurements<br>85.738838 -21.424659<br>z = 0.4003 | Both [O III] lines on three nights. [O II] and Hα support z ≈ 0.4003–0.4004. Aperture position changes the fourth decimal. Lookback 4.42 Gyr. | Wider fits move the emission toward DR11 0857m215-7883, outside the initial search radius. No distinct new object. | Hold attribution until a joint extended-source fit accounts for wavelength-dependent registration. |
| **[COOL J0335 foreground 2311](redshifts/)**<br>Galaxy measurements<br>53.770215 -19.464430<br>z = 0.2601 | Hα, Hβ and [N II] recur in three disjoint groups on two nights including OB 4127005. Hα lies 0.16–0.18″ from DR10 2311. Lookback 3.14 Gyr. | DR11 0538m195-1628 matches DR10. The wider fit favors 2311 over nearby sources. Separate from LAE5a. | Consider only a measurement report with citations to both Legacy entries and prior field work. First redshift not established. |
| **[J0148 field F200W 5201](redshifts/)**<br>Galaxy measurements<br>27.166057 +6.013396<br>z = 1.0913 | [O II], [Ne III] and Hγ agree in 3 and 4 blocks. Combined line centers within 0.12″ of Webb. Lookback 8.29 Gyr. Half the light inside 0.6″ falls within 0.19″ in two bands. | Hubble Source Catalog v3 89173818 matches Webb within 0.092″. Imaging dates to 2010. No prior spectroscopic redshift identified. Hδ misses the split test. | Consider only a measurement report. Check VizieR and independent [O III] near 1.047 μm. Extra MUSE OB 3383187 has no valid target pixels. |
| **COOL J0542 and J1146 foreground**<br>Galaxy measurements<br>— | Legacy DR11 0857m215-7728 at about 0.6149 and DR10 1766p015-5264 at about 0.63466. | Both have imaging records. The second is a foreground galaxy in a quasar field. | Keep for redshift comparisons. |
| **GLIMPSE 22169**<br>Galaxy measurements<br>342.162082 -44.530323<br>z = 0.58349 | Four reserved blocks place both oxygen lines on the fainter compact peak. | Cataloged and close to a probable Hubble variable. Blending complicates variability. Redshift priority open. | Check prior spectra and deblend time-series photometry. |
| **UNCOVER 60392 and 59230**<br>Galaxy measurements<br>— | 60392 has a prior grism value 4.30041. Multiple lines at 59230 support 0.22276. | Both have prior images. Lyα at the former does not establish a new systemic redshift. | Use to test high-redshift aliases and photometric errors. |
| **Hubble 32746303**<br>Galaxy measurements<br>—<br>z = 0.62771 | Oxygen and hydrogen agree on two nights. | Hubble already recorded the source. The redshift may still add information. | Check prior measurements at the exact position. |
| **E0441–5173**<br>Galaxy measurements<br>— | Three-night line and nearby faint JWST peak. | DAWN PRIMER-COSMOS west 55439, previously 28080, lies 0.019″ from the infrared peak. The line host remains ambiguous. | Deblend from 55370. Do not call the infrared source uncataloged. |
| **Coma field A, B, C and Nancy x156y57**<br>Galaxy measurements<br>— | Gas redshifts about 0.40957, 0.50272, 0.51576 and 0.8438 respectively. | Useful measurements of previously imaged targets. Blending complicates A and an XMM match alone cannot establish an AGN. | Keep as controls for size and redshift measurements. |
| **GS347 and Abell S1063**<br>Distant emitters<br>— | The known GS_4891 group was recovered at about 3.703. | Seven extra GS347 trial redshifts failed convincing repetition. The additional slit checks gave no new identification. | Keep the group as a control and require independent spectra for new members. |
| **[AS2UDS0116.0](ab/alma/)**<br>Millimeter<br>34.333457 -5.218260<br>z = 2.2225 | CO(3–2) in three independent observations. KAOSS reports Hα at 2.223 and earlier CO at 2.222. | Known source. Direct spectra resolve a conflicting 2.3855 catalog value. | Use as a positive control for line and velocity recovery. |
| **[SPT central 258](ab/muse/)**<br>MUSE<br>62.796377 -48.330882<br>z = 1.4736 | Oxygen doublet near 9224 Å. Euclid SPE already gives 1.47354 at 0.37″. | Existing spectroscopic estimate, moderate reliability. | Use as a control. Verify with other lines if refining the redshift. |

## Control

Comparison experiment.

| Case | Evidence | Why it stopped | Next test |
|---|---|---|---|
| **DESI lower-z group 1**<br>Large groups<br>192.71491 +1.97251<br>z = 1.66283 | 37 members spanning 166.6 comoving Mpc at the original linking length. 35 remain connected after spectral checks. | Four of six clustered simulations also reach at least 37 members. Changing the link changes membership sharply. | Use for calibration. Any claim needs independent tracers, matched simulations and a membership audit. |
| **DESI higher-z chains**<br>Large groups<br>— | Two leading chains of 25 at mean z 2.14716 and 2.12861. 319 groups of at least ten in the parent search. | 30 of 99 shuffles have an equal or larger maximum. Aggregate clustering does not validate a particular structure. | Keep the full comparison sample and test graph stability before ranking individual groups. |
| **DESI higher-z group 71**<br>Large groups<br>— | Strongest joint count among 319 associations. One extra quasar and two carbon absorber sightlines. | 576 of 1,999 shuffles have an equally strong result somewhere. No exceptional group established. | Retain as an environmental study. Absorber sightlines do not count as new members. |

## Rejected

The proposed interpretation failed a check.

| Case | Evidence | Why it stopped | Next test |
|---|---|---|---|
| **E0525 A**<br>Rejected tests<br>—<br>z = 0.89449 | Strong oxygen-like emission on the outskirts of a known galaxy. | Consistent with disk rotation. Rejected as a separate object. | Require a resolved separate core or independent kinematics. |
| **ESO 362-21 apparent pairs**<br>Rejected tests<br>— | A dramatic pair appeared to repeat across two blocks. | A deep negative spike at 7997 Å generated positive peaks under continuum subtraction. All four positive pair trials failed native-channel checks. | Inspect unsubtracted spectra and negative controls in every new search. |
| **J1319 z≈5.244 trial**<br>Rejected tests<br>— | The combined cube suggested another source. | A single exposure dominated the spike. The southeast gas at 6.128 is a separate result. | Require independent exposure recovery. |
| **MACS J2129 M024**<br>Rejected tests<br>— | An apparent repeat lay beside a deep negative trough. | Likely processing residual at the position of M003. Other screened positives had Hubble neighbors. | Preserve the negative feature as an artifact control. |
| **MUSE-JELS recurring pattern**<br>Rejected tests<br>— | A repeat looked real in multiple fields. | A similar position relative to the field center recurs in 11 different pointings. Sky coordinates differ. | Reject a celestial interpretation of the repeated pattern. Check detector coordinates routinely. |
| **NIRSpec adjacent traces**<br>Rejected tests<br>— | Seven positive pair hypotheses in four spectra out of 969 processed. | Negative controls reached a stronger maximum. 204 of 1,173 spectra remain untested after archive errors. | Keep failed downloads separate from negative results. Retry only with improved quality controls. |
| **[UDS16442 eastern knot](ab/alma/)**<br>Millimeter<br>0.60″ east of AS2UDS0116.0 | Discovery contrast 7.30. Independent cubes give 2.11 and −0.02. | The fixed peak failed both independent tests. Webb shows extended light. | Reconsider only with additional resolved molecular gas imaging. |
