---
id: chandra-survey
name: Three recurring Chandra survey peaks
short_description: Repeated X-ray counts locate three sources whose visible counterparts are uncertain.
claim: F02-003 retains 76 events after reprocessing, while fixed apertures recover 32 at F15-031 and 29 at F13-027.
claim_type: candidate
kind: X-ray source candidates
moving: false
discoverer: Kevin (@kevingil)
discovered_date: '2026-12-17'
coords:
  ra_deg: 9.487617
  dec_deg: -6.920391
identifiers: []
viewer: data-plot
viewer_data:
  plot:
    mode: scatter
    x_label: Visit in table order
    y_label: Retained events
    series:
    - label: F02-003
      points:
      - - 1
        - 15.0
      - - 2
        - 5.0
      - - 3
        - 1.0
      - - 4
        - 4.0
      - - 5
        - 13.0
      - - 6
        - 6.0
      - - 7
        - 6.0
      - - 8
        - 13.0
      - - 9
        - 7.0
      - - 10
        - 6.0
summary_rows:
- label: Shown
  value: F02-003
- label: Limit
  value: No secure host, class or distance.
reproduce:
  command: python3 findings/code/chandra-survey/verify.py
  data_inputs: Public Chandra ACIS evt2 files by ObsID in events.csv. Optional raw replay with numpy and astropy using
    python3 events_check.py DATA_DIRECTORY from the code folder. F02-003 uses separate CIAO 4.19.0 reprocessing of
    proposal 24700319 summarized in cleaned.csv.
  files:
  - path: findings/code/chandra-survey/cleaned.csv
    label: cleaned.csv
  - path: findings/code/chandra-survey/detector.csv
    label: detector.csv
  - path: findings/code/chandra-survey/events.csv
    label: events.csv
  - path: findings/code/chandra-survey/events_check.py
    label: events_check.py
  - path: findings/code/chandra-survey/fields.csv
    label: fields.csv
  - path: findings/code/chandra-survey/manifest.csv
    label: manifest.csv
  - path: findings/code/chandra-survey/multiplicity.csv
    label: multiplicity.csv
  - path: findings/code/chandra-survey/nearby.csv
    label: nearby.csv
  - path: findings/code/chandra-survey/photometry.csv
    label: photometry.csv
  - path: findings/code/chandra-survey/positions.csv
    label: positions.csv
  - path: findings/code/chandra-survey/verify.py
    label: verify.py
  - path: findings/code/chandra-survey/visits.csv
    label: visits.csv
  - path: findings/code/chandra-survey/xsummary.csv
    label: xsummary.csv
credit:
  observed_by: Public Chandra ACIS evt2 files by ObsID in events.csv. Optional raw replay with numpy and astropy using
    python3 events_check.py DATA_DIRECTORY from the code folder. F02-003 uses separate CIAO 4.19.0 reprocessing of
    proposal 24700319 summarized in cleaned.csv.
  measured_by: Kevin (@kevingil), with OpenAI Codex
  found_by: Kevin (@kevingil), with OpenAI Codex
data:
  survey: Chandra Data Archive, ACIS
  release: Public archival data through 17 December 2026
  usage_rules: Credit NASA/CXC and the original Chandra teams. Retain ObsIDs when reusing the measurements.
known_check:
  date: '2026-12-17'
  sources:
  - SkyDex
  - SIMBAD
  - NED
  - VizieR Gaia DR3
  - ESA Sky
  - Chandra Source Catalog
  - DES
  - CatWISE
  result: The F02 visits postdate the CSC 2.2 cutoff. The DESI redshift 23.89″ away cannot be assigned to F02. Neighbor
    apertures overlap and cannot provide independent association probabilities. Priority remains open.
reported_to: not yet
batch_count: 3
---

## Plain-language summary

Repeated X-ray counts locate three sources whose visible counterparts are uncertain. F02-003 retains 76 events after reprocessing, while fixed apertures recover 32 at F15-031 and 29 at F13-027.

## Methods

Survey 01 recorded 848 peaks in 20 fields, 315 repeats and 17 screened candidates. We revisited three. For F02 we compared the ten archived visit counts with VFAINT processing, gain files and detector motion. For the other two we used 0.5–7 keV good grades, 2″ circles, a 5–12″ ring and a 32-pixel edge test.

## Measured

F02 drops from 77 to 76 against 1.86 expected (88 off events scaled by 4/189). The plot shows the reprocessed counts. The original validation had 39 on and 62 off. The excess survives the recorded grid trials under the uniform background model.

F15 has 12 + 20 against 2.39. The original screen gave 12 + 19. ObsIDs 28303 and 28672 change from 12 to 11 and 7 to 9. The earlier event membership is unavailable. Changing the off ring alone cannot change the on count. The DES position 2.62″ away gives three events.

F13 has 16 + 13 against 1.92, with two events at the CatWISE position 3.85″ away. A second concentration at (+5″, −14″) contains 19 events. Excluding its 2″ circle leaves the nominal ring unchanged. A 6–15″ ring predicts 1.71 events.

| Reference | RA (°) | Dec (°) |
|---|---:|---:|
| F02-003 | 9.487617 | -6.920391 |
| F15-031 | 355.3031536 | 0.320394 |
| F13-027 | 181.5380544 | 52.6724381 |

## Interpretation

The F02 visits postdate the CSC 2.2 cutoff. The DESI redshift 23.89″ away cannot be assigned to F02. Neighbor apertures overlap and cannot provide independent association probabilities. Both fixed-aperture totals survive the edge test. These are selected peaks without new exposure or PSF modeling. Deeper imaging and a spectrum at a registered counterpart would test the associations.

## Reproduction

Coordinates are ICRS extraction references. The viewer centers on F02-003. Run the attached Python check to reproduce the numerical comparisons from derived tables. It does not reduce the raw observations. The position table uses 10.8″ SIMBAD and NED cones and 10″ VizieR Gaia DR3 cones. Blank separations indicate no match in the cone. SIMBAD results came from IDIA after automated lookups failed. Nearby catalog redshifts apply only to their listed sources.
