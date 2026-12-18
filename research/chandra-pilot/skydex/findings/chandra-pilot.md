---
id: chandra-pilot
name: Two recurring Chandra peaks in pilot fields
short_description: The X-ray signal persists as the telescope moves the sky across different detector pixels.
claim: BOSS1244 SW peak 6 and AT 2024qfm field peak 14 retain 75 and 32 events respectively after an edge cut.
claim_type: candidate
kind: X-ray source candidates
moving: false
discoverer: Kevin (@kevingil)
discovered_date: '2026-12-17'
coords:
  ra_deg: 190.826076
  dec_deg: 35.881096
identifiers: []
viewer: data-plot
viewer_data:
  plot:
    mode: scatter
    x_label: Visit in time order
    y_label: Aperture events
    series:
    - label: BOSS1244 SW peak 6
      points:
      - - 1
        - 15.0
      - - 2
        - 19.0
      - - 3
        - 16.0
      - - 4
        - 25.0
    - label: AT 2024qfm field peak 14
      points:
      - - 1
        - 5.0
      - - 2
        - 6.0
      - - 3
        - 2.0
      - - 4
        - 7.0
      - - 5
        - 5.0
      - - 6
        - 2.0
      - - 7
        - 3.0
      - - 8
        - 3.0
summary_rows:
- label: Shown
  value: BOSS1244 SW peak 6
- label: Limit
  value: Neither optical counterpart is secure.
reproduce:
  command: python3 findings/code/chandra-pilot/verify.py
  data_inputs: Public Chandra ACIS evt2 files by ObsID in events.csv. Optional raw replay with numpy and astropy using
    python3 events_check.py DATA_DIRECTORY from the code folder. Run pilot_replay.py with the same directory and scipy
    to recover the selection.
  files:
  - path: findings/code/chandra-pilot/events.csv
    label: events.csv
  - path: findings/code/chandra-pilot/events_check.py
    label: events_check.py
  - path: findings/code/chandra-pilot/manifest.csv
    label: manifest.csv
  - path: findings/code/chandra-pilot/nearby.csv
    label: nearby.csv
  - path: findings/code/chandra-pilot/photometry.csv
    label: photometry.csv
  - path: findings/code/chandra-pilot/pilot.csv
    label: pilot.csv
  - path: findings/code/chandra-pilot/pilot_replay.py
    label: pilot_replay.py
  - path: findings/code/chandra-pilot/positions.csv
    label: positions.csv
  - path: findings/code/chandra-pilot/verify.py
    label: verify.py
  - path: findings/code/chandra-pilot/xsummary.csv
    label: xsummary.csv
credit:
  observed_by: Public Chandra ACIS evt2 files by ObsID in events.csv. Optional raw replay with numpy and astropy using
    python3 events_check.py DATA_DIRECTORY from the code folder. Run pilot_replay.py with the same directory and scipy
    to recover the selection.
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
  - Legacy DR11
  - Pan-STARRS
  result: 'Peak 14 lies about 356″ from the peak 8 association in [SkyDex #1825](https://github.com/macrogrants/skydex/pull/1825).
    The field names identify the pointings. The replay covers these two fields only. Neither cluster membership nor
    a transient connection follows. Priority remains open.'
reported_to: not yet
batch_count: 2
---

## Plain-language summary

The X-ray signal persists as the telescope moves the sky across different detector pixels. BOSS1244 SW peak 6 and AT 2024qfm field peak 14 retain 75 and 32 events respectively after an edge cut.

## Methods

We replayed the two fields containing these selections. Early 2″ apertures with at least ten events gave 27 and 32 maxima after merging. Later counts of at least eight in at least two visits and a field-adjusted binomial tail below 0.001 retained 21 and 23. We revisited two selected positions with good grades at 0.5–7 keV and a 5–12″ background ring in place of 6–15″.

## Measured

Four BOSS visits give 34 + 41 against 0.57 expected. All survive a 32-pixel chip-edge cut. Legacy r contrast falls from 3.16 to 1.55 at the X-ray centroid. Pan-STARRS gives 1.26 there. Eight visits in the AT field give 20 + 13 against 1.28. One later event fails the edge cut. All twelve input hashes match the original uncompressed lists.

| Reference | RA (°) | Dec (°) |
|---|---:|---:|
| BOSS1244 SW peak 6 | 190.826076 | 35.881096 |
| AT 2024qfm field peak 14 | 350.290023 | 11.990885 |

## Interpretation

Peak 14 lies about 356″ from the peak 8 association in [SkyDex #1825](https://github.com/macrogrants/skydex/pull/1825). The field names identify the pointings. The replay covers these two fields only. Neither cluster membership nor a transient connection follows. The selection statistic assumes locally uniform exposure and accounts only for the grid peaks within each field. Neither optical survey establishes the second host and the CFHT cutout failed with HTTP 503. Deeper registered imaging could test both associations.

## Reproduction

Coordinates are ICRS extraction references. The viewer centers on BOSS1244 SW peak 6. Run the attached Python check to reproduce the numerical comparisons from derived tables. It does not reduce the raw observations. The position table uses 10.8″ SIMBAD and NED cones and 10″ VizieR Gaia DR3 cones. Blank separations indicate no match in the cone. SIMBAD results came from IDIA after automated lookups failed. Nearby catalog redshifts apply only to their listed sources.
