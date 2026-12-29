# X-ray follow-up

[Targeted results for the four X-ray positions](../review/ten/) supersede the initial tasks below.

[← Research](../../) · [Positions and decisions](../../cases.csv) · [Chandra archive](https://cda.harvard.edu/chaser/)

Two searches use **different numbering systems**. Use the full case ID when comparing them. The event counts describe the original screening apertures, before detailed reprocessing.

| Pilot peak | ICRS degrees | Early + late events | First independent check |
|---|---|---|---|
| BOSS1244 SW 6 | 190.826076, +35.881096 | 34 + 41 | [Field 0 observations](pilot-field0.txt). Inspect detector coordinates across visits and check modern X-ray catalogs. The 8.45″ gap to a Legacy source in one screen is insufficient. |
| AT 2024qfm field 14 | 350.290023, +11.990885 | 20 + 13 | [Field 2 observations](pilot-field2.txt). Check backgrounds and deep optical registration. This is distinct from the published J232121 association. |

The [pilot table](pilot.csv) gives on and off counts for discovery and validation. Each observation list records ObsID, event filename, SHA-256 and date.

For Survey 01 use [fields](fields.csv) and [visits](visits.csv). The two digits following F identify the survey field. F15-031 and F13-027 survive the 32-pixel edge test. Check the DES neighbor at 2.62″ and the CatWISE neighbor at 3.85″ respectively. A neighboring spectrum does not supply a distance. For F02-003 see the [separate reprocessing](../../f02-003/). Follow the [low-count checks](../../../skills/xray-vet/references/low-count.md) before interpreting variability.
