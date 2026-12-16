# Open research

[← Astro](../README.md) · [All decisions](REGISTER.md) · [Filter the CSV](cases.csv) · [Next observing fields](next/) · [Findings](../findings/)

Use this folder to pick up an unfinished investigation. Start with the observation IDs, check what has already failed, and look for evidence that could change the decision. The register includes grouped searches, comparison samples, known sources and rejected interpretations. Its row count is not a count of discoveries.

[Tracks A and B](ab/) cover ALMA, Webb and MUSE. Two candidate reports are in the [findings index](../findings/). The register retains controls, gas features and ambiguous identifications from the same searches.

## Where another observation could help

| Investigation | What we have | Most useful next test |
|---|---|---|
| [J0148 peak 8](peak-8/) | Oxygen and hydrogen at z ≈ 0.49958 near a faint northeast peak. | Resolve both peaks spectroscopically. They might be parts of the same galaxy. |
| [F02-003](f02-003/) | Ten Chandra observations, 76 retained events and no secure counterpart. | Independent deep optical imaging followed by a spectrum of a secure match. |
| [Four repeat lines](lines/) | J0148 at 7382.5 Å, two COSMOS positions and the SN Nancy field. | Find a predicted companion line in disjoint exposures. Test blends and sky residuals. |
| [Other Chandra leads](xray/) | Pilot counts and observation-level data for the later survey. | Check detector coverage and catalog positions before assigning hosts. |
| [Three cataloged galaxies](redshifts/) | Possible spectroscopic measurements at known positions. | Find a previous spectrum or independently test the proposed redshift. |

The [register](REGISTER.md) also includes pulsar leads, lens searches, quasar pairs and groups. Check the [known cases](REGISTER.md#known) and [rejected tests](REGISTER.md#rejected) before rerunning a search.

## How to contribute

1. Pick an ID from [cases.csv](cases.csv). Use the reported coordinates plus the relevant registration uncertainty. A blank redshift means the row has no single adopted value.
2. Look up the original exposure IDs at [ESO](https://archive.eso.org/scienceportal/home), [MAST](https://mast.stsci.edu/portal/Mashup/Clients/Mast/Portal.html) or [Chandra](https://cda.harvard.edu/chaser/). A mosaic made from the same frames adds no independent exposures. Check published tables and SkyDex for the position and its aliases.
3. Propose a change with the case ID, observation identifiers, public URLs, method, uncertainties, negative results and evidence for or against the interpretation. Include a small table or reproducible script. Keep large downloads out of Git.
4. Update the row in `cases.csv` and its review date. For new work, add a short report code to [sources.csv](sources.csv). Run `python3 research/build.py` from the repository root and include the updated `REGISTER.md`. Check the snapshot with `python3 research/verify.py`. Keep the original failed test in the history when a later analysis changes the result.

The report codes identify the original analysis rounds. This public selection includes compact evidence for the linked cases. Some older rows have only the decision summary. A blank position can denote a group or an unresolved coordinate. Do not assign a neighboring object's redshift to a candidate.

[Emission-line checks](../skills/emission-line-vet/SKILL.md) · [X-ray checks](../skills/xray-vet/SKILL.md) · [Infrared checks](../skills/infrared-vet/SKILL.md)
