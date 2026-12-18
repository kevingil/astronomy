# Open research

[SkyDex observation review of the original 50 positions](skydex/) · Object novelty and publication eligibility are separate decisions.

[Targeted follow-up of all ten outstanding positions](review/ten/) · All ten shelved pending new evidence.

[Current 54-position review](review/) · [Per-position decisions and next tests](review/ledger.csv) · [Submission queue](../findings/queue.csv)

[Roman imaging check](roman/) · Three positions with usable images across two dates. The SPT and ACT search positions lack indexed Roman coverage.

[SPT northeast trial 379](spt-ne/isolated/) · The 7059 Å feature repeats. Its distance and physical identity remain open. [One-page report](spt-ne/isolated/signal.pdf)

**[Updated identification check](spt-ne/perimeter/priority/field/epochs/)** · Euclid Q1 contains separate detections of 242, 84 and 89. Earlier reports describe the search before the frame catalogs were inspected. Prior spectroscopy remains a separate question.

[Secondary peaks in the two SPT fields](deblend/segments/) · 61 positions with repeat lines, 13 with localized emission. Includes the Roman footprint and southern catalog checks for peak 242.

[← Astro](../README.md) · [All decisions](REGISTER.md) · [Filter the CSV](cases.csv) · [Next observing fields](next/) · [Findings](../findings/)

Use this folder to pick up an unfinished investigation. Start with the observation IDs, check what has already failed, and look for evidence that could change the decision. The register includes grouped searches, comparison samples, known sources and rejected interpretations. Its row count is not a count of discoveries.

[Tracks A and B](ab/) cover ALMA, Webb and MUSE. The [assessment](assessment/) explains why the earlier reports are retired. The register retains controls, gas features and ambiguous identifications from the same searches.

## Expanded search for distinct galaxies

[Read the four-page evidence brief](evidence-brief.pdf) for the Carousel Lens candidate, SPT northeast trial 95, the known quasar lens, SPT northeast 84 and ESO 399-20.

| Field | Result |
|---|---|
| [SPT northeast foreground galaxy](spt-ne/perimeter/priority/evidence.pdf) | Five gas features and resolved light coincide at z ≈ 0.32047. The brighter neighbor lies at z ≈ 0.4240. [Euclid detected both peaks](spt-ne/perimeter/priority/field/epochs/). |
| [Resolved plume in SPT northeast](deblend/plume.pdf) | The gas velocity changes over 3–11″ south of the galaxy. The identity of peak 89 on the plume remains open. |
| [SPT northeast](spt-ne/) | Trial 84 has four convincing lines and a resolved optical profile. Legacy Surveys DR11 contains a plausible counterpart. Trial 116 lacks a secure stellar host. |
| [SPT northeast carbon 95](spt-ne/carbon/) | Gas near z ≈ 2.6627 lies about 0.39″ from a bright Euclid source. Euclid lens inspectors previously marked the arc region. |
| [Carousel Lens optical trial 2](more-muse/des0603/) | Gas near z ≈ 0.4956 lies beside a z ≈ 1.432 arc. Hubble and Euclid recover the same faint knot. Its shape and identity remain uncertain. |
| [ESO 399-20](more-muse/eso399/) | The northern knot repeats on five nights at z ≈ 0.02584. Its velocity fits the host disk. |
| [eRASS1 J050129.5−073309](more-muse/erass/) | Calcium absorption places the brighter central galaxy near z ≈ 0.770. Both central light peaks have Hubble entries. |
| [SPT-CLJ2040 fieldW](more-muse/spt-west/) | All four positive repeats have plausible Hubble counterparts. |
| [SPT-CLJ2040 second pointing](more-muse/spt-west-b/) | Five positive repeats at three positions, all near Hubble or Webb entries. |
| [SPT adjacent pointing](spt-core/) | Both positive outer repeats fall on a single cataloged system. Their line assignments disagree. |
| [ACT J0414](act-dr11/) | Peak 192 has extended light. Neither additional emission nor absorption securely confirms its oxygen interpretation. |
| [GS347](gs347/) | Three off-center multi-line peaks are close to existing Webb catalog positions. |
| [SPT doublet search](oxygen/) | Native spectra recover the inner pair. None of the other isolated peaks has persuasive support in three transition groups. |
| [Webb repeat visits](repeat-ifu/) | Two programs detect gas at z ≈ 6.5211 west of J0224. A resolved stellar host and novelty remain unconfirmed. |
| [UDS](more-muse/uds/) | Six positive peaks repeated. Two trace a velocity gradient across one cataloged galaxy. |
| [FCC 224](more-muse/leda/) | All five positive repeats lie close to Hubble catalog positions. |
| [SPT0421 south](more-muse/south/) | A wider map links three apparent offsets to the same bright source. |
| [SPT0421 north](more-muse/spt-north/) | The only repeat matches a Hubble source after a wider registration check. |
| [SPT blue lines](blue/) | Five positive repeats recover the inner system and conflicting line assignments at one catalog position. |
| [J0100 southwest](more-muse/j0100/) | A single asymmetric line at 7421 Å repeats. No secure companion line or resolved host. |
| [Perpendicular grisms](cross-grism/) | One of 40 SMACS positive repeats is clear of catalog positions. It falls on a diffraction spike. |
| [Hubble Ultra Deep Field](cross-grism/hudf/) | The grism search recovered JADES-GS NS 18090. A stricter footprint search returned no candidates. |
| [Abell 370](cross-grism/a370/) | A Gaia star accounts for the only repeat across filters. None of nine offset positions passed. |
| [SPT ultraviolet tests](spt-ne/uv/) | One positive repeat in 86 signed trials across two pointings. A neon doublet supports a lower redshift near 0.431. |
| [LRD-1 in Abell 2744](more-muse/lrd1/) | Wider line maps associate all three edge repeats with known Webb positions. |
| [LRD-2 in Abell 2744](more-muse/lrd2/) | Five optical repeats are close to Webb detections. The isolated 6358.75 Å peak failed validation. |
| [South of REBELS-25](cross-grism/rebels/) | Two emission peaks near z ≈ 7.074. Northern F200W light repeats. Separate stellar hosts and priority remain open. |

The [multi-night field inventory](more-muse/) ranks additional targets by spectral coverage and lists overlapping public images.

The [offline check](spt-ne/verify.py) verifies both SPT trial lists, the separation of exposures and the DR11 exclusion. The [additional field inventory](spt-ne/multinight.csv) compares MUSE release records with nearby JWST pointings.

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
