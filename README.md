# Astronomy

Observations, measurements and reproducible searches for astronomical sources. The [research register](research/) keeps unresolved cases, known matches and rejected tests available for follow-up.

## Findings

[Six merged SkyDex findings](findings/) · [Decisions on all 15 previous reports](research/surveys/assessment/).

| Image | Title | Description | Folder |
| --- | --- | --- | --- |
| [<img src="findings/roman-j034258-470415/images/solar_render.png" width="240" alt="Solar-Render 3D volumetric visualization and NASA Roman WFI multi-epoch difference inset of Roman J034258.44-470415.4">](findings/roman-j034258-470415/) | **Roman J034258.44-470415.4** | A 7-band actively rising (`+11.3 d`) high-redshift (`z ≈ 1.1`) supernova candidate in NASA Roman WFI Program 1089, `1.41″` (`~11.5 kpc`) west of a red DES host galaxy (`+39.2σ` `F106` / `+20.8σ` `F158` raw difference monopoles across 2 detectors). Merged on [SkyDex](https://github.com/macrogrants/skydex/pull/5005). | [Read investigation](findings/roman-j034258-470415/) |
| [<img src="findings/roman-j033124-525200/images/solar_render.png" width="240" alt="Solar-Render 2.4m Fraunhofer PSF visualization and NASA Roman WFI discovery inset of Roman J033124.43-525200.5">](findings/roman-j033124-525200/) | **Roman J033124.43-525200.5** | A 23.3-mag five-band optical+IR hot thermal transient (`T_obs = 7,930 K`) in NASA Roman WFI Program 1061 (`Abell 3128`), `> 2.25 mag` brighter than Legacy DR10 (`r 5σ = 25.57`), verified across 35 individual exposures spanning `3,770` detector pixels. Merged on [SkyDex](https://github.com/macrogrants/skydex/pull/5004). | [Read investigation](findings/roman-j033124-525200/) |
| [<img src="findings/roman-j022819-062746/images/solar_render.png" width="240" alt="Solar-Render 3D volumetric visualization and NASA Roman WFI discovery inset of Roman J022819.08-062746.7">](findings/roman-j022819-062746/) | **Roman J022819.08-062746.7** | A 23.3-mag off-nuclear supernova candidate discovered on the SE border of NASA Roman WFI Program 1400 (`XMM-LSS`), `1.26″` (`~9.7 kpc`) west of a `z ≈ 0.79` host galaxy with a `T_rest ≈ 10,800 K` five-band blackbody SED. Merged on [SkyDex](https://github.com/macrogrants/skydex/pull/4966). | [Read investigation](findings/roman-j022819-062746/) |
| [<img src="findings/tic-45918514/images/cd40-5673-binary-toscale.png" width="240" alt="To-scale interacting binary model of CD-40 5673">](findings/tic-45918514/) | **CD-40 5673 (TIC 45918514)** | A bright emission-line star hides a 31.11-day interacting ellipsoidal binary across 11.5 years of Gaia DR4 and TESS photometry (`1.89×` red-rising wave). Merged on [SkyDex](https://github.com/macrogrants/skydex/pull/2870). | [Read investigation](findings/tic-45918514/) |
| [<img src="findings/spt0411-pair/images/horologium.png" width="240" alt="One catalog outline and two peaks of light">](findings/spt0411-pair/) | **SPT J0411 · One galaxy or two?** | Two galaxies may overlap in one Euclid catalog entry. Their light may have left nearly 900 million years apart. | [Watch the animation](findings/spt0411-pair/) |
| [<img src="findings/chandra-j232121-115415/images/events.png" width="240" alt="Two Chandra event maps and the CFHT optical image">](findings/chandra-j232121-115415/) | **J232121.35+115414.9** | Eight Chandra observations point to a faint optical source in older CFHT images. We reported the candidate association to [Skydex](https://github.com/macrogrants/skydex/pull/1825). Its nature and distance remain unknown. | [Read investigation](findings/chandra-j232121-115415/) |

## Open research

[Submission queue](findings/queue.csv) · [Current assessment ledger and catalog checks](research/surveys/review/)

- [Supernova & kilonova transient searches (AstroCubeSTWM v0.11 + NASA Roman WFI)](research/surveys/supernovae-kilonovae/tess-astroloop/) include our Pure MLX + C++20 native TESS FFI stack (`12×` speedup, weights excluded) and direct-S3 multi-band Roman discovery pipeline.
- [ALMA and MUSE searches](research/surveys/ab/) include signed trials, prior identifications and the lens geometry test.
- [Research handoffs](research/) include J0148 peak 8, F02-003 and previously cataloged galaxies with potential redshift measurements.
- [Search register](research/REGISTER.md) lists what repeated, why a claim stopped and what could change the decision. [Download the CSV](research/cases.csv).
- [Next searches](research/surveys/next/) lists public ALMA and MUSE observations, prior reports and tests to run before interpreting a signal.

Start work in `research/`. When a claim is ready to share, put the report and reproducible evidence under `findings/<project-name>/` and add it above. Keep a link to any public submission in the report.

## Skills

| Skill | When to use it | What it does |
| --- | --- | --- |
| [finding-review](skills/finding-review/SKILL.md) | Is this object new? | Coordinates checks of identity, priority, distance and form. Unresolved cases can be shelved. |
| [demo-recording](skills/demo-recording/SKILL.md) | Making or revising a public video of a finding | Plans the story, credits instruments, explains measurements and checks the finished cut at phone size. |
| [SkyDex report-astro-discovery](https://github.com/macrogrants/skydex/blob/main/report-astro-discovery.md) | Can we report this observation? | Use the upstream skill. See the separate [50-position review](research/surveys/skydex/) for candidate measurements and remaining checks. |
| [xray-swarm](skills/xray-swarm/SKILL.md) | Starting an X-ray search across many fields | Divides the search into fields, sets selection criteria, and reserves observations for independent checks. Records which candidates passed or failed and why. |
| [xray-vet](skills/xray-vet/SKILL.md) | Evaluating one X-ray candidate | Checks catalogs and prior reports, tests for detector artifacts, and assesses the evidence for variability, pulsations, and possible counterparts. |
| [emission-line-vet](skills/emission-line-vet/SKILL.md) | Checking faint galaxies and possible lensed images | Isolates oxygen and hydrogen lines, tests nearby contaminants and checks whether a lens model explains repeated images. |
| [infrared-vet](skills/infrared-vet/SKILL.md) | Checking for infrared light at a known position | Calibrates images with field stars, measures flux at the target and comparison positions, and tests whether noise or nearby sources could explain the signal. |

The [X-ray visit test](skills/xray-vet/references/low-count.md#reproduce-a-temporal-diagnostic) and [infrared photometry guide](skills/infrared-vet/references/photometry.md) include examples that run offline with Python, NumPy, and SciPy.

## Research tools

The [xrayhunt guide](xrayhunt/) covers offline benchmarks, Chandra image screening, Fermi counterpart ranking, hardness estimates and reproducible CLI and MCP runs. The [original X-ray search plan](PLAN.md) records the first experiments.

<details>
<summary>Run the xrayhunt CLI and MCP server</summary>

From the repository root, use Python 3.10 or newer to search public archives including HEASARC, VizieR, SIMBAD, and Gaia.

```bash
pip install -e '.[mcp]'
xrayhunt catalogs
xrayhunt cone 4xmm 83.633 22.014 --radius 60
xrayhunt known 83.633 22.014 --err 1
xrayhunt hunt fermi-unassoc --limit 25
claude mcp add xrayhunt -- xrayhunt-mcp
```

Review `xrayhunt_runs/query_log.jsonl` for the query history. Failed lookups appear as errors so they can be distinguished from searches with zero matches.

</details>
