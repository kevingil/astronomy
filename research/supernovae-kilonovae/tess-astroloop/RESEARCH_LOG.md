# AstroLoop & AstroLoop-SNKN — Research Intelligence, References & Roadmap Log

Living knowledge base tracking competitive benchmarks, astronomy software/literature references, verified architectural discoveries, real-sky completeness audits, and next-iteration upgrades for `tess-astroloop`.

---

## 1. Key Literature, Pipelines & Open-Source References

| Resource / Paper | Type | Key Takeaway & Relevance to `tess-astroloop` |
|---|---|---|
| **TESSreduce** ([github.com/CheerfulUser/TESSreduce](https://github.com/CheerfulUser/TESSreduce); Ridden-Harper et al.) | Open-source TESS DIA pipeline | Transient-focused TESS FFI reduction: smooth background + strap removal, image alignment, and static-reference difference imaging that preserves 15–27d slow SNe without CPM self-subtraction. **Action:** Use as an independent reduction cross-check on top `VETTED_REAL_CANDIDATE`s before TNS reporting. |
| **TESSELLATE** (Roxburgh, Ridden-Harper et al.) | Untargeted TESS blind search | Sector-wide untargeted blind FFI search built on TESSreduce targeting FBOTs, GRB afterglows, shock cooling, and asteroids + citizen-science (*Cosmic Cataclysms*) / CNN real-bogus filtering. **Action:** Adopt untargeted `119×119` super-stamp scanning in Phase 3 to multiply effective galaxy-years `5–10×` per MAST call. |
| **ISIS / MIT TESS DIA** (Alard & Lupton; Fausnaugh+2023, *ApJ* 956, 108, VizieR `J/ApJ/956/108`) | Gold-standard DIA & TESS SN catalog | Reference-frame difference imaging across TESS FFIs + catalog of real TESS supernovae (used in our Dev/Lockbox-Bench v2). |
| **ASTROMER** (Donoso-Oliva et al.) & **ATAT** | Open-source astro time-series Transformers | Self-supervised 1D light-curve foundation models (`~0.7M–5M` params) trained mainly on ground-based surveys (`MACHO`, `OGLE`, `ZTF`, `PLAsTiCC`). Operate on pre-extracted 1D light curves only (not 3D TESS pixel cubes / off-nuclear pixels / TESS systematics). |
| **Villar et al. (2020)** (`arXiv:2010.11194`) & **Villar et al. (2017)** | Anomaly detection & KN physics | Original VRAENN + Isolation Forest anomaly baseline & GW170817 / blue / red kilonova light-curve models used for our nuclear + off-nuclear KN injections. |
| **ZTF Bright Transient Survey (BTS)** ([sites.astro.caltech.edu/ztf/bts](https://sites.astro.caltech.edu/ztf/bts/explorer.php)) | Real classified SN catalog | `10,504+` spectroscopically classified 2018–2026 SNe/TDEs (`peakt`, `peakmag`, `rise`, `fade`, `type`, `z`) via single CSV download. Core ground-truth source for completeness audits & `v0.7.1` fine-tuning. |
| **Transient Name Server (TNS)** ([wis-tns.org](https://www.wis-tns.org)) | Global transient registry | Essential for Southern ZTF-blind (`Dec < -25°`) 2022–2026 classified SNe (`+213` SNe `≤18.2 mag` via quarterly queries avoiding 50-row CSV cap) and novelty verification. |
| **ALeRCE ZTF Broker API** (`api.alerce.online`), **VizieR CfA Mirror** (`vizier.cfa.harvard.edu`), **Gaia DR3** (`I/355/gaiadr3`), **AAVSO VSX** (`B/vsx/vsx`), **ASAS-SN Var** (`II/366/catv2021`), **Milliquas** (`VII/294/catalog`), **VeronAGN** (`VII/258/vv10`), **GLADE+** | Live vetting & target catalogs | Always pin `vizier.cfa.harvard.edu` (Strasbourg `/viz-bin/votable` intermittently returns HTTP 404). Cross-match at exact **difference-image sub-pixel WCS centroid** (not host center) to catch `r < 25"` foreground Galactic stars (`T4B_G858_S76`). |

---

## 2. Verified Architectural & Scientific Milestones

- **SemVer & Release Naming:**
  - Base pretrained quiet-sky world model: **`AstroLoop`** (`v0.5.0` 10k → `v0.5.1` 50k → **`v0.6.0` 106k** → **`v0.7.0`** next-gen base).
  - Post-trained transient-hunter releases keep the base pretrain minor version: **`AstroLoop-SNKN v0.6.1`** (and `v0.6.2+` active-learning/RL updates on `v0.6.0`), then **`v0.7.1+`** on `v0.7.0`.
- **Controlled 3-Seed Recurrent vs. Non-Recurrent Ablation (10,240 CPM cubes, 1,962-cube Frozen Eval, 864-trial Sealed Lockbox):**
  - `AstroLoop-Uniform` (`2.78M`, `505s`): Frozen `ch0 = -0.1509 ± 0.0031`, PureNN `PR-AUC = 0.6325`, Hyb `SN = 28.2%` / `PR = 0.6642`.
  - `AstroLoop-Ramp` (`1.89M`, `483s`, `w_k ~ k²`): Frozen `ch0 = -0.1467 ± 0.0131`, `K1→K` gain `+0.0027`, Hyb `SN = 30.1%`.
  - `AstroFlat-Compute` (`5.44M`, `513s`, `K=1` 12 unique layers): Frozen `ch0 = -0.1619 ± 0.0017`, PureNN `PR = 0.6359`.
  - **`AstroFlat-Param` (`2.78M`, `265s`, `K=1` 6 unique layers) ★ WINNER:** Frozen `ch0 = -0.1603 ± 0.0039` (`~3σ` better than looped!), PureNN `PR = 0.6454`, Hyb `SN = 29.6%` / `PR = 0.6700`, **`1.9×` faster**!
  - **Insight:** Once linear CPM + Taylor deshifting removes global common-mode systematics, unique Differential Transformer layers (`K=1`) outperform weight-tied recurrence in both accuracy and speed.
- **`AstroLoop v0.6.0` (106,127 cubes: `49.1k` `v0.5.1` + `57.0k` 5-gate quality-filtered pure `v0.6.0`):**
  - **1D `flat_max` (`14.63M`, 24-ch, `K=1`):** `val_nll = -0.2251` (`57k`) → `-0.2354` (`106k` S1) → **`-0.2389`** (`57k` pure polish; `-0.0289` nats vs `v0.5.1`). Dev Real SN @ 1% FAR jumped `33.3% → 41.7%`; Sealed Lockbox `PR-AUC(SN) = 0.678` (vs `0.587` Classical GLRT; `3×` recall at `17.5–18.0 mag`).
  - **3D Cube `flat_large` (`3.67M`, 10-feat, `K=1`):** `val_nll = -0.6167` (`-0.0259` nats vs `v0.5.1`). Sealed Lockbox **Off-Nuclear KN @ 1% FAR jumped `64.8% → 79.5%` (`+14.7%`), `m50` deepened `17.93 → 18.63 mag` (`+0.70 mag` = `2.6×` cosmic volume!), `PR-AUC = 0.927`, `3.3×` faster**!

---

## 3. 16,395-Galaxy Real-SN Completeness Audit & `v0.7.1` Design

Cross-matching `10,717` classified 2018–2026 SNe against our first `16,395` scanned galaxy-sectors (`~1,230` galaxy-years → physically expect ~12–16 SNe) found **15 overlapping real SNe** (`≤95"`), exposing three concrete root causes behind missed bright SNe:
1. **SVD CPM self-subtraction (`60–75%` flux loss)** on bright slow & off-nuclear SNe (`SN2025gxs` `15.87m`, `SN2025imw` `16.44m` at `51.1"`, `SN2025tqg` `16.29m`, `SN2023qnz` `17.81m`).
2. **Global `MAD` noise self-inflation** crushing 15–25d bright SNe (`SN2024bhp` `16.64m`, `SN2023pwl` `16.73m`) from `15–25σ` down to `~4.4σ`.
3. **Over-aggressive Vetter heuristics** killing real bright SNe that *did* trigger (`SN2025tqg` `6.55`, `SN2025gyf` `8.06`).

### Verified `AstroLoop-SNKN v0.6.1` Dual-Stream Post-Training Breakthrough (Complete!)
- **Trained on:** `404` real 2018–2026 TESS SNe + `277` real-sky hard negatives + `132` Dev quiet galaxies + KN/SN/Day-0/late-edge half-SN injections + asteroid/flare impostors + paired `(+1, -1)` sign-inverted negatives (100% disjoint from Sealed Lockbox-Bench v2 AND all 14/15 Footprint Audit SNe!).
- **Sealed Lockbox-Bench v2 (`864` unseen trials @ fixed 1% FAR):**
  - **`AstroLoop-SNKN-Cube v0.6.1`** (`checkpoints/astroloop_snkn_cube_v061.pt`, `120.8s` = **`18.4×` faster than `v0.5.1`**!):
    - **Real TNS SNe (`N=72`):** **`51.4%`** (`[40.1%, 62.6%]`, **`2.3×` `v0.6.0` base `22.2%`** and `+22.2 pts` over `v0.5.1` `29.2%`!), **Bright `≤17.5`:** **`53.3%`** (`<16m: 66.7%`, `16–17m: 75.0%`), **Precision:** **`94.9%`**, **PR-AUC:** **`0.840`** (`0.866` Unified vs `0.678` `v0.6.0`, `0.587` GLRT!).
    - **Kilonovae & SNe:** Nuclear KN **`81.3%`** (`PR=0.975`), Off-Nuclear KN **`80.7%`** (`[71.2%, 87.6%]`, `m50=18.63m`, `PR=0.961`), Nuclear SN **`79.6%`**, Off-Nuclear SN **`80.7%`**.
    - **False-Alarm & Impostor Immunity:** Inverted Null FAR **`0.0%` (`0/88`!)**, Asteroid Rejection **`98.9%`** (up from `46.6%`!), M-Dwarf Flare Rejection **`97.7%`** (up from `84.1%`!).
- **14 Held-Out Footprint Audit Real SNe (strict Lockbox 1% FAR `th_cube = 1.846`):**
  - Rescued **ALL FOUR** bright CPM/MAD-erased SNe blind: **`SN2025gxs`** (`15.87m`, `Cube=+2.23`), **`SN2025tqg`** (`16.29m`, `+2.02`), **`SN2025imw`** (`16.44m`, `off=51.1"`, `+2.45`), **`SN2024bhp`** (`16.64m`, `+2.31`), plus **`SN2023mza`** (`17.58m`, `+2.36`). Bright `≤17.5` recall doubled **`33% → 66.7%` (`4/6`)** (with `SN2023pwl` right at `+1.70` vs `1.85`!).
- **Next-Step Diagnostic (`1D` logit tail):** `v0.6.1 1D` achieved `PR-AUC(SN)=0.850` and `PR-AUC(KN)=0.897`, but 2 high-logit null outliers pushed `th01=3.152`, capping 1D recall at `31.9%`. Deploying **`AstroLoop-SNKN-Cube v0.6.1`** as primary untargeted Phase 3 3D engine (with exact un-clamped threshold calibration) while noting 1D temperature/margin regularization for `v0.6.2`.

### Verified `AstroLoop-SNKN v0.7.0` Multi-Stream Leap (Complete — 63.9% Real SNe & 100% Asteroid Rejection!)
- **Architecture ([v070_cube.py](snkn/models/v070_cube.py)):** Stream A (106k base) + Stream B (Un-CPM `σ_diff`) + **Stream C (`588` WCS-aligned quiet Cross-Sector static references, `|ΔSector| ≥ 3`)** + **`1,101` 2D Gaia DR3 foreground/variable spatial prior maps** + **bounded logit cap (`8.0`)** + **hard-negative tail-margin regularization** + **8-class astrophysical typing** + **physical `(rise, fade, peak_mag)` regression**, plus `42` newly mined Phase 3 untargeted hard negatives.
- **Sealed Lockbox-Bench v2 (`864` unseen trials @ fixed 1% FAR, `128.2s` on MPS):**
  - **Real TNS SNe (`N=72`):** **`63.9%`** (`[52.4%, 74.0%]` — **`+12.5 pts` over `v0.6.1` `51.4%`, `2.88×` `v0.6.0` `22.2%`, `2.56×` Classical GLRT `25.0%`!!**)
  - **Bright Real SNe (`≤17.5`):** **`60.0%`** (`+6.7 pts` over `v0.6.1`, **`9.0×` Classical GLRT `6.7%`!!**)
  - **Real SN PR-AUC:** **`0.855`** (new 3D Cube record; vs `0.840` `v0.6.1`, `0.587` GLRT)
  - **Off-Nuclear KN (`N=88`):** **`77.3%`** (`PR = 0.956`); **Nuclear & Off-Nuclear SN:** **`76.1% / 76.1%`**
  - **Asteroid Rejection:** **`100.0%` (`88 / 88` PERFECT!)**; **Flare Rejection:** **`96.6%`**; **Inverted-Null FAR:** **`0.0%` (`0 / 88` PERFECT!)**
  - **Multi-Class Typing & Physics:** **`75.2%` (`76.4%` peak) 8-class accuracy** & **`0.57 mag` MAE** (`SN2025gxs`, `SN2025tqg`, `SN2025imw`, `SN2024bhp`, `SN2023pwl`, `SN2023mza`, `SN2023qnz`, and faint `18.77m` `SN2022abln` all blindly typed `sn_ia`!).
- **Verified `v0.6.1 + v0.7.0` 3D Ensemble (`runs/v070_ensemble_eval.json`, `th01 = 0.882`):**
  - **Real TNS SNe:** `59.7%` (`PR = 0.860`) | **Nuclear / Off-Nuclear KN:** **`80.7% / 84.1%`** (`PR = 0.966`!) | **Nuclear / Off-Nuclear SN:** **`81.8% / 83.0%`** | **Asteroid Rejection:** **`100.0%` (`88/88`)** | **Flare Rejection:** **`97.7%`** | **Inverted-Null FAR:** **`0.0%`** | **Blind Audit Bright `≤17.5`:** **`66.7%` (`4/6`)**.
- **Phase 3A–3D Untargeted Southern ZTF-Blind Discovery Sweep (Complete):**
  - Scored **`14,317` untargeted Southern ZTF-blind `17×17` tiles** (`760` super-stamps across fresh Cycle 7–8 `S90–S99`, Pre-ATLAS-South Cycle 1 `S1–S13`, Cycle 3 `S27–S39`, and **`220` galaxy-packed Southern Superclusters**: Fornax, Antlia, Centaurus, Shapley, Horologium-Reticulum, Dorado, Pavo, Sculptor, Abell S-clusters) — bringing total fields searched with Phases 1–2 (`17,354` galaxies) to **`31,671` TESS fields** (`0` unvetted leaks, `0.02%` false-novel leak rate in Phase 3D at `3.0 tiles/s`!).

### Active Next-Iteration Priorities (Phase 4 `v0.7.0` Cross-Sector Discovery & `v0.7.1` Fast-Branch)
- **Independent Physics DIA Verifier (`scripts/verify_with_tessreduce.py`, Complete & Wired into Live Vetter Daemon):** Zero-dependency non-neural TESSreduce-style static-reference DIA + cross-sector WCS alignment + comparison-star thermal-breathing guard (`r_comp`) + symmetric-oscillation guard (`neg/pos`) + automatic 4-panel dark-mode SVG finder chart (`runs/dia_reports/<id>_dia.svg`) wired into Step 3d of `scripts/vet_novel_candidates.py` (archived `pipeline_tessreduce_independent_vet`, `9/9` unit tests passing).
- **AstroLoop Prism `v0.7.0` Multi-Stream Microscope (`scripts/capture_prism_trace.py` + `scripts/render_training_dashboard.py`, Complete):** Added interactive `AstroLoop-SNKN-Cube v0.7.0` 3D spine (Stream B + Stream C Cross-Sector + Gaia 2D beams) and real-tensor Layer X-Ray on `SN2022abln` (`18.77m` faint SN rescued by Cross-Sector Stream C, `logit +2.12`, `sn_ia`) and `SN2025gxs` (`logit +2.69`, `sn_ia`) with 8-class astrophysical probabilities & `[rise, fade, peak_mag]` physics predictions.
- **Phase 4A & 4B (`v0.6.1 + v0.7.0` 3D Ensemble Pre-ATLAS-South Discovery):**
  - **Phase 4A (LIVE on MPS):** `301` fresh non-overlapping Cycle 1 (`S1–S13`, `Dec < -30°`) `85×85` super-stamps (`7,525` new untargeted tiles) running at `~2.1 tiles/s` with flat `9.2 GB` RSS.
  - **Phase 4B (Queued & Ready, `scripts/build_phase4b_south_groups_plan.py`):** `300` fresh non-overlapping Cycle 1 `85×85` super-stamps (`7,500` MORE tiles) built offline via `tess_stars2px`, packing **`5,002` known Southern galaxies (`16.7 gal/stamp` mean!)** at `|b| ≥ 12°` to multiply expected SN/KN rate `3–5×`.
- **Native `200s` Neural Branch (`AstroFast200sNet v0.7.1`, Complete & Wired into Live Vetter):** Trained `852k`-param 4-layer Differential-Attention Transformer (`snkn/models/fast200s_net.py`, `scripts/train_v071_fast200s.py`, `checkpoints/astroloop_fast200s_v071.pt`) on `(256, 32)` `±12h` native `200s`/`600s` zoom cubes with explicit post-orbit-gap thermal-settling timer (`ch 28`): **`95.7%` 4-class accuracy** (`96.0%` peak), **`96.7%` SBO / Orphan GRB Optical Afterglow recall @ 1% FAR (`th01 = +3.56`)**, **`99.3%` M-dwarf flare rejection**, **`98.7%` post-orbit-gap / glint / artifact rejection** (archived `gap_v070_native_200s_fast_branch`, `10/10` unit tests passing). Remaining open reflection: `artifact_post_orbit_gap_settling` for 30m 3D Cube base pretrain `v0.8.0`.
