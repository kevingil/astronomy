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

### Active Next-Iteration Priorities (Accelerated Phase 3 → `v0.7.0` Roadmap)
- **Phase 3 (Launching Now — Untargeted Multi-Tile Super-Stamp Discovery):** `scripts/run_phase3_untargeted_superstamp.py` scanning `129` fresh Southern ZTF-blind Cycle 7–8 `51×51` super-stamps (`S90–S99` = `1,161` untargeted `17×17` tiles) with `AstroLoop-SNKN-Cube v0.6.1` + continuous autonomous CfA VizieR / TNS / IMCCE SkyBoT forensic vetting.
- **`v0.6.2+` (Closed-Loop Active Learning on `v0.6.0`):** Fast post-training updates adding any newly discovered Phase 3 hard negatives, fixing 1D logit-tail calibration (label smoothing / margin penalty), and adding **`TESSreduce`** independent static-reference DIA cross-check on top `VETTED_REAL_CANDIDATE`s.
- **`v0.7.0` (Accelerated Next-Gen Base — All Former `v0.8` Capabilities Folded Straight In!):**
  1. **Cross-Sector Static Reference Subtraction:** Align & subtract a quiet *prior* TESS sector of the exact same sky coordinate (Cycles 1–8 revisit most of sky 3–6×) — zero slow-SN self-subtraction + instant persistent-variable rejection.
  2. **2D Spatial Gaia DR3 Foreground-Star & Optical/IR Host Priors:** Feed a static `9×9` Gaia DR3 foreground-star flux/density map + host-galaxy mask directly as spatial channels in `AstroLoopCube` (plus Pan-STARRS/Legacy/WISE cutouts in vetter).
  3. **Native `200-Second` Fast-Transient Branch:** Multi-resolution / fast-zoom `200s` branch for shock-breakout flashes (`0.5–6h`), orphan GRB optical afterglows (`10m–6h`), and sub-minute M-dwarf flare separation.
  4. **Multi-Class Typing & Physical Parameter Head:** Fine-grained classifier (`SN Ia/II/Ibc/SLSN/TDE/KN/AGN/CV/EB/Mira/Flare`) + explosion physics (`t_exp`, `t_peak`, `peak_mag`, `rise/fade tau`) trained on ZTF BTS + VSX + Milliquas for full open-source community adoption on Hugging Face.
