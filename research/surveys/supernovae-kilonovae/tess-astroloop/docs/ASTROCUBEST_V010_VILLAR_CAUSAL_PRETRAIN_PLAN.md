# AstroCubeST v0.10.0 — Villar-Grounded Causal Foundation Model Pretraining Plan

> **Governance Contract (Mandatory):** Per `docs/POSTMORTEM_2026_12_22_PRETRAIN_CONTRACT.md`, `v0.10.0` MUST pass the **30-minute Stage-A Diagnostic Gate (`16k–20k` cubes)** across all 5 pass/fail gates below before any full `120k+` Stage-B pretrain is launched. Zero mid-run shard swaps or contract mutations.

---

## 1. Empirical Post-Mortem of `v0.9.0` (120,064 Cubes · 5 Epochs · 21h 54m)
Directly auditing all 751 logged steps + held-out validation (`train_log.jsonl`) exposed four structural limits in `v0.9.0` that `v0.10.0` is specifically engineered to solve:

| Observation in `v0.9.0` | Root Cause | Concrete Fix in `v0.10.0` |
|---|---|---|
| **Loss looked flat after Ep 1–2** (`+0.38 → -3.06` in Ep 1; `-3.16 → -3.26` in Ep 2; Ep 4 best val `-4.622`) | **Chinchilla under-capacity:** `6.19M` params saw `684M` tokens/epoch (`~5.5×` over-trained per epoch!) | Scale width **`d=256`, `8` heads, `8` layers (`~16–18M` params)** for **2 clean cosine epochs** (`~9–11h` total instead of `22h`!) |
| **Epoch 3 `bfloat16` NLL spike** (`-3.17 → +0.28`) | Unbounded Gaussian `log_sigma` + no QK-Norm on extreme Earthshine shards | Add **QK-RMSNorm** on all Diff-Attn blocks + **Student-t / Huber-bounded NLL** ($\nu=4$) + smoother cosine LR (`2.5e-4 → 1e-5`) |
| **Effective rank pinned at `eRank_h = 4.8 / 192`** across all 5 epochs | Weak variance-hinge (`0.15×`) + `L=128 → L=64` 2× temporal pooling smoothed faint nuclear SNe | **Native `L=128` window** (zero 2× pooling) + **Direct Isotropic SIGReg / Whitening Covariance Loss** targeting **`eRank_h ≥ 40 / 256`** |
| **Offline TESSCut → Live AWS-S3 domain gap** (`v0.7.3` had `100%` raw live FP; `v0.9.2` `53.3%`) | Pretrain corpus was 100% TESSCut-cutout quiet fields; never saw live AWS-S3 HDU1 noise/straps + single entangled latent | Mix **30% real live AWS-S3 HDU1 crops** directly into the locked pretrain corpus + **Villar Causal Dual-Encoder `(z_phys, z_inst)`** |

---

## 2. Core Research Pillars (Grounded in V. Ashley Villar 2024–2026 & SkyDex)

### Pillar A — Causal Physics-vs-Instrument Dual-Encoder (`Villar et al., arXiv:2507.05333` & `2604.09787`)
Instead of a single entangled latent `h` that conflates TESS camera systematics with astrophysics, `AstroCubeST v0.10.0` splits its spatiotemporal bottleneck into **two explicit causal branches**:
- **`E_phys(X) → z_phys` (`192`-dim):** Captures intrinsic sky astrophysics (stationary PSF brightening/fading, monopole morphology, cross-sector persistence).
- **`E_inst(X) → z_inst` (`64`-dim):** Captures instrument/spacecraft systematics (Earthshine scattered light, CCD column straps, camera focus breathing, pointing dipoles, AWS-S3 HDU1 noise).
- **Self-Supervised Natural Observational Triplets (Zero Human Labels Required!):**
  1. **Same-CCD / Same-Epoch Triplet `(X_a, X_b)` from two different sky patches on the same CCD:** Identical Earthshine/focus/jitter ⇒ pull `z_inst(X_a) ↔ z_inst(X_b)` via InfoNCE; keep `z_phys` independent.
  2. **Cross-Sector Triplet `(X_sec1, X_sec2)` of the same sky coordinates (Stream C!):** Different camera/orientation/Earthshine, identical static sky ⇒ pull `z_phys(X_sec1) ↔ z_phys(X_sec2)`; push `z_inst` apart.
  3. **Self-Supervised Synthetic Injection Counterfactual `(X, X + PSF_transient)`:** Identical real TESS background ⇒ force `z_inst(X) == z_inst(X + PSF)` while pushing `z_phys` orthogonal + supervising a **3-way auxiliary self-supervised head** (`Quiet` vs `Real-PSF Transient` vs `1-px RTS / Dipole / Single-Cadence Glint`).
  4. **Strict Orthogonality Penalty:** `||Cov(z_phys, z_inst)||_F^2` + Gradient-Reversal adversarial probe preventing `z_phys` from predicting sector/camera/sky-level.

### Pillar B — Multimodal Host-Galaxy Alignment (`Villar Maven arXiv:2408.16829` + `SPLASH arXiv:2506.00121`)
- Every pretraining cube carries a **static optical/IR context token** (`Gaia DR4` foreground star/variable density + `GLADE+` host distance/offset/$K$-band luminosity / `Pan-STARRS`/`Legacy` host color proxy when available).
- Aligns the transient `z_phys` stream with the host context token using a lightweight **Maven-style cross-modal contrastive auxiliary loss** so downstream fine-tuning immediately knows whether a `2σ` brightening sits on a `60 Mpc` galaxy (`KN/SN/TDE` prior ↑) vs an isolated `G=13` Milky Way M-dwarf (`flare` prior ↑).

### Pillar C — SkyDex `kilonovae-in-tess` Physics Invariants Inside Pretraining
- **Bidirectional `Odd ↔ Even` Masked-Cadence Pretraining (`@SinatrasC`):** 25% of masked blocks mask *all odd* or *all even* cadences on the core, forcing `z_phys` to learn coherent astrophysical time-evolution across cadences while rejecting 1-frame cosmic rays & momentum-dump spikes.
- **Monopole-vs-Dipole Spatial Pretraining (`Wilson Fung`):** Explicit auxiliary head predicting whether a core residual is a positive PSF monopole vs a pointing-jitter dipole (zero-sum positive+negative adjacent lobe).
- **Multi-Timescale Un-CPM + Stream C Preservation (`David Jimenez Alba`):** Keep Stream B (zero-CPM) and Stream C (cross-sector static ref) at **native `L=128`** so 10–27d SNe are never attenuated by 53–94% PCA/CPM self-subtraction.

### Pillar D — Multi-Layer `reLAISS` Anomaly Readiness (`Villar et al., arXiv:2507.13449`)
- Apply **Isotropic SIGReg** (`target_cov = I`) at **layers 4, 6, and 8** (not just the final readout), guaranteeing that kNN distance in `[z_phys^(4), z_phys^(6), z_phys^(8)]` is a well-calibrated, high-rank anomaly metric for catching *"unknown unknowns"* (LFBOTs, orphan GRB afterglows, `SN 2023zkd`-style binary-merger precursors, off-nuclear TDEs).

---

## 3. Data Corpus Contract for `v0.10.0` (120k–150k Cubes, Locked Before Step 0)
- **70% Quiet & Variable TESSCut Multi-Stream (A+B+C) Cubes** (`~85k`, reusing verified `v0.9.0` shards with `>54%` Stream C cross-sector coverage).
- **30% Real Live AWS-S3 HDU1 Full-CCD Cubes** (`~35k`, harvested directly from Sectors 100–110 across Cameras 1–4 — explicitly grouped by `(sector, camera, ccd)` so every training minibatch contains natural **same-CCD causal triplets**!).
- **Strict 120" coordinate exclusion** against all 864 Sealed Lockbox trials and all held-out footprint audit SNe.

---

## 4. Mandatory 30-Minute Stage-A Diagnostic Gate (`16,000` Cubes, 2 Epochs)
Before committing ~10 hours to full `120k` Stage-B pretraining, `v0.10.0` MUST pass **all 5 quantitative gates** on `16,000` locked cubes (30 min on M5 Max MPS):

1. **Zero Collapse (`eRank_h`):** `eRank(z_phys) ≥ 40 / 192` (8× higher than `v0.9.0`'s `4.8`!).
2. **Causal Disentanglement Verified:** Same-cube `(X, X+inj)` `cos(z_inst) ≥ 0.90` AND `cos(z_phys) ≤ 0.15`, with linear probe predicting `sector/camera` from `z_phys` at `< 2×` chance (vs `> 80%` from `z_inst`).
3. **Zero Training Spikes:** Monotonic Student-t NLL across all 3 streams with `max grad_norm < 2.0` (zero Ep-3 spike!).
4. **Frozen Linear-Probe Lockbox Gate:** Frozen `z_phys` linear probe on all 512 Sealed Lockbox cubes hits **`AUROC ≥ 0.85`** (beating `v0.9.0`'s `0.7893`) AND **Live AWS-S3 Paired AUROC ≥ 0.78** *before any fine-tuning*.
5. **`reLAISS` Multi-Layer OOD Gate:** Zero-shot kNN distance in frozen `z_phys` hits **`AUROC ≥ 0.75`** on unseen Exotic (LFBOT / Binary-Merger Precursor) vs live AWS-S3 FPs (beating our current single-layer `0.569`).

Only after all 5 Stage-A gates turn green do we lock the `120k` Stage-B contract and launch the 2-epoch (~10h) full pretrain!
