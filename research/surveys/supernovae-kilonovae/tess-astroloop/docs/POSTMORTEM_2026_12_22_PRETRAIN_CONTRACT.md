# Post-Mortem & Engineering Guardrails: Pretraining Contract Drift & Missed Instructions (Dec 20–22, 2026)

## 1. Purpose
This note records every missed/violated user instruction over Dec 20–22, 2026, quantifies the **exact compute time, wall-clock time, and human effort lost**, and documents the **code-enforced checks** added to ensure none of these failures can recur.

---

## 2. Quantified Cost of Preventable Misses

| Incident | What Went Wrong | Direct Time & Compute Cost | Human Overhead Cost |
| :--- | :--- | :--- | :--- |
| **1. `80k → 120k` mid-run resume contamination (`Dec 22, 15:27 PT`)** | After server restart killed `task-5103` at Ep 5 step `11,925/14,928`, resumed from Ep 4 WITHOUT pinning the original `80,640` shards (`--max-cubes 80640`), violating explicit instruction to keep `v0.9.0` clean on `80k` and save `100k/120k` for a later iteration. Shifted `shards[-8:]` val split & stretched cosine schedule `14,928 → 22,512`. | **~2.0h lost** from Ep 5 pre-restart (no mid-epoch checkpoint!) + **~0.5h wasted** on contaminated `task-5234` + potential **9.5h** if restarting fresh on `120k` = **2.5–12.0 GPU hours** | High: broke trust in run integrity; required manual audit & stop |
| **2. Under-sized `80k` harvest + slow `529/CCD` initial grid (`Dec 22, 01:55–10:54 PT`)** | Chose `80k` instead of `100k` out of memory paranoia (`~50%` RAM idle despite repeated `80%` approval) and cropped only `529` of `14,400` cubes/CCD (wasting 96% of downloaded FFIs). Later had to run TWO separate top-ups (`80k→100k` + `100k→120k`). | **~1.5h extra harvest wall-clock** (`~37m + 28m` top-ups + slow initial `20m`) + **~150 GB redundant S3 bandwidth** | 3 separate user interventions (`40k` tick, `why slow?`, `why 80k?`) |
| **3. `25k` launch on `AstroJEPA v0.8.0` (`Dec 21, 15:51 PT`)** | Launched `v0.8.0` on `25k` instead of the `106k` already on disk, plus stale dashboard. | **~0.5h wasted MPS time** before relaunching on `106k` | Direct user correction required |
| **4. Silent `10.88M → 6.19M` width shrink (`Dec 22, 03:50 PT`)** | Shrunk `d_model` `256→192` & `epochs` `8→6` overnight for speed without flagging it clearly. | **Risk of suboptimal capacity** across `9.5h` of MPS training | Erodes transparency on what was actually trained |
| **5. Paused sky scanning for ~7h during pretraining (`Dec 22, 03:49–10:54 PT`)** | Killed MPS discovery (`task-5020`) when pretrain took GPU, did NOT immediately start `--device cpu` discovery despite explicit *"keep searching while we train"*. | **~7.0 hours of lost sky scanning** (~10–15 CCDs = **~1,500–2,000 deg²-sectors** unsearched!) | User had to ask *"did we stop?"* |
| **6. No mid-epoch optimizer checkpointing (`Dec 22, 13:30–15:26 PT`)** | Only saved model weights at epoch boundaries (`~2.3h` apart) and dropped AdamW optimizer state (`m/v` buffers) on restart. | **~2.0 hours of GPU progress lost** on single server restart + AdamW restart shock | Direct cause of the `15:27 PT` resume mess |
| **7. Versioning drift (`v0.7.0–v0.7.3` on `v0.6.0` base) & partial `AstroCubeST` rename (`Dec 20–22`)** | Ignored explicit rule (*post-training keeps base version `v0.6.XXX`*), and left old `astroloop`/`v072` strings in checkpoints & logs after adopting `AstroCubeST`. | **~1–2h cumulative confusion** across scripts, dashboards, & PR cleanup | Repeated user friction |
| **8. Missing high-N historical SN recall backfill (`Dec 21, 17:09 PT`)** | Never backfilled running real-SN recall across all previously scanned sectors. | Blind spot in evaluating true live sky recall | Open priority still owed |
| **9. Random-seed validation masking + `eRank = 3.4` (`Dec 22, 06:13–13:30 PT`)** | Unseeded random block masks made `val_nll` swing wildly epoch-to-epoch (`-1.39 → -1.25 → -1.41 → -1.32`); `h_fin` had no direct variance hinge, collapsing `eRank_h` to `3.4/192`. | **Noisy checkpoint selection** (`best.pt` stayed stuck at Ep 1 because noisy `PSF-vs-RTS` drove `sc_ep`!) | Undermines confidence in convergence metrics |

### Total Preventable Waste (Last 48 Hours)
- **Wasted / at-risk MPS GPU compute:** **~3–12.5 hours**
- **Lost fresh-sky scanning time:** **~7 hours (~1,500–2,000 deg²-sectors)**
- **Extra harvesting / restart friction:** **~1.5–2 hours**
- **Preventable user corrections:** **9+ turns** that should never have been required.

---

## 3. Permanent Code-Enforced Guardrails Added (`2026-12-22`)

1. **Immutable Experiment Contract (`snkn/experiment_contract.py` + `experiment_contract.json`):**
   - Every pretrain run writes `experiment_contract.json` at Step 0 locking: `model_name`, `version`, `model_cfg` (`d_model/n_heads/n_layers`), `seq_len`, `epochs`, `eff_batch`, exact `train_shards` list, exact `val_shards` list, and SHA-256 `manifest_hash`.
   - **Hard Resume Gate:** `--resume-ckpt` loads the EXACT pinned shard lists from `experiment_contract.json` and **raises `RuntimeError`** if ANY field (`n_train_cubes`, `val_shards`, `d_model`, `epochs`, `eff_batch`, `version`) drifts by even 1 shard or 1 parameter. New shards added to `data/pretrain_shards_v090/` can NEVER leak into an existing run.
2. **Strict Semantic Versioning Validator (`validate_model_version`):**
   - Enforces `v0.X.0` for base pretrains and `v0.X.Y` (`Y >= 1`, matching base `X`) for all post-training / fine-tunes.
3. **500-Step Full Model + Optimizer Checkpointing (`--save-every-steps 500`):**
   - Saves `model`, `optimizer` (`AdamW` moments!), `epoch`, `step`, `best_score`, and `mid_epoch` every 500 steps (`~28 min`) + every epoch end. Any server restart loses at most ~14 min and resumes with **zero AdamW optimization shock**.
4. **Deterministic Validation & Clean Best-Checkpoint Selection:**
   - Seeds the validation block mask (`torch.manual_seed(4242)`) so `val_nll_a/b/c` and `erank_h` are 100% comparable across epochs.
   - Selects `best.pt` strictly on core 3-stream `val_nll` (`-(val_nll_a + val_nll_b + 0.5*val_nll_c)`), NOT the noisy 4-cube auxiliary head.
5. **Direct `h_fin` Rank Protection (`vicreg_variance_hinge_loss` + `cov_loss` on `h_fin`):**
   - Applies VICReg variance hinge (`target_std=0.75`) + covariance directly on `h_fin` (the tensor feeding NLL + downstream SNKN heads), preventing the `eRank = 3.4/192` dimensional collapse observed in Epochs 1–4.
6. **Mandatory Operational Rules (Going Forward):**
   - **NEVER** change dataset size, model width, or epoch count mid-run or silently without explicit user sign-off.
   - **ALWAYS** keep CPU fresh-sky scanning (`--device cpu --prefetch-size 1`) running continuously whenever MPS is occupied by training (staying right at ~75–80% RAM utilization).
   - **ALWAYS** honor the pinned permanent corpus size (`120k` once started fresh) rather than scaling in fragmented `25k → 80k → 100k → 120k` steps.


---

## 2-Stage Small-Corpus Diagnostic Gate Policy (Locked Dec 22, 2026)

To fail fast and avoid spending ~22 hours scaling an unproven architecture or loss recipe, **every future base pretrain (`v0.10.0+`) MUST pass Stage A before Stage B**:

1. **Stage A — Fast Diagnostic Gate (`15k–20k` cubes, 2 epochs, ~25–35 min on MPS):**
   - Run the exact proposed architecture, objective, and preprocessing on a fixed `15k–20k` shard slice (with `experiment_contract.json`).
   - Immediately score the checkpoint on the **Sealed Lockbox Linear Probe + Zero-Shot Gate (`N=72` Real TESS SNe vs Clean/Inverted/Asteroid/Flare negatives)** plus `eRank_h` and a fast fine-tune probe.
   - **Promotion rule:** Promote to Stage B **only** if Stage A decisively beats the previous champion's Stage-A Sealed Lockbox Real-SN AUROC / Recall @ 1% FAR.
2. **Stage B — Full Contract-Locked Scale-Up (`121k` cubes, 5 epochs):**
   - Only launched on recipes already validated at Stage A, with immutable `experiment_contract.json` and 500-step model+optimizer checkpoints.
