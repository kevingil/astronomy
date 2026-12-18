"""Immutable benchmark generator and evaluator for TESS transient hillclimbing.

Splits underlying real galaxies and real TESS supernovae strictly by object ID into:
  - Dev-Bench (60%): used by agents during iterative method hillclimbing.
  - Lockbox-Bench (40%): sealed holdout set evaluated only when promoting a winning method.

Every trial is generated deterministically from fixed seeds so all detectors are
compared on identical pixel cubes.
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .data import load_cube_npz
from .detectors.base import CandidateEvent, CutoutCube, Detector
from .detectors.common import bin_cube_to_cadence
from .models import (
    generate_flare_flux_curve,
    generate_kn_flux_curve,
    generate_sn_flux_curve,
    inject_moving_asteroid,
    inject_stationary_transient,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache" / "benchmark_cubes"
BENCH_DIR = ROOT / "benchmark"


def _standardize_cube_30m(cube: CutoutCube) -> CutoutCube:
    """Bin 200s/600s cubes to standard 30-min (1800s) cadence while preserving photon SNR."""
    if cube.cadence_sec >= 1400.0:
        return cube
    tb, fb, feb = bin_cube_to_cadence(cube, target_dt_days=1.0 / 48.0)
    if len(tb) < 20:
        return cube
    return dataclasses.replace(
        cube,
        time=tb,
        flux=fb,
        flux_err=feb,
        quality=np.zeros(len(tb), dtype=np.int32),
        cadence_sec=1800.0,
    )


@dataclasses.dataclass
class BenchmarkTrial:
    trial_id: str
    category: str  # "real_sn" | "inj_kn" | "inj_sn" | "neg_clean" | "neg_displaced" | "neg_inv" | "neg_asteroid" | "neg_flare"
    cube: CutoutCube
    sign: int = 1
    true_mag: float | None = None
    true_t0: float | None = None
    true_tpeak: float | None = None
    subtype: str = ""
    is_positive: bool = False


def _split_records(records: list[dict], split: str, dev_frac: float = 0.60) -> list[dict]:
    """Deterministic split sorted by cube_id so dev and lockbox share zero galaxies/SNe."""
    ordered = sorted(records, key=lambda r: r["cube_id"])
    # Interleaved stride split (every 5th item 0,1,2 -> dev; 3,4 -> lockbox) preserves mag/sky stratification
    out = []
    for i, rec in enumerate(ordered):
        in_dev = (i % 5) in (0, 1, 2)
        if (split == "dev" and in_dev) or (split == "lockbox" and not in_dev):
            out.append(rec)
    return out


def build_benchmark_trials(split: str = "dev", max_per_gal_kn: int = 4, max_per_gal_sn: int = 3) -> list[BenchmarkTrial]:
    """Build deterministic list of BenchmarkTrial objects for 'dev' or 'lockbox'."""
    manifest_path = BENCH_DIR / "raw_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}; run scripts/build_benchmark_cache.py first.")
    manifest = json.loads(manifest_path.read_text())

    real_sne = _split_records(manifest["real_sne"], split)
    quiet_gals = _split_records(manifest["quiet_galaxies"], split)

    seed = 20261218 if split == "dev" else 90261218
    rng = np.random.default_rng(seed)

    trials: list[BenchmarkTrial] = []

    # 1. Real known TESS SNe (Fausnaugh+2023)
    for rec in real_sne:
        path = CACHE_DIR / f"{rec['cube_id']}.npz"
        if not path.exists():
            continue
        cube = _standardize_cube_30m(load_cube_npz(path))
        trials.append(
            BenchmarkTrial(
                trial_id=rec["cube_id"],
                category="real_sn",
                cube=cube,
                sign=1,
                true_mag=float(rec["tmag_peak"]),
                true_tpeak=float(rec["tpeak_btjd"]),
                subtype="real_sn_ia",
                is_positive=True,
            )
        )

    # Load quiet galaxy base cubes
    gal_cubes: list[tuple[dict, CutoutCube]] = []
    for rec in quiet_gals:
        path = CACHE_DIR / f"{rec['cube_id']}.npz"
        if path.exists():
            gal_cubes.append((rec, _standardize_cube_30m(load_cube_npz(path))))

    if not gal_cubes:
        raise RuntimeError(f"No quiet galaxy cubes found for split={split}")

    # 2. Clean quiet galaxy nulls (+1 and -1 inverted) + Displaced-sky twins
    for rec, cube in gal_cubes:
        trials.append(
            BenchmarkTrial(
                trial_id=f"NULL_{cube.cube_id}",
                category="neg_clean",
                cube=cube,
                sign=1,
                subtype="quiet_galaxy",
                is_positive=False,
            )
        )
        trials.append(
            BenchmarkTrial(
                trial_id=f"INV_{cube.cube_id}",
                category="neg_inv",
                cube=cube,
                sign=-1,
                subtype="inverted_flux",
                is_positive=False,
            )
        )
        # Two displaced-sky twins offset by (+4, 0) and (0, -4) pixels inside the 17x17 stamp
        H, W = cube.flux.shape[1], cube.flux.shape[2]
        for tag, (ox, oy) in [("E4", (4.0, 0.0)), ("S4", (0.0, -4.0))]:
            nx = float(np.clip(cube.target_xy[0] + ox, 3.0, W - 4.0))
            ny = float(np.clip(cube.target_xy[1] + oy, 3.0, H - 4.0))
            twin = dataclasses.replace(cube, cube_id=f"DISP_{tag}_{cube.cube_id}", target_xy=(nx, ny))
            trials.append(
                BenchmarkTrial(
                    trial_id=twin.cube_id,
                    category="neg_displaced",
                    cube=twin,
                    sign=1,
                    subtype="displaced_sky",
                    is_positive=False,
                )
            )

    # 3. Synthetic PSF-injected Villar+2017 Kilonovae across mag ladder
    kn_mags = [18.0, 18.5, 19.0, 19.3, 19.6, 19.9, 20.2, 20.5, 20.8]
    kn_variants = ["gw170817", "blue", "red", "random"]
    kn_idx = 0
    for rec, cube in gal_cubes:
        t_good = cube.time[cube.quality == 0]
        if len(t_good) < 40:
            continue
        tmin, tmax = float(np.min(t_good)), float(np.max(t_good))
        if tmax - tmin < 12.0:
            continue
        for k in range(max_per_gal_kn):
            mag = kn_mags[kn_idx % len(kn_mags)]
            variant = kn_variants[(kn_idx // len(kn_mags)) % len(kn_variants)]
            kn_idx += 1
            # Explosion time inside sector leaving >= 3d after explosion and >= 2d before
            t0 = float(rng.uniform(tmin + 2.5, tmax - 4.0))
            # Realistic host offset (0 to 0.7 pix = 0 to 15 arcsec)
            dx = float(rng.uniform(-0.6, 0.6))
            dy = float(rng.uniform(-0.6, 0.6))
            x_inj = cube.target_xy[0] + dx
            y_inj = cube.target_xy[1] + dy

            lc = generate_kn_flux_curve(cube.time, t0=t0, peak_mag=mag, variant=variant, zp=cube.zp_tess, rng=rng)
            # True peak time within valid frames
            valid_idx = np.where(cube.quality == 0)[0]
            if len(valid_idx) == 0 or np.max(lc[valid_idx]) <= 0:
                continue
            t_peak_true = float(cube.time[valid_idx[int(np.argmax(lc[valid_idx]))]])

            f_inj, fe_inj = inject_stationary_transient(
                cube.flux,
                cube.flux_err,
                cube.time,
                cube.quality,
                lc,
                x0=x_inj,
                y0=y_inj,
                cadence_sec=cube.cadence_sec,
                rng=rng,
            )
            tid = f"KN_{variant}_m{mag:.1f}_{cube.cube_id}_{k}"
            c_inj = dataclasses.replace(cube, cube_id=tid, flux=f_inj, flux_err=fe_inj)
            trials.append(
                BenchmarkTrial(
                    trial_id=tid,
                    category="inj_kn",
                    cube=c_inj,
                    sign=1,
                    true_mag=mag,
                    true_t0=t0,
                    true_tpeak=t_peak_true,
                    subtype=variant,
                    is_positive=True,
                )
            )

    # 4. Synthetic PSF-injected diverse Supernovae / FBOTs / SBOs across mag ladder
    sn_mags = [18.0, 18.5, 19.0, 19.3, 19.6, 19.9, 20.2, 20.5]
    sn_subtypes = ["ia", "iip", "fast_fbot", "sbo_iib"]
    sn_idx = 0
    for rec, cube in gal_cubes:
        t_good = cube.time[cube.quality == 0]
        if len(t_good) < 40:
            continue
        tmin, tmax = float(np.min(t_good)), float(np.max(t_good))
        if tmax - tmin < 12.0:
            continue
        for k in range(max_per_gal_sn):
            mag = sn_mags[sn_idx % len(sn_mags)]
            sub = sn_subtypes[(sn_idx // len(sn_mags)) % len(sn_subtypes)]
            sn_idx += 1
            # Explosion time inside sector leaving at least 5d of visible rise/plateau
            t0 = float(rng.uniform(tmin + 2.5, tmax - 6.0))
            dx = float(rng.uniform(-0.6, 0.6))
            dy = float(rng.uniform(-0.6, 0.6))
            lc = generate_sn_flux_curve(cube.time, t0=t0, peak_mag=mag, subtype=sub, zp=cube.zp_tess, rng=rng)
            valid_idx = np.where(cube.quality == 0)[0]
            if len(valid_idx) == 0 or np.max(lc[valid_idx]) <= 0:
                continue
            t_peak_true = float(cube.time[valid_idx[int(np.argmax(lc[valid_idx]))]])
            # Actual peak magnitude realized inside the sector window
            obs_peak_flux = float(np.max(lc[valid_idx]))
            obs_peak_mag = float(cube.zp_tess - 2.5 * np.log10(max(obs_peak_flux, 1e-9)))

            f_inj, fe_inj = inject_stationary_transient(
                cube.flux,
                cube.flux_err,
                cube.time,
                cube.quality,
                lc,
                x0=cube.target_xy[0] + dx,
                y0=cube.target_xy[1] + dy,
                cadence_sec=cube.cadence_sec,
                rng=rng,
            )
            tid = f"SN_{sub}_m{mag:.1f}_{cube.cube_id}_{k}"
            c_inj = dataclasses.replace(cube, cube_id=tid, flux=f_inj, flux_err=fe_inj)
            trials.append(
                BenchmarkTrial(
                    trial_id=tid,
                    category="inj_sn",
                    cube=c_inj,
                    sign=1,
                    true_mag=obs_peak_mag,
                    true_t0=t0,
                    true_tpeak=t_peak_true,
                    subtype=sub,
                    is_positive=True,
                )
            )

    # 5. Hard Negatives: Passing Asteroids (moving across target pixel)
    for i, (rec, cube) in enumerate(gal_cubes):
        t_good = cube.time[cube.quality == 0]
        if len(t_good) < 40:
            continue
        tmin, tmax = float(np.min(t_good)), float(np.max(t_good))
        t_cross = float(rng.uniform(tmin + 4.0, tmax - 4.0))
        mag_ast = float(rng.uniform(16.5, 19.2))
        speed = float(rng.uniform(0.35, 2.0))  # pixels per day (typical main-belt asteroid in TESS!)
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        vx, vy = speed * np.cos(angle), speed * np.sin(angle)
        f_ast, fe_ast = inject_moving_asteroid(
            cube.flux,
            cube.flux_err,
            cube.time,
            cube.quality,
            t_cross=t_cross,
            mag=mag_ast,
            x_cross=cube.target_xy[0] + float(rng.uniform(-0.3, 0.3)),
            y_cross=cube.target_xy[1] + float(rng.uniform(-0.3, 0.3)),
            vx_pix_per_day=vx,
            vy_pix_per_day=vy,
            zp=cube.zp_tess,
            cadence_sec=cube.cadence_sec,
            rng=rng,
        )
        tid = f"AST_m{mag_ast:.1f}_v{speed:.2f}_{cube.cube_id}"
        c_ast = dataclasses.replace(cube, cube_id=tid, flux=f_ast, flux_err=fe_ast)
        trials.append(
            BenchmarkTrial(
                trial_id=tid,
                category="neg_asteroid",
                cube=c_ast,
                sign=1,
                true_mag=mag_ast,
                true_tpeak=t_cross,
                subtype=f"ast_v{speed:.1f}",
                is_positive=False,
            )
        )

    # 6. Hard Negatives: Fast M-dwarf Flares (10-90 min bursts)
    for i, (rec, cube) in enumerate(gal_cubes):
        t_good = cube.time[cube.quality == 0]
        if len(t_good) < 40:
            continue
        tmin, tmax = float(np.min(t_good)), float(np.max(t_good))
        t0 = float(rng.uniform(tmin + 3.0, tmax - 3.0))
        mag_fl = float(rng.uniform(15.5, 18.2))
        lc_fl = generate_flare_flux_curve(cube.time, t0=t0, peak_mag=mag_fl, zp=cube.zp_tess, rng=rng)
        f_fl, fe_fl = inject_stationary_transient(
            cube.flux,
            cube.flux_err,
            cube.time,
            cube.quality,
            lc_fl,
            x0=cube.target_xy[0] + float(rng.uniform(-0.5, 0.5)),
            y0=cube.target_xy[1] + float(rng.uniform(-0.5, 0.5)),
            cadence_sec=cube.cadence_sec,
            rng=rng,
        )
        tid = f"FLARE_m{mag_fl:.1f}_{cube.cube_id}"
        c_fl = dataclasses.replace(cube, cube_id=tid, flux=f_fl, flux_err=fe_fl)
        trials.append(
            BenchmarkTrial(
                trial_id=tid,
                category="neg_flare",
                cube=c_fl,
                sign=1,
                true_mag=mag_fl,
                true_tpeak=t0,
                subtype="mdwarf_flare",
                is_positive=False,
            )
        )

    return trials


def _is_time_matched(trial: BenchmarkTrial, ev: CandidateEvent) -> bool:
    """Check whether a candidate event temporally matches the ground-truth transient."""
    if trial.category == "inj_kn":
        return trial.true_tpeak is not None and abs(ev.t_peak - trial.true_tpeak) <= 2.5
    if trial.category == "inj_sn":
        if trial.true_t0 is None:
            return True
        # Peak or active rise must occur after explosion (with 1.5d tolerance)
        return ev.t_peak >= (trial.true_t0 - 1.5)
    if trial.category == "real_sn":
        if trial.true_tpeak is None:
            return True
        # Real SN can peak slightly after sector end; accept within [-10, +10]d of tPeak or during rise
        return abs(ev.t_peak - trial.true_tpeak) <= 12.0
    return True


def _compute_m50(mags: np.ndarray, detected: np.ndarray) -> float:
    """Estimate apparent TESS magnitude at 50% completeness via binned logistic/linear crossing."""
    if len(mags) == 0 or not np.any(detected):
        return 0.0
    edges = np.array([17.75, 18.25, 18.75, 19.15, 19.45, 19.75, 20.05, 20.35, 20.65, 21.05])
    centers, rates = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (mags >= a) & (mags < b)
        if np.sum(m) >= 3:
            centers.append(float(np.mean(mags[m])))
            rates.append(float(np.mean(detected[m])))
    if not centers:
        return float(np.median(mags[detected]))
    centers_arr = np.array(centers)
    rates_arr = np.array(rates)
    if rates_arr[0] < 0.5:
        return float(centers_arr[0] - (0.5 - rates_arr[0]) * 2.0)
    if rates_arr[-1] >= 0.5:
        return float(centers_arr[-1])
    for i in range(len(rates_arr) - 1):
        if rates_arr[i] >= 0.5 and rates_arr[i + 1] < 0.5:
            frac = (0.5 - rates_arr[i]) / (rates_arr[i + 1] - rates_arr[i])
            return float(centers_arr[i] + frac * (centers_arr[i + 1] - centers_arr[i]))
    return float(centers_arr[int(np.argmin(np.abs(rates_arr - 0.5)))])


def evaluate_detector(
    detector: Detector,
    split: str = "dev",
    trials: list[BenchmarkTrial] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run detector on all trials in 'dev' or 'lockbox' and return full quantitative report."""
    if trials is None:
        trials = build_benchmark_trials(split=split)

    t0 = time.time()
    results = []
    for tr in trials:
        evs = detector.detect(tr.cube, sign=tr.sign)
        if tr.is_positive:
            # Best time-matched event score (unmatched spikes do NOT count as detections!)
            matched = [e for e in evs if _is_time_matched(tr, e)]
            best_ev = max(matched, key=lambda e: e.score) if matched else None
        else:
            best_ev = max(evs, key=lambda e: e.score) if evs else None

        results.append(
            {
                "trial_id": tr.trial_id,
                "category": tr.category,
                "subtype": tr.subtype,
                "is_positive": tr.is_positive,
                "true_mag": tr.true_mag,
                "true_tpeak": tr.true_tpeak,
                "score": float(best_ev.score) if best_ev is not None else 0.0,
                "det_tpeak": float(best_ev.t_peak) if best_ev is not None else np.nan,
                "det_mag": float(best_ev.peak_mag) if best_ev is not None else np.nan,
                "det_dur": float(best_ev.duration_days) if best_ev is not None else np.nan,
            }
        )
    elapsed = time.time() - t0
    ms_per_cube = 1000.0 * elapsed / max(len(trials), 1)

    # Split negative scores (ALL negative categories: clean + displaced + inverted + asteroids + flares!)
    neg_all = [r for r in results if not r["is_positive"]]
    neg_scores = np.array([r["score"] for r in neg_all], dtype=np.float64)
    neg_clean_scores = np.array(
        [r["score"] for r in neg_all if r["category"] in ("neg_clean", "neg_displaced")], dtype=np.float64
    )
    neg_inv_scores = np.array([r["score"] for r in neg_all if r["category"] == "neg_inv"], dtype=np.float64)
    neg_ast_scores = np.array([r["score"] for r in neg_all if r["category"] == "neg_asteroid"], dtype=np.float64)
    neg_fl_scores = np.array([r["score"] for r in neg_all if r["category"] == "neg_flare"], dtype=np.float64)

    # Operating threshold calibrated strictly to FAR <= 0.02 across ALL negatives (including hard impostors!)
    # Plus strict FAR <= 0.005 (top-0.5% / near-zero false alarm)
    thresh_far02 = float(np.quantile(neg_scores, 0.98)) if len(neg_scores) else 5.0
    thresh_far01 = float(np.quantile(neg_scores, 0.99)) if len(neg_scores) else 5.0
    thresh_zero = float(np.max(neg_scores)) + 1e-6 if len(neg_scores) else 5.0

    # Positive sets
    kn_rows = [r for r in results if r["category"] == "inj_kn"]
    sn_rows = [r for r in results if r["category"] == "inj_sn"]
    real_rows = [r for r in results if r["category"] == "real_sn"]

    kn_faint = [r for r in kn_rows if r["true_mag"] is not None and 19.0 <= r["true_mag"] <= 20.5]
    sn_faint = [r for r in sn_rows if r["true_mag"] is not None and 18.5 <= r["true_mag"] <= 20.5]
    real_bright = [r for r in real_rows if r["true_mag"] is not None and r["true_mag"] <= 18.5]

    # Recall at FAR <= 0.01 (primary strict low-FAR metric) and FAR <= 0.02
    rec_kn_faint_01 = float(np.mean([r["score"] > thresh_far01 for r in kn_faint])) if kn_faint else 0.0
    rec_sn_faint_01 = float(np.mean([r["score"] > thresh_far01 for r in sn_faint])) if sn_faint else 0.0
    rec_kn_faint_02 = float(np.mean([r["score"] > thresh_far02 for r in kn_faint])) if kn_faint else 0.0
    rec_sn_faint_02 = float(np.mean([r["score"] > thresh_far02 for r in sn_faint])) if sn_faint else 0.0
    rec_kn_all_02 = float(np.mean([r["score"] > thresh_far02 for r in kn_rows])) if kn_rows else 0.0
    rec_sn_all_02 = float(np.mean([r["score"] > thresh_far02 for r in sn_rows])) if sn_rows else 0.0

    # Partial AUC over FAR in [0, 0.05] (smooth hillclimbing signal even before FAR=0.01 hits high recall!)
    far_grid = np.linspace(0.0, 0.05, 11)
    kn_pauc_vals, sn_pauc_vals = [], []
    for f in far_grid:
        th = float(np.quantile(neg_scores, 1.0 - f)) if f > 0 else thresh_zero
        kn_pauc_vals.append(float(np.mean([r["score"] > th for r in kn_faint])) if kn_faint else 0.0)
        sn_pauc_vals.append(float(np.mean([r["score"] > th for r in sn_faint])) if sn_faint else 0.0)
    pauc_kn = float(np.mean(kn_pauc_vals))
    pauc_sn = float(np.mean(sn_pauc_vals))

    # Primary Hillclimb Scalar H_score:
    # 60% KN faint recall + 40% SN faint recall (combining strict FAR<=1% and smooth pAUC[0..5%])
    H_score = 0.5 * (0.60 * rec_kn_faint_01 + 0.40 * rec_sn_faint_01) + 0.5 * (0.60 * pauc_kn + 0.40 * pauc_sn)

    # Sensitivity depth m50 at FAR <= 0.02
    kn_mags_arr = np.array([r["true_mag"] for r in kn_rows], dtype=np.float64)
    kn_det_02 = np.array([r["score"] > thresh_far02 for r in kn_rows], dtype=bool)
    sn_mags_arr = np.array([r["true_mag"] for r in sn_rows], dtype=np.float64)
    sn_det_02 = np.array([r["score"] > thresh_far02 for r in sn_rows], dtype=bool)
    m50_kn = _compute_m50(kn_mags_arr, kn_det_02)
    m50_sn = _compute_m50(sn_mags_arr, sn_det_02)

    # Hard gates
    real_sn_bright_rec = float(np.mean([r["score"] > thresh_far02 for r in real_bright])) if real_bright else 1.0
    real_sn_all_rec = float(np.mean([r["score"] > thresh_far02 for r in real_rows])) if real_rows else 1.0
    ast_rej = float(np.mean(neg_ast_scores <= thresh_far02)) if len(neg_ast_scores) else 1.0
    flare_rej = float(np.mean(neg_fl_scores <= thresh_far02)) if len(neg_fl_scores) else 1.0
    inv_far = float(np.mean(neg_inv_scores > thresh_far02)) if len(neg_inv_scores) else 0.0
    # Positive/negative sign symmetry ratio on positives vs inverted controls
    pos_rate_all = float(np.mean([r["score"] > thresh_far02 for r in (kn_rows + sn_rows + real_rows)]))
    pos_neg_ratio = pos_rate_all / max(inv_far, 1e-4)

    summary = {
        "detector": detector.name,
        "version": detector.version,
        "split": split,
        "n_trials": len(trials),
        "elapsed_sec": round(elapsed, 2),
        "ms_per_cube": round(ms_per_cube, 1),
        "H_score": round(H_score, 4),
        "rec_kn_faint_far01": round(rec_kn_faint_01, 4),
        "rec_sn_faint_far01": round(rec_sn_faint_01, 4),
        "rec_kn_faint_far02": round(rec_kn_faint_02, 4),
        "rec_sn_faint_far02": round(rec_sn_faint_02, 4),
        "pauc_kn_05": round(pauc_kn, 4),
        "pauc_sn_05": round(pauc_sn, 4),
        "m50_kn": round(m50_kn, 2),
        "m50_sn": round(m50_sn, 2),
        "real_sn_bright_rec": round(real_sn_bright_rec, 4),
        "real_sn_all_rec": round(real_sn_all_rec, 4),
        "ast_rej_far02": round(ast_rej, 4),
        "flare_rej_far02": round(flare_rej, 4),
        "inv_far02": round(inv_far, 4),
        "pos_neg_ratio": round(pos_neg_ratio, 1),
        "thresh_far01": round(thresh_far01, 3),
        "thresh_far02": round(thresh_far02, 3),
        "thresh_zero": round(thresh_zero, 3),
    }

    if verbose:
        print(
            f"\n=== [{split.upper()}] {detector.name} v{detector.version} "
            f"({len(trials)} trials in {elapsed:.1f}s, {ms_per_cube:.1f} ms/cube) ==="
        )
        print(
            f"  H_score = {summary['H_score']:.4f} | "
            f"KN_faint@1% = {rec_kn_faint_01:.3f} (pAUC={pauc_kn:.3f}) | "
            f"SN_faint@1% = {rec_sn_faint_01:.3f} (pAUC={pauc_sn:.3f})"
        )
        print(
            f"  Depth m50@2%FAR: KN = {m50_kn:.2f} mag | SN = {m50_sn:.2f} mag | "
            f"Real SNe (<=18.5) = {real_sn_bright_rec:.2%} ({sum(r['score']>thresh_far02 for r in real_bright)}/{len(real_bright)}) | "
            f"All Real SNe = {real_sn_all_rec:.2%} ({sum(r['score']>thresh_far02 for r in real_rows)}/{len(real_rows)})"
        )
        print(
            f"  Nulls & Impostors (@th2%={thresh_far02:.2f}, @th1%={thresh_far01:.2f}): "
            f"AstRej={ast_rej:.2%} FlareRej={flare_rej:.2%} InvFAR={inv_far:.2%} Pos/Inv={pos_neg_ratio:.1f}x"
        )
        if split == "dev":
            # Print actionable diagnostics ONLY on dev!
            print("  --- Dev Diagnostics: Top 5 Highest-Scoring False Alarms ---")
            for r in sorted(neg_all, key=lambda x: -x["score"])[:5]:
                print(f"    {r['category']:13s} score={r['score']:7.2f} dur={r['det_dur']:5.2f}d  {r['trial_id']}")
            print("  --- Dev Diagnostics: Brightest Missed Positives (@2%FAR) ---")
            missed = [r for r in (real_rows + kn_rows + sn_rows) if r["score"] <= thresh_far02 and r["true_mag"] is not None]
            for r in sorted(missed, key=lambda x: x["true_mag"])[:6]:
                print(
                    f"    {r['category']:8s} ({r['subtype']:10s}) mag={r['true_mag']:5.2f} "
                    f"score={r['score']:6.2f}  {r['trial_id']}"
                )

    return {"summary": summary, "rows": results if split == "dev" else []}
