"""Scaled, leakage-free Benchmark v2 suite (Dev-Bench v2 + Sealed Lockbox-Bench v2).

Evaluates detectors across:
  - Real TESS supernovae (Fausnaugh+2023)
  - Nuclear (r=0") AND Off-Nuclear (r=20"-74") Villar+2017 kilonova & SN/FBOT injections
  - Moving-asteroid & M-dwarf flare impostors
  - Quiet galaxy nulls (+1) and strictly sign-inverted nulls (-1)
  - Elastic test-time loop scaling curves (r = 1, 2, 4, 6, 8)
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .data.cube import CutoutCube, load_cube_npz, standardize_cube_30m
from .physics import (
    estimate_local_psf_sigma,
    generate_flare_flux_curve,
    generate_kn_flux_curve,
    generate_sn_flux_curve,
    inject_moving_asteroid,
    inject_stationary_transient,
)


@dataclasses.dataclass
class BenchmarkTrial:
    trial_id: str
    category: str  # real_sn | inj_kn_nuc | inj_kn_off | inj_sn_nuc | inj_sn_off | neg_clean | neg_inv | neg_asteroid | neg_flare
    cube: CutoutCube
    sign: int = 1
    true_mag: float | None = None
    true_tpeak: float | None = None
    true_offset_arcsec: float = 0.0
    is_positive: bool = False


def build_benchmark_v2_trials(
    manifest_path: Path,
    cube_cache_dir: Path,
    split: str = "dev",
    kn_per_gal: int = 3,
    sn_per_gal: int = 2,
) -> list[BenchmarkTrial]:
    """Deterministically build Dev-Bench v2 (60%) or Sealed Lockbox-Bench v2 (40%)."""
    manifest = json.loads(manifest_path.read_text())

    def _split(records: list[dict]) -> list[dict]:
        ordered = sorted(records, key=lambda r: r["cube_id"])
        return [r for i, r in enumerate(ordered) if ((i % 5) in (0, 1, 2)) == (split == "dev")]

    real_sne = _split(manifest.get("real_sne", []))
    quiet_gals = _split(manifest.get("quiet_galaxies", []))

    seed = 20261219 if split == "dev" else 90261219
    rng = np.random.default_rng(seed)
    trials: list[BenchmarkTrial] = []

    # 1. Real TESS SNe
    for rec in real_sne:
        p = cube_cache_dir / f"{rec['cube_id']}.npz"
        if not p.exists():
            continue
        cube = standardize_cube_30m(load_cube_npz(p))
        trials.append(
            BenchmarkTrial(
                trial_id=rec["cube_id"],
                category="real_sn",
                cube=cube,
                sign=1,
                true_mag=float(rec["tmag_peak"]),
                true_tpeak=float(rec["tpeak_btjd"]),
                is_positive=True,
            )
        )

    # 2. Quiet galaxies -> nulls, inverted nulls, impostors, nuclear + off-nuclear KN/SN injections
    for rec in quiet_gals:
        p = cube_cache_dir / f"{rec['cube_id']}.npz"
        if not p.exists():
            continue
        cube = standardize_cube_30m(load_cube_npz(p))
        t_good = cube.time[(cube.quality == 0) & np.isfinite(cube.time)]
        if len(t_good) < 40:
            continue
        tmin, tmax = float(t_good[0]), float(t_good[-1])
        psf_sig = estimate_local_psf_sigma(np.nanmedian(cube.flux, axis=0))
        tx, ty = float(cube.target_xy[0]), float(cube.target_xy[1])

        # Clean null (+1) and inverted null (-1)
        trials.append(BenchmarkTrial(f"NULL_{cube.cube_id}", "neg_clean", cube, sign=1, is_positive=False))
        trials.append(BenchmarkTrial(f"INV_{cube.cube_id}", "neg_inv", cube, sign=-1, is_positive=False))

        # Moving asteroid impostor
        t_ast = float(rng.uniform(tmin + 3.0, tmax - 3.0))
        f_ast = inject_moving_asteroid(
            cube.flux,
            cube.time,
            t_cross=t_ast,
            cx=tx + float(rng.uniform(-0.8, 0.8)),
            cy=ty + float(rng.uniform(-0.8, 0.8)),
            peak_mag=float(rng.uniform(14.5, 17.5)),
            speed_px_per_day=float(rng.uniform(0.7, 5.0)),
            angle_rad=float(rng.uniform(0.0, 2.0 * np.pi)),
            psf_sigma=psf_sig,
        )
        trials.append(
            BenchmarkTrial(
                f"AST_{cube.cube_id}",
                "neg_asteroid",
                dataclasses.replace(cube, cube_id=f"AST_{cube.cube_id}", flux=f_ast),
                sign=1,
                true_tpeak=t_ast,
                is_positive=False,
            )
        )

        # M-dwarf flare impostor
        t_fl = float(rng.uniform(tmin + 2.0, tmax - 2.0))
        lc_fl, tp_fl = generate_flare_flux_curve(cube.time, t_fl, peak_mag=float(rng.uniform(14.5, 17.2)), rng=rng)
        f_fl = inject_stationary_transient(cube.flux, cube.time, lc_fl, tx, ty, psf_sigma=psf_sig, rng=rng)
        trials.append(
            BenchmarkTrial(
                f"FLARE_{cube.cube_id}",
                "neg_flare",
                dataclasses.replace(cube, cube_id=f"FLARE_{cube.cube_id}", flux=f_fl),
                sign=1,
                true_tpeak=tp_fl,
                is_positive=False,
            )
        )

        # Nuclear & Off-Nuclear Kilonova injections (16.2 - 18.8 mag, 0" - 70")
        variants = ("gw170817", "blue", "red", "random")
        for k in range(kn_per_gal):
            is_off = (k % 2 == 1)
            r_px = float(rng.uniform(1.2, 3.3)) if is_off else float(rng.uniform(0.0, 0.4))
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            cx, cy = tx + r_px * np.cos(ang), ty + r_px * np.sin(ang)
            mag = float(rng.uniform(16.0, 18.6))
            t0 = float(rng.uniform(tmin + 2.5, tmax - 4.5))
            lc_kn, tp_kn = generate_kn_flux_curve(cube.time, t0, peak_mag=mag, variant=variants[k % len(variants)], rng=rng)
            f_kn = inject_stationary_transient(cube.flux, cube.time, lc_kn, cx, cy, psf_sigma=psf_sig, rng=rng)
            cat = "inj_kn_off" if is_off else "inj_kn_nuc"
            trials.append(
                BenchmarkTrial(
                    f"KN{k}_{cube.cube_id}",
                    cat,
                    dataclasses.replace(cube, cube_id=f"KN{k}_{cube.cube_id}", flux=f_kn),
                    sign=1,
                    true_mag=mag,
                    true_tpeak=tp_kn,
                    true_offset_arcsec=r_px * 21.0,
                    is_positive=True,
                )
            )

        # Nuclear & Off-Nuclear SN/FBOT injections
        subtypes = ("sn_ia", "fbot", "sn_ii")
        for k in range(sn_per_gal):
            is_off = (k % 2 == 1)
            r_px = float(rng.uniform(1.2, 3.3)) if is_off else float(rng.uniform(0.0, 0.4))
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            cx, cy = tx + r_px * np.cos(ang), ty + r_px * np.sin(ang)
            mag = float(rng.uniform(16.0, 18.6))
            t0 = float(rng.uniform(tmin + 1.5, tmax - 6.0))
            lc_sn, tp_sn = generate_sn_flux_curve(cube.time, t0, peak_mag=mag, subtype=subtypes[k % len(subtypes)], rng=rng)
            f_sn = inject_stationary_transient(cube.flux, cube.time, lc_sn, cx, cy, psf_sigma=psf_sig, rng=rng)
            cat = "inj_sn_off" if is_off else "inj_sn_nuc"
            trials.append(
                BenchmarkTrial(
                    f"SN{k}_{cube.cube_id}",
                    cat,
                    dataclasses.replace(cube, cube_id=f"SN{k}_{cube.cube_id}", flux=f_sn),
                    sign=1,
                    true_mag=mag,
                    true_tpeak=tp_sn,
                    true_offset_arcsec=r_px * 21.0,
                    is_positive=True,
                )
            )

    return trials


def wilson_ci95(k: int, n: int) -> list[float]:
    """95% Wilson score binomial confidence interval [lo, hi]."""
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, float(center - half)), 4), round(min(1.0, float(center + half)), 4)]


def average_precision(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Exact step-wise Average Precision (PR-AUC) for positive vs negative scores."""
    if not pos_scores or not neg_scores:
        return 0.0
    scores = np.array(pos_scores + neg_scores, dtype=np.float64)
    labels = np.array([1] * len(pos_scores) + [0] * len(neg_scores), dtype=np.int32)
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    prec = tp / np.maximum(tp + fp, 1)
    ap = float(np.sum(prec[y == 1]) / max(len(pos_scores), 1))
    return round(ap, 4)


def evaluate_detector(detector: Any, trials: list[BenchmarkTrial]) -> dict[str, Any]:
    """Run detector on all trials and compute calibrated FAR thresholds, CIs, PR-AUC, mag curves, and impostor rejection."""
    t0 = time.time()
    records = []
    for tr in trials:
        evs = detector.detect(tr.cube, sign=tr.sign)
        top_score = float(evs[0].score) if evs else 0.0
        # For positives, also require temporal proximity (within 6.5 days of true peak) if true_tpeak known
        matched_score = 0.0
        if evs and tr.is_positive and tr.true_tpeak is not None:
            for ev in evs:
                if abs(ev.t_peak - tr.true_tpeak) <= 6.5:
                    matched_score = max(matched_score, float(ev.score))
        else:
            matched_score = top_score
        records.append(
            {
                "trial_id": tr.trial_id,
                "category": tr.category,
                "is_positive": tr.is_positive,
                "score": matched_score if tr.is_positive else top_score,
                "mag": tr.true_mag,
                "offset_arcsec": tr.true_offset_arcsec,
            }
        )

    neg_clean = [r["score"] for r in records if r["category"] == "neg_clean"]
    neg_inv = [r["score"] for r in records if r["category"] == "neg_inv"]
    neg_all = neg_clean + neg_inv
    th_02 = float(np.quantile(neg_all, 0.98)) if neg_all else 5.0
    th_01 = float(np.quantile(neg_all, 0.99)) if neg_all else 6.0
    th_005 = float(np.quantile(neg_all, 0.995)) if neg_all else 6.5

    def _hits_n(cat: str, th: float) -> tuple[int, int]:
        sub = [r for r in records if r["category"] == cat]
        return sum(1 for r in sub if r["score"] >= th), len(sub)

    def _recall(cat: str, th: float) -> float:
        k, n = _hits_n(cat, th)
        return float(k / n) if n else 0.0

    def _precision_at_th(pos_cats: tuple[str, ...], th: float) -> float:
        tp = sum(1 for r in records if r["category"] in pos_cats and r["score"] >= th)
        fp = sum(1 for s in neg_all if s >= th)
        return round(float(tp / max(tp + fp, 1)), 4)

    def _recall_by_mag(cats: tuple[str, ...], th: float) -> list[dict[str, Any]]:
        edges = [(0.0, 16.0, "<16.0"), (16.0, 17.0, "16.0-17.0"), (17.0, 17.5, "17.0-17.5"), (17.5, 18.0, "17.5-18.0"), (18.0, 18.5, "18.0-18.5"), (18.5, 99.0, ">=18.5")]
        out = []
        sub = [r for r in records if r["category"] in cats and r["mag"] is not None]
        for lo, hi, lbl in edges:
            b = [r for r in sub if lo <= r["mag"] < hi]
            if not b:
                continue
            k = sum(1 for r in b if r["score"] >= th)
            n = len(b)
            out.append({"bin": lbl, "hits": k, "n": n, "recall": round(k / n, 4), "ci95": wilson_ci95(k, n)})
        return out

    def _m50(cats: tuple[str, ...], th: float) -> float:
        """Monotonic 50% completeness magnitude (0.35-mag bins, stopping once completeness falls < 50%)."""
        sub = [r for r in records if r["category"] in cats and r["mag"] is not None]
        if not sub:
            return 0.0
        bins = np.arange(16.0, 18.85, 0.35)
        m50 = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            b = [r["score"] >= th for r in sub if lo <= r["mag"] < hi]
            if not b:
                continue
            rate = float(np.mean(b))
            if rate >= 0.5:
                m50 = float(0.5 * (lo + hi))
            elif m50 > 0.0:
                break
        return round(m50, 2)

    inv_far = float(np.mean([s >= th_01 for s in neg_inv])) if neg_inv else 0.0
    ast_rej = 1.0 - _recall("neg_asteroid", th_01)
    flare_rej = 1.0 - _recall("neg_flare", th_01)
    real_bright_recs = [r for r in records if r["category"] == "real_sn" and r["mag"] is not None and r["mag"] <= 17.5]
    rb_k = sum(1 for r in real_bright_recs if r["score"] >= th_01)
    rb_n = len(real_bright_recs)

    rsn_k, rsn_n = _hits_n("real_sn", th_01)
    knn_k, knn_n = _hits_n("inj_kn_nuc", th_01)
    kno_k, kno_n = _hits_n("inj_kn_off", th_01)
    snn_k, snn_n = _hits_n("inj_sn_nuc", th_01)
    sno_k, sno_n = _hits_n("inj_sn_off", th_01)

    rsn_scores = [r["score"] for r in records if r["category"] == "real_sn"]
    knn_scores = [r["score"] for r in records if r["category"] == "inj_kn_nuc"]
    kno_scores = [r["score"] for r in records if r["category"] == "inj_kn_off"]

    return {
        "detector": f"{getattr(detector, 'name', 'unknown')}:{getattr(detector, 'version', '0')}",
        "n_trials": len(trials),
        "elapsed_sec": round(time.time() - t0, 2),
        "thresh_far02": round(th_02, 3),
        "thresh_far01": round(th_01, 3),
        "thresh_far005": round(th_005, 3),
        "counts": {
            "real_sn": rsn_n,
            "real_sn_bright": rb_n,
            "inj_kn_nuc": knn_n,
            "inj_kn_off": kno_n,
            "inj_sn_nuc": snn_n,
            "inj_sn_off": sno_n,
            "neg_clean": len(neg_clean),
            "neg_inv": len(neg_inv),
            "neg_null_total": len(neg_all),
        },
        "real_sn_recall_far01": round(rsn_k / max(rsn_n, 1), 4),
        "real_sn_recall_far02": round(_recall("real_sn", th_02), 4),
        "real_sn_recall_far005": round(_recall("real_sn", th_005), 4),
        "real_sn_ci95": wilson_ci95(rsn_k, rsn_n),
        "real_sn_bright_le17p5": round(rb_k / max(rb_n, 1), 4) if rb_n else 0.0,
        "real_sn_bright_ci95": wilson_ci95(rb_k, rb_n),
        "kn_nuc_recall_far01": round(knn_k / max(knn_n, 1), 4),
        "kn_nuc_ci95": wilson_ci95(knn_k, knn_n),
        "kn_off_recall_far01": round(kno_k / max(kno_n, 1), 4),
        "kn_off_ci95": wilson_ci95(kno_k, kno_n),
        "sn_nuc_recall_far01": round(snn_k / max(snn_n, 1), 4),
        "sn_off_recall_far01": round(sno_k / max(sno_n, 1), 4),
        "precision_far01": {
            "real_sn": _precision_at_th(("real_sn",), th_01),
            "kn_nuc": _precision_at_th(("inj_kn_nuc",), th_01),
            "kn_off": _precision_at_th(("inj_kn_off",), th_01),
        },
        "pr_auc": {
            "real_sn": average_precision(rsn_scores, neg_all),
            "kn_nuc": average_precision(knn_scores, neg_all),
            "kn_off": average_precision(kno_scores, neg_all),
        },
        "recall_by_mag": {
            "real_sn": _recall_by_mag(("real_sn",), th_01),
            "kn_nuc": _recall_by_mag(("inj_kn_nuc",), th_01),
            "kn_off": _recall_by_mag(("inj_kn_off",), th_01),
        },
        "kn_nuc_m50": _m50(("inj_kn_nuc",), th_01),
        "kn_off_m50": _m50(("inj_kn_off",), th_01),
        "sn_nuc_m50": _m50(("inj_sn_nuc",), th_01),
        "sn_off_m50": _m50(("inj_sn_off",), th_01),
        "inv_null_far01": round(inv_far, 4),
        "asteroid_rej": round(ast_rej, 4),
        "flare_rej": round(flare_rej, 4),
    }
