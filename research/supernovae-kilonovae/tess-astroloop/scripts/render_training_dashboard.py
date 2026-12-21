#!/usr/bin/env python3
"""Render the standalone AstroLoop & AstroLoop-SNKN Training Dashboard + Prism Neural Microscope.

Auto-reads:
  - Live post-training log (e.g. task-1919.log) -> exact live epoch, %, sec/ep, ETA, RAM/MPS telemetry
  - Real PyTorch captured internal tensors (`runs/prism_trace_v061.json`) -> Axel-Prism-style interactive
    3D layer spine, Differential Attention beams (A1 - lambda*A2), layer-by-layer Logit/Anomaly Lens,
    Stream-A vs Stream-B 3D 9x9 spatial height-field, real 24x24 bf16 weight tiles & SwiGLU bars,
    and Apple Silicon M5 Max 64 GB Unified Memory hardware telemetry!
  - Verified Lockbox-Bench v2 + 14-SN Blind Audit JSON (`runs/v061_lockbox_and_audit_eval.json` if present)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.memory import get_memory_stats

DEFAULT_OUT = Path("/Users/kgil/.gemini/antigravity/brain/b97b63cd-d6ed-4d5d-92d5-e5289cb1787b/training_dashboard.html")
DEFAULT_LOG = Path("/Users/kgil/.gemini/antigravity/brain/b97b63cd-d6ed-4d5d-92d5-e5289cb1787b/.system_generated/tasks/task-1919.log")
DEFAULT_LOG_V070 = Path("/Users/kgil/.gemini/antigravity/brain/b97b63cd-d6ed-4d5d-92d5-e5289cb1787b/.system_generated/tasks/task-2330.log")


def _fmt_dur(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m"
    if m > 0:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


def parse_v061_log(log_path: Path) -> dict[str, Any]:
    """Parse live AstroLoop-SNKN v0.6.1 1D & Cube epoch curves, status, ETA, and hardware telemetry."""
    ep_re = re.compile(
        r"\[(1D|Cube) v0\.6\.1 Ep (\d+)/(\d+)\]\s+loss=([0-9.]+)\s+\|\s+val_rec@2%FAR=([0-9.]+)\s+"
        r"\(th=([-0-9.]+),\s*sep=([-0-9.]+)\)\s+\|\s+([0-9.]+)s\s+\|\s+"
        r"RAM avail=([0-9.]+)GB wired=([0-9.]+)GB rss=([0-9.]+)GB\s+\|\s+MPS alloc=([0-9.]+)GB drv=([0-9.]+)GB"
    )
    e1d: list[dict[str, Any]] = []
    ecube: list[dict[str, Any]] = []
    saved_1d = False
    saved_cube = False
    eval_started = False
    eval_done = False

    if log_path.exists():
        txt = log_path.read_text(errors="replace")
        saved_1d = "Saved AstroLoop-SNKN-1D v0.6.1" in txt
        saved_cube = "Saved AstroLoop-SNKN-Cube v0.6.1" in txt
        eval_started = "Evaluating AstroLoop-SNKN v0.6.1" in txt
        eval_done = "Saved full v0.6.1 evaluation" in txt
        for m in ep_re.finditer(txt):
            rec = {
                "ep": int(m.group(2)),
                "tot": int(m.group(3)),
                "loss": float(m.group(4)),
                "rec02": float(m.group(5)),
                "th": float(m.group(6)),
                "sep": float(m.group(7)),
                "sec": float(m.group(8)),
                "ram_avail": float(m.group(9)),
                "ram_wired": float(m.group(10)),
                "rss": float(m.group(11)),
                "mps_alloc": float(m.group(12)),
                "mps_drv": float(m.group(13)),
            }
            if m.group(1) == "1D":
                e1d.append(rec)
            else:
                ecube.append(rec)

    now_local = datetime.now()

    # Compute exact Cube ETA & overall v0.6.1 ETA
    c_done = len(ecube)
    c_tot = ecube[-1]["tot"] if ecube else 10
    if saved_cube or c_done >= c_tot:
        cube_pct = 100.0
        cube_tot_sec = sum(x["sec"] for x in ecube)
        cube_status = "COMPLETE ✓"
        cube_eta = f"Done ({_fmt_dur(cube_tot_sec)})"
        cube_rem_sec = 0.0
    elif c_done > 0:
        # Warmup (Ep 1..3) is ~278s; Joint unfreeze (Ep 4..10) is ~1.22x slower (~340s)
        avg_ep = sum(x["sec"] for x in ecube[-3:]) / min(len(ecube), 3)
        rem_eps = max(c_tot - c_done, 0)
        rem_warm = max(0, 3 - c_done)
        rem_joint = max(0, rem_eps - rem_warm)
        joint_mult = 1.22 if c_done <= 3 else 1.0
        cube_rem_sec = rem_warm * avg_ep + rem_joint * (avg_ep * joint_mult)
        cube_pct = min(99.0, 100.0 * c_done / c_tot)
        eta_clock = (now_local + timedelta(seconds=cube_rem_sec)).strftime("%H:%M")
        cube_status = f"TRAINING Ep {c_done}/{c_tot}"
        cube_eta = f"ETA ~{_fmt_dur(cube_rem_sec)} ({eta_clock})"
    else:
        cube_pct = 5.0 if saved_1d else 0.0
        cube_rem_sec = 46 * 60.0
        cube_status = "BUILDING 3D SAMPLES" if saved_1d else "QUEUED"
        cube_eta = f"ETA ~{_fmt_dur(cube_rem_sec)}"

    # Eval stage status & ETA (~11 min for 864 Lockbox + 14 Audit SNe)
    eval_path = ROOT / "runs" / "v061_lockbox_and_audit_eval.json"
    eval_data = json.loads(eval_path.read_text()) if eval_path.exists() else None
    if eval_done or eval_data is not None:
        ev_pct, ev_status, ev_eta = 100.0, "VERIFIED ✓", "Done (~11m)"
        total_rem_sec = 0.0
    elif eval_started:
        ev_pct, ev_status, ev_eta = 50.0, "EVALUATING LIVE", "ETA ~6m"
        total_rem_sec = 360.0
    else:
        ev_pct = 0.0
        total_rem_sec = cube_rem_sec + 660.0
        eta_all = (now_local + timedelta(seconds=total_rem_sec)).strftime("%H:%M")
        ev_status = "QUEUED NEXT"
        ev_eta = f"~11m (done ~{eta_all})"

    d1_tot_sec = sum(x["sec"] for x in e1d) + 113.3 if e1d else 0.0
    best_1d_rec = max((x["rec02"] for x in e1d), default=0.0)
    last_1d = e1d[-1] if e1d else {}
    last_cu = ecube[-1] if ecube else {}

    v061_stages = [
        {
            "title": "Step 1: Real SN & Hard-Neg Harvest",
            "desc": "404 real TESS SNe + 277 hard negs + 14 audit SNe",
            "pct": 100.0,
            "status": "COMPLETE ✓",
            "eta": "Done (44m 24s)",
            "metric": "587 new cubes + 240 Dev",
            "sub": "100% Lockbox- & Audit-disjoint",
            "color": "var(--success)",
        },
        {
            "title": "Step 2: AstroLoop-SNKN-1D v0.6.1",
            "desc": "14.63M v0.6.0 base + Stream-B Dual-Stream Head (16 ep)",
            "pct": 100.0 if saved_1d else round(100.0 * len(e1d) / 16.0, 1),
            "status": "COMPLETE ✓" if saved_1d else f"Ep {len(e1d)}/16",
            "eta": f"Done ({_fmt_dur(d1_tot_sec)})" if saved_1d else "Running",
            "metric": f"loss={last_1d.get('loss', 0):.4f} · sep={last_1d.get('sep', 0):.2f}",
            "sub": f"Best val@2%FAR: {100*best_1d_rec:.1f}% · SN2025gxs p=0.81 vs 0.01",
            "color": "var(--success)" if saved_1d else "var(--primary)",
        },
        {
            "title": "Step 3: AstroLoop-SNKN-Cube v0.6.1",
            "desc": "3.67M Cube base + 3D Stream-B Localization Head (10 ep)",
            "pct": round(cube_pct, 1),
            "status": cube_status,
            "eta": cube_eta,
            "metric": f"loss={last_cu.get('loss', 0):.4f} · sep={last_cu.get('sep', 0):.2f}" if last_cu else "Preparing 3,374 3D samples",
            "sub": f"{last_cu.get('sec', 278):.0f}s/ep · MPS {last_cu.get('mps_drv', 10.1):.1f} GB · {last_cu.get('ram_avail', 21.6):.1f} GB free" if last_cu else "3,374 samples (1,676 pos / 1,698 neg)",
            "color": "var(--success)" if saved_cube else "var(--warning)",
        },
        {
            "title": "Step 4: Lockbox v2 + 14-SN Blind Audit",
            "desc": "864 unseen Lockbox trials + 14 held-out Footprint SNe",
            "pct": round(ev_pct, 1),
            "status": ev_status,
            "eta": ev_eta,
            "metric": (
                f"Real SN: {100*eval_data['lockbox_unified']['real_sn_recall_far01']:.1f}% · Off-KN: {100*eval_data['lockbox_unified']['kn_off_recall_far01']:.1f}%"
                if eval_data else "Exit gate: Bright SN >= 80%, Off-KN >= 80%"
            ),
            "sub": "Then auto-launch Phase 3 (1,161 ZTF-blind tiles)",
            "color": "var(--success)" if eval_data else "var(--chart-1)",
        },
    ]

    latest_mem = last_cu or last_1d
    live_mem = get_memory_stats()

    # Also parse live AstroLoop-SNKN v0.7.0 (Cross-Sector + Gaia 2D Priors + 8-Class + Physics) log!
    v070_re = re.compile(
        r"\[Cube v0\.7\.0 Ep (\d+)/(\d+)\]\s+loss=([0-9.]+)\s+\|\s+val@2%FAR=([0-9.]+)\s+"
        r"\(th=([-0-9.]+),\s*sep=([-0-9.]+)\)\s+\|\s+8-cls=([0-9.]+)%\s+\|\s+magMAE=([0-9.]+)\s+\|\s+([0-9.]+)s\s+\|\s+"
        r"RAM avail=([0-9.]+)GB wired=([0-9.]+)GB rss=([0-9.]+)GB\s+\|\s+MPS alloc=([0-9.]+)GB drv=([0-9.]+)GB"
    )
    e70: list[dict[str, Any]] = []
    saved_70 = False
    eval_70_started = False
    if DEFAULT_LOG_V070.exists():
        t70 = DEFAULT_LOG_V070.read_text(errors="replace")
        saved_70 = "Saved AstroLoop-SNKN-Cube v0.7.0" in t70
        eval_70_started = "Evaluating AstroLoop-SNKN-Cube v0.7.0" in t70
        for m in v070_re.finditer(t70):
            e70.append(
                {
                    "ep": int(m.group(1)),
                    "tot": int(m.group(2)),
                    "loss": float(m.group(3)),
                    "rec02": float(m.group(4)),
                    "th": float(m.group(5)),
                    "sep": float(m.group(6)),
                    "cls8": float(m.group(7)),
                    "mag_mae": float(m.group(8)),
                    "sec": float(m.group(9)),
                    "ram_avail": float(m.group(10)),
                    "ram_wired": float(m.group(11)),
                    "rss": float(m.group(12)),
                    "mps_alloc": float(m.group(13)),
                    "mps_drv": float(m.group(14)),
                }
            )
    ev70_path = ROOT / "runs" / "v070_lockbox_and_audit_eval.json"
    ev70_data = json.loads(ev70_path.read_text()) if ev70_path.exists() else None
    n70_done = len(e70)
    n70_tot = e70[-1]["tot"] if e70 else 11
    if saved_70 or n70_done >= n70_tot:
        p70_tr, st70_tr, rem70_tr = 100.0, "COMPLETE ✓", 0.0
        eta70_tr = f"Done ({_fmt_dur(sum(x['sec'] for x in e70))})"
    elif n70_done > 0:
        avg70 = sum(x["sec"] for x in e70[-3:]) / min(len(e70), 3)
        rem70_tr = max(n70_tot - n70_done, 0) * avg70
        p70_tr = min(99.0, 100.0 * n70_done / n70_tot)
        st70_tr = f"TRAINING Ep {n70_done}/{n70_tot}"
        eta70_tr = f"ETA ~{_fmt_dur(rem70_tr)} ({(now_local + timedelta(seconds=rem70_tr)).strftime('%H:%M')})"
    else:
        p70_tr, rem70_tr = 5.0, 60 * 60.0
        st70_tr, eta70_tr = "BUILDING MULTI-STREAM DATA", "ETA ~60m"

    if ev70_data is not None:
        p70_ev, st70_ev, eta70_ev, rem70_all = 100.0, "VERIFIED ✓", "Done (~3m)", 0.0
    elif eval_70_started:
        p70_ev, st70_ev, eta70_ev, rem70_all = 50.0, "EVALUATING LIVE", "ETA ~2m", 120.0
    else:
        p70_ev = 0.0
        rem70_all = rem70_tr + 180.0
        st70_ev = "QUEUED NEXT"
        eta70_ev = f"~3m (done ~{(now_local + timedelta(seconds=rem70_all)).strftime('%H:%M')})"

    last70 = e70[-1] if e70 else {}
    ev72_path = ROOT / "runs" / "v072_lockbox_and_shift_eval.json"
    ev72_data = json.loads(ev72_path.read_text()) if ev72_path.exists() else None
    ev72_8sn_path = ROOT / "runs" / "v072_untargeted_8sn_verify.json"
    ev72_8sn = json.loads(ev72_8sn_path.read_text()) if ev72_8sn_path.exists() else None
    ev71_fast_path = ROOT / "runs" / "v071_fast200s_eval.json"
    ev71_fast = json.loads(ev71_fast_path.read_text()) if ev71_fast_path.exists() else None

    total_fields_done = 102382
    db_path = ROOT / "runs" / "discovery_hub.db"
    if db_path.exists():
        try:
            import sqlite3
            con = sqlite3.connect(str(db_path), timeout=5.0)
            total_fields_done = int(con.execute("SELECT COUNT(*) FROM targets WHERE status='done'").fetchone()[0])
            con.close()
        except Exception:
            pass

    # Also load live AstroJEPA v0.8.0 (106k Cubes · 3x3x2 PSF-Tubelet V-JEPA 2.1 + LeJEPA SIGReg) progress!
    v08_dir = ROOT / "runs" / "astro_jepa_v08_106k"
    v08_prog_p = v08_dir / "live_progress.json"
    v08_log_p = v08_dir / "train_log.jsonl"
    v08_prog = json.loads(v08_prog_p.read_text()) if v08_prog_p.exists() else {}
    v08_epochs = []
    if v08_log_p.exists():
        for ln in v08_log_p.read_text().splitlines():
            if ln.strip():
                try:
                    v08_epochs.append(json.loads(ln))
                except Exception:
                    pass
    v08_pct = float(v08_prog.get("pct", 100.0 if v08_epochs and v08_epochs[-1].get("epoch", 0) >= 8 else 0.0))
    v08_status = (
        f"TRAINING Ep {v08_prog.get('epoch')}/{v08_prog.get('total_epochs')} ({v08_pct:.1f}%)"
        if v08_prog and v08_prog.get("status") == "training"
        else ("COMPLETE ✓" if v08_epochs else "STARTING...")
    )
    v08_eta = f"ETA ~{v08_prog['eta_min']:.0f}m ({v08_prog.get('steps_per_sec', 0):.2f} st/s)" if v08_prog.get("eta_min") is not None else "Loading 106k shards..."
    v08_last_ep = v08_epochs[-1] if v08_epochs else {}
    v08_metric = (
        f"ZS-AUROC: {v08_last_ep['zs_auroc']:.4f} · Loss: {v08_last_ep['train_loss']:.4f} · SIGReg: {v08_last_ep['sigreg_global']:.4f}"
        if v08_last_ep
        else (
            f"Loss: {v08_prog['loss']:.4f} · Mask: {v08_prog['pred_masked']:.4f} · SIGReg: {v08_prog['sigreg_global']:.4f}"
            if v08_prog
            else "3×3×2 PSF-Tubelets (544 tok) · Symlog-Fourier EANE · Telemetry Actions"
        )
    )
    v08_sub = (
        f"{v08_prog.get('n_train_cubes', 106000):,} real TESS cubes · {v08_prog.get('n_params_m', 5.9):.2f}M params · {v08_prog.get('mem', 'MPS bfloat16')}"
        if v08_prog
        else "106k real TESS cubes · V-JEPA 2.1 Dense+Deep + LeJEPA SIGReg + V-JEPA 2-AC"
    )

    v070_stages = [
        {
            "title": "Step 1: v0.7.0 Multi-Stream 3D",
            "desc": "Stream A+B+C (588 quiet ref sectors) + 1,101 Gaia DR3 2D maps + 8-Class + Physics",
            "pct": 100.0,
            "status": "COMPLETE ✓",
            "eta": "Done (11 ep)",
            "metric": (
                f"Real SN: {100*ev70_data['lockbox_cube']['real_sn_recall_far01']:.1f}% · Off-KN: {100*ev70_data['lockbox_cube']['kn_off_recall_far01']:.1f}% · 100% Ast"
                if ev70_data else "63.9% Real SN · 100% Ast"
            ),
            "sub": "Phases 4A–4I scanned 102,382 fields (103 real astrophysical recoveries)",
            "color": "var(--success)",
        },
        {
            "title": "Step 2: AstroFast200sNet v0.7.1",
            "desc": "852k 4-layer Diff-Attn on native 200s/600s ±12h zoom cubes (ch28 post-gap timer)",
            "pct": 100.0 if ev71_fast else 0.0,
            "status": "COMPLETE ✓" if ev71_fast else "QUEUED",
            "eta": "Done (CPU, wired into live vetter)",
            "metric": (
                f"SBO/GRB@1%FAR: {100*ev71_fast.get('sbo_grb_recall_far01', 0.967):.1f}% · 4-cls: {100*ev71_fast.get('acc4', 0.957):.1f}%"
                if ev71_fast else "96.7% SBO/GRB · 99.3% Flare Rej"
            ),
            "sub": "99.3% M-dwarf flare rej · 98.7% post-gap artifact rej · live in vetter",
            "color": "var(--success)",
        },
        {
            "title": "Step 3: v0.7.2 Zero-Shortcut 3D",
            "desc": "Strict integer-lattice SpatialRoPE2D + 5,320 off-center shifted + D4 dihedral samples",
            "pct": 100.0 if ev72_data else 0.0,
            "status": "COMPLETE ✓" if ev72_data else "TRAINING",
            "eta": "Done (7 ep, float32 loss, 0 NaNs)",
            "metric": (
                f"Real SN: {100*ev72_data['lockbox_v072']['real_sn_recall_far01']:.1f}% · Off-KN: {100*ev72_data['lockbox_v072']['kn_off_recall_far01']:.1f}% · 100% Ast"
                if ev72_data else "59.7% SN · 83.0% Off-KN"
            ),
            "sub": (
                f"th_1%={ev72_data['lockbox_v072']['thresh_far01']:.3f} · PR_SN={ev72_data['lockbox_v072']['pr_auc']['real_sn']:.3f} · InvNull=0.0%"
                if ev72_data else "Eliminates -5.9 logit sub-pixel shortcut"
            ),
            "color": "var(--success)" if ev72_data else "var(--warning)",
        },
        {
            "title": "Step 4: Phase 6 v6.8 Full-FFI Search",
            "desc": "Direct AWS S3 2048×2048 streaming + v6.8 slow-SN DIA + 2D-axis RTS guard + 8-worker vetter",
            "pct": 100.0 if ev72_8sn else 0.0,
            "status": "LIVE ON CPU ✓",
            "eta": f"{total_fields_done:,} total fields scanned",
            "metric": "v6.8 SN2018fub MISS → HIT (108.5σ) · 1st SkyDex finding merged (CD-40 5673!)",
            "sub": "Running continuously on CPU + network alongside AstroJEPA v0.8.0 MPS training",
            "color": "var(--success)",
        },
        {
            "title": "Step 5: AstroJEPA v0.8.0 (106k MPS ★)",
            "desc": "3×3×2 PSF-Tubelet + Symlog-Fourier EANE + V-JEPA 2.1 + Telemetry Actions + LeJEPA SIGReg",
            "pct": v08_pct,
            "status": v08_status,
            "eta": v08_eta,
            "metric": v08_metric,
            "sub": v08_sub,
            "color": "var(--chart-1)" if v08_pct < 100.0 else "var(--success)",
        },
    ]
    if last70:
        latest_mem = last70

    return {
        "generated_local": now_local.strftime("%Y-%m-%d %H:%M:%S PT"),
        "total_fields_done": total_fields_done,
        "v061_1d_epochs": e1d,
        "v061_cube_epochs": ecube,
        "v061_stages": v061_stages,
        "v061_overall_pct": round(sum(s["pct"] for s in v061_stages) / len(v061_stages), 1),
        "v061_total_eta": "ALL COMPLETE ✓" if total_rem_sec <= 0 else f"~{_fmt_dur(total_rem_sec)} left (est. {(now_local + timedelta(seconds=total_rem_sec)).strftime('%H:%M PT')})",
        "v070_epochs": e70,
        "v070_stages": v070_stages,
        "v070_overall_pct": round(sum(s["pct"] for s in v070_stages) / len(v070_stages), 1),
        "v070_total_eta": f"AstroJEPA v0.8.0 (106k): {v08_status} · {v08_eta}",
        "v08_prog": v08_prog,
        "v08_epochs": v08_epochs,
        "v070_eval": ev70_data,
        "v072_eval": ev72_data,
        "v072_8sn": ev72_8sn,
        "v071_fast": ev71_fast,
        "v061_eval": eval_data,
        "live_hw": {
            "ram_total_gb": 64.0,
            "ram_avail_gb": round(float(latest_mem.get("ram_avail", live_mem.get("avail_gb", 24.0))), 1),
            "ram_wired_gb": round(float(latest_mem.get("ram_wired", live_mem.get("wired_gb", 12.0))), 1),
            "mps_drv_gb": round(float(latest_mem.get("mps_drv", live_mem.get("mps_driver_gb", 0.0))), 2),
            "mps_alloc_gb": round(float(latest_mem.get("mps_alloc", live_mem.get("mps_alloc_gb", 0.0))), 2),
            "rss_gb": round(float(latest_mem.get("rss", live_mem.get("rss_gb", 0.4))), 2),
        },
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AstroLoop &amp; AstroLoop-SNKN — Training Scorecard &amp; Prism Microscope</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    .tooltip-box { pointer-events: none; transition: opacity 0.12s ease; }
    svg text { font-size: 12px; fill: var(--muted-foreground); }
    svg .axis-title { font-size: 12px; font-weight: 500; fill: var(--foreground); }
    .tab-btn { transition: background-color 0.15s, color 0.15s, border-color 0.15s; }
  </style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased p-4 sm:p-6 m-0">
  <div class="max-w-7xl mx-auto space-y-5 min-w-0">

    <!-- Header -->
    <div class="flex flex-col lg:flex-row lg:items-end justify-between gap-3 pb-4 border-b border-[var(--border)]">
      <div class="space-y-1.5 min-w-0">
        <div id="hdr-badges" class="flex flex-wrap items-center gap-2"></div>
        <h1 id="hdr-title" class="text-xl sm:text-2xl font-semibold tracking-tight text-[var(--foreground)]">
          AstroLoop &amp; AstroLoop-SNKN — Training &amp; Prism Microscope
        </h1>
        <p id="hdr-sub" class="text-xs sm:text-sm text-[var(--muted-foreground)]"></p>
      </div>
      <div class="flex flex-wrap items-center gap-3 shrink-0">
        <div class="text-xs font-mono text-[var(--muted-foreground)] text-right">
          <div id="hdr-ts"></div>
          <div id="hdr-eta-line" class="text-[var(--foreground)] font-medium"></div>
        </div>
        <select id="ver-select" class="text-xs font-medium rounded-lg px-3 py-1.5 bg-[var(--card)] text-[var(--foreground)] border border-[var(--border)]">
          <option value="v070" selected>v0.8.0 AstroJEPA (106k Live ★) + v0.7.2 Pipeline</option>
          <option value="v061">v0.6.1 Dual-Stream (Verified ✓)</option>
          <option value="v060">v0.6.0 Base Pretrain (106k ✓)</option>
          <option value="compare">Compare v0.5 → v0.7.2</option>
          <option value="v05">v0.5 Legacy (10k + 50k)</option>
        </select>
      </div>
    </div>

    <!-- Top KPI Strip -->
    <div id="kpi-strip" class="grid grid-cols-2 lg:grid-cols-4 gap-3"></div>

    <!-- Step-by-Step Live Status & ETA Panel (Always visible for current track!) -->
    <div id="status-panel" class="p-4 rounded-xl bg-[var(--card)] border border-[var(--border)] space-y-3"></div>

    <!-- =========================================================================
         ASTROLOOP PRISM — 3D Architecture & M5 Max Neural Microscope (Real Tensors!)
         Inspired by axel-labs-inc/prism, adapted for Differential Transformers + MPS
         ========================================================================= -->
    <section class="rounded-xl bg-[var(--card)] border border-[var(--border)] p-4 space-y-4 min-w-0">
      <div class="flex flex-col md:flex-row md:items-center justify-between gap-3 pb-3 border-b border-[var(--card-border)]">
        <div class="space-y-0.5 min-w-0">
          <div class="flex flex-wrap items-center gap-2">
            <h2 class="text-base font-semibold text-[var(--foreground)]">AstroLoop Prism — Neural &amp; Silicon Microscope</h2>
            <span class="px-2 py-0.5 text-xs font-mono rounded-full bg-[var(--secondary)] text-[var(--primary)]">Real Captured PyTorch Tensors</span>
            <span id="prism-specimen-pill" class="px-2 py-0.5 text-xs font-mono rounded-full bg-[var(--secondary)] text-[var(--success)]"></span>
          </div>
          <p class="text-xs text-[var(--muted-foreground)]">
            Interactive 3D layer spine, Differential Attention cancellation beams (A<sub>1</sub> &minus; &lambda;&middot;A<sub>2</sub>), Layer Logit/Anomaly Lens, Stream-A vs Stream-B 3D PSF height-field, BF16 weight tiles &amp; M5 Max Unified Memory telemetry
          </p>
        </div>
        <div class="flex flex-wrap items-center gap-2 text-xs shrink-0">
          <select id="prism-arch" class="rounded-lg px-2.5 py-1.5 bg-[var(--background)] text-[var(--foreground)] border border-[var(--border)] font-medium">
            <option value="v070cube" selected>AstroLoop-SNKN-Cube v0.7.0 (Multi-Stream 3D · 4.7M)</option>
            <option value="snkn1d">AstroLoop-SNKN-1D v0.6.1 (Dual-Stream 16.1M)</option>
            <option value="base1d">AstroLoop1D v0.6.0 (Base 14.6M · 12 Blocks)</option>
            <option value="cube3d">AstroLoopCube v0.6.0 (3D 9×9+8 · 3.7M)</option>
          </select>
          <select id="prism-specimen" class="rounded-lg px-2.5 py-1.5 bg-[var(--background)] text-[var(--foreground)] border border-[var(--border)] font-medium">
            <option value="sn_pos" selected>Real SN2025gxs (+1) · p=0.810</option>
            <option value="sn_neg">SN2025gxs Mirror (&minus;1) · p=0.013</option>
            <option value="hn">Real-Sky Hard Negative · S62</option>
          </select>
          <button id="prism-play" class="px-2.5 py-1.5 rounded-lg bg-[var(--primary)] text-[var(--primary-foreground)] font-medium cursor-pointer">Pause Pulse</button>
        </div>
      </div>

      <!-- 2-Column Prism Microscope Workspace -->
      <div class="grid grid-cols-1 lg:grid-cols-12 gap-4 items-stretch">
        <!-- Left (5 cols): Interactive 3D Isometric Layer Spine Canvas -->
        <div class="lg:col-span-5 rounded-xl bg-[var(--background)] border border-[var(--border)] p-3 flex flex-col justify-between space-y-2 min-w-0">
          <div class="flex items-center justify-between text-xs">
            <span class="font-semibold text-[var(--foreground)]">3D Isometric Layer Spine</span>
            <span class="font-mono text-[var(--muted-foreground)]">Click any slab to X-Ray</span>
          </div>
          <div class="relative w-full">
            <canvas id="prism-3d-canvas" width="480" height="360" class="w-full h-auto block rounded-lg cursor-pointer"></canvas>
          </div>
          <div id="prism-selected-bar" class="p-2.5 rounded-lg bg-[var(--card)] border border-[var(--card-border)] text-xs font-mono flex flex-wrap items-center justify-between gap-2"></div>
        </div>

        <!-- Right (7 cols): Layer X-Ray Inspector (4 Interactive Tabs) -->
        <div class="lg:col-span-7 rounded-xl bg-[var(--background)] border border-[var(--border)] p-3 flex flex-col justify-between space-y-3 min-w-0">
          <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)]">
            <div class="flex flex-wrap gap-1.5 text-xs" id="prism-tabs">
              <button data-tab="v070" class="tab-btn px-2.5 py-1 rounded-md font-medium bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">1. v0.7.0 Stream-C &amp; 8-Class</button>
              <button data-tab="lens" class="tab-btn px-2.5 py-1 rounded-md font-medium bg-[var(--card)] text-[var(--muted-foreground)] border border-[var(--border)] cursor-pointer">2. Logit &amp; Anomaly Lens</button>
              <button data-tab="attn" class="tab-btn px-2.5 py-1 rounded-md font-medium bg-[var(--card)] text-[var(--muted-foreground)] border border-[var(--border)] cursor-pointer">3. Diff-Attn Beams</button>
              <button data-tab="streams" class="tab-btn px-2.5 py-1 rounded-md font-medium bg-[var(--card)] text-[var(--muted-foreground)] border border-[var(--border)] cursor-pointer">4. Stream-A/B &amp; 3D PSF</button>
              <button data-tab="weights" class="tab-btn px-2.5 py-1 rounded-md font-medium bg-[var(--card)] text-[var(--muted-foreground)] border border-[var(--border)] cursor-pointer">5. BF16 Tiles &amp; SwiGLU</button>
            </div>
            <span id="prism-tab-badge" class="text-xs font-mono text-[var(--muted-foreground)]"></span>
          </div>
          <div id="prism-xray-body" class="flex-1 min-h-[300px] flex flex-col justify-between space-y-2.5"></div>
        </div>
      </div>

      <!-- Bottom Strip: Apple Silicon M5 Max Unified Memory & Silicon Telemetry -->
      <div class="rounded-xl bg-[var(--background)] border border-[var(--border)] p-3.5 space-y-2.5">
        <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
          <div class="flex items-center gap-2">
            <span class="font-semibold text-[var(--foreground)]">Apple Silicon Hardware Microscope</span>
            <span id="hw-chip-badge" class="px-2 py-0.5 rounded bg-[var(--card)] border border-[var(--card-border)] font-mono text-[var(--primary)]"></span>
          </div>
          <span id="hw-mem-summary" class="font-mono text-[var(--muted-foreground)]"></span>
        </div>
        <!-- 64 GB Unified Memory Segmented Bar -->
        <div class="space-y-1">
          <div id="hw-mem-bar" class="w-full h-5 rounded-md overflow-hidden flex border border-[var(--border)] bg-[var(--card)] relative"></div>
          <div id="hw-mem-legend" class="flex flex-wrap gap-x-4 gap-y-1 text-xs font-mono text-[var(--muted-foreground)]"></div>
        </div>
        <!-- Per-Model Silicon Profile Cards -->
        <div id="hw-model-grid" class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5 pt-1"></div>
      </div>
    </section>

    <!-- Primary Training Curves Row -->
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
      <div class="p-4 rounded-xl bg-[var(--card)] border border-[var(--border)] space-y-3 min-w-0">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 id="nll-title" class="text-sm font-semibold text-[var(--foreground)]"></h2>
            <p id="nll-sub" class="text-xs text-[var(--muted-foreground)]"></p>
          </div>
          <span id="nll-badge" class="text-xs font-mono px-2 py-0.5 rounded bg-[var(--secondary)] text-[var(--primary)]"></span>
        </div>
        <div id="chart-nll" class="w-full overflow-x-auto relative"></div>
        <div id="legend-nll" class="flex flex-wrap gap-x-4 gap-y-1.5 text-xs text-[var(--muted-foreground)] pt-1 border-t border-[var(--card-border)]"></div>
      </div>

      <div class="p-4 rounded-xl bg-[var(--card)] border border-[var(--border)] space-y-3 min-w-0">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 id="gain-title" class="text-sm font-semibold text-[var(--foreground)]"></h2>
            <p id="gain-sub" class="text-xs text-[var(--muted-foreground)]"></p>
          </div>
          <span id="gain-badge" class="text-xs font-mono px-2 py-0.5 rounded bg-[var(--secondary)] text-[var(--success)]"></span>
        </div>
        <div id="chart-gain" class="w-full overflow-x-auto relative"></div>
        <div id="legend-gain" class="flex flex-wrap gap-x-4 gap-y-1.5 text-xs text-[var(--muted-foreground)] pt-1 border-t border-[var(--card-border)]"></div>
      </div>
    </div>

    <!-- Scientific Ablation + Lockbox Benchmark Row -->
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
      <div class="p-4 rounded-xl bg-[var(--card)] border border-[var(--border)] space-y-3 min-w-0">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 class="text-sm font-semibold text-[var(--foreground)]">Controlled 3-Seed Ablation &amp; Scaling Ladder</h2>
            <p class="text-xs text-[var(--muted-foreground)]">10,240 CPM cubes · 1,962 Frozen Eval · Lockbox v2 (mean &plusmn; std, 3 seeds)</p>
          </div>
          <span class="text-xs font-mono px-2 py-0.5 rounded bg-[var(--secondary)] text-[var(--success)]">Winner: AstroFlat (K=1) · 1.9&times; faster</span>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-left border-collapse text-xs font-mono tabular-nums">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)] font-sans">
                <th class="py-1.5 pr-2">Architecture (3 seeds)</th>
                <th class="py-1.5 pr-2 text-right">Params</th>
                <th class="py-1.5 pr-2 text-right">Time</th>
                <th class="py-1.5 pr-2 text-right">Frozen ch0</th>
                <th class="py-1.5 pr-2 text-right">PureNN PR</th>
                <th class="py-1.5 text-right">Hyb SN / PR</th>
              </tr>
            </thead>
            <tbody id="ablation-tbody" class="divide-y divide-[var(--card-border)]"></tbody>
          </table>
        </div>
        <div class="text-xs text-[var(--muted-foreground)] pt-1 border-t border-[var(--card-border)]">
          <strong class="text-[var(--foreground)]">Why v0.6.0 &rarr; v0.6.1:</strong> Unique <span class="font-mono">K=1</span> Diff-Transformer layers beat looped recurrence by <span class="font-mono">~3&sigma;</span> at <span class="font-mono">1.9&times;–3.3&times;</span> speed; v0.6.1 adds Dual-Stream (Stream B un-CPM) post-training to rescue bright slow SNe erased by SVD CPM.
        </div>
      </div>

      <div class="p-4 rounded-xl bg-[var(--card)] border border-[var(--border)] space-y-3 min-w-0">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 class="text-sm font-semibold text-[var(--foreground)]">Sealed Lockbox-Bench v2 (N=864) &amp; Recall vs Mag</h2>
            <p class="text-xs text-[var(--muted-foreground)]">Fixed 1.0% FAR on N=176 unseen real+inverted nulls · N=72 real TNS SNe, N=176 nuc/off KNe</p>
          </div>
          <select id="mag-cat" class="text-xs rounded px-2 py-1 bg-[var(--secondary)] text-[var(--foreground)] border border-[var(--border)]">
            <option value="real_sn" selected>Real TNS SNe (N=72): AstroLoop vs GLRT</option>
            <option value="kn_nuc">Nuclear Kilonovae (N=176)</option>
          </select>
        </div>
        <div id="chart-mag" class="w-full overflow-x-auto relative"></div>
        <div class="overflow-x-auto pt-1 border-t border-[var(--card-border)]">
          <table class="w-full text-left border-collapse text-xs font-mono tabular-nums">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)] font-sans">
                <th class="py-1 pr-2">Detector</th>
                <th class="py-1 pr-2 text-right">th@1%</th>
                <th class="py-1 pr-2 text-right">Real SN / Off-KN</th>
                <th class="py-1 pr-2 text-right">Prec</th>
                <th class="py-1 text-right">PR-AUC</th>
              </tr>
            </thead>
            <tbody id="lockbox-ci-tbody" class="divide-y divide-[var(--card-border)]"></tbody>
          </table>
        </div>
      </div>
    </div>

    <div id="tooltip" class="tooltip-box fixed z-50 opacity-0 px-2.5 py-1.5 rounded-md text-xs font-mono bg-[var(--card)] text-[var(--foreground)] border border-[var(--border)] shadow-lg"></div>
  </div>

  <script>
    const LIVE = __LIVE_JSON__;
    const PRISM = __PRISM_JSON__;

    // === Historical verified pretraining trajectories ===
    const v051_1d = [
      {steps:264,lbl:"S1 Ep1",v:0.04237,vg:-0.02678},{steps:1056,lbl:"S1 Ep4",v:-0.05009,vg:-0.00544},
      {steps:3960,lbl:"S1 Ep15",v:-0.12127,vg:-0.00157},{steps:5332,lbl:"50k Ep1",v:-0.14548,vg:-0.00052},
      {steps:8076,lbl:"50k Ep3",v:-0.16569,vg:-0.00061},{steps:10820,lbl:"50k Ep5",v:-0.18480,vg:0.00073},
      {steps:13564,lbl:"50k Ep7",v:-0.19887,vg:0.00321},{steps:16308,lbl:"50k Ep9",v:-0.20535,vg:0.00418},
      {steps:20424,lbl:"50k Ep12",v:-0.21001,vg:0.00447},
    ];
    const v051_cube = [
      {steps:1500,lbl:"S1 1.5k",v:-0.5452,vg:-0.0061},{steps:3072,lbl:"S1 Ep1",v:-0.5685,vg:-0.0009},
      {steps:6144,lbl:"S1 Ep2",v:-0.5819,vg:0.0004},{steps:11144,lbl:"50k 5k",v:-0.5829,vg:0.0017},
      {steps:16144,lbl:"50k 10k",v:-0.5903,vg:0.0026},{steps:17226,lbl:"50k Ep1",v:-0.5908,vg:0.0029},
    ];
    const v050_1d = [
      {steps:96,lbl:"10k Ep1",v:0.86887,vg:0.06974},{steps:384,lbl:"10k Ep4",v:0.084,vg:-0.04433},
      {steps:1536,lbl:"10k Ep16",v:-0.41337,vg:-0.01885},{steps:2880,lbl:"10k Ep30",v:-0.60551,vg:0.00992},
      {steps:5280,lbl:"Hyb Ep55",v:-0.64230,vg:0.00970},
    ];
    const v050_cube = [
      {steps:1152,lbl:"10k Ep1",v:-0.54836,vg:-0.02223},{steps:3456,lbl:"10k Ep3",v:-0.72601,vg:0.00377},
      {steps:8064,lbl:"10k Ep7",v:-0.81072,vg:0.01895},{steps:11520,lbl:"10k Ep10",v:-0.82568,vg:0.02128},
    ];
    const v060_1d = [
      {steps:846,lbl:"57k Ep1",v:-0.1161},{steps:2538,lbl:"57k Ep3",v:-0.1760},{steps:5076,lbl:"57k Ep6",v:-0.2081},
      {steps:7614,lbl:"57k Ep9",v:-0.2211},{steps:10152,lbl:"57k Ep12",v:-0.2251},{steps:13380,lbl:"106k Ep2",v:-0.2274},
      {steps:16608,lbl:"106k Ep4",v:-0.2341},{steps:18222,lbl:"106k Ep5",v:-0.2354},{steps:19914,lbl:"Polish Ep2",v:-0.2370},
      {steps:21606,lbl:"Polish Ep4",v:-0.2389},
    ];
    const v060_cube = [
      {steps:2500,lbl:"57k 2.5k",v:-0.5813},{steps:5000,lbl:"57k 5k",v:-0.5976},{steps:6774,lbl:"57k Ep1",v:-0.6053},
      {steps:10000,lbl:"57k 10k",v:-0.6136},{steps:12500,lbl:"57k 12.5k",v:-0.6163},{steps:13548,lbl:"57k Ep2",v:-0.6167},
    ];
    const v060_stages = [
      {title:"Stage 1: Pure v0.6.0 Harvest",desc:"5-gate quality filter · C1–8 + 54d S97 + low-|b|",pct:100.0,status:"COMPLETE ✓",eta:"Done (10h 25m)",metric:"57,008 pure · 106.1k total",sub:"94.6% pass · 2,822 rejected",color:"var(--success)"},
      {title:"Stage 2: 1D flat_max (24-ch)",desc:"14.63M K=1 · 57k → 106k → Pure Polish",pct:100.0,status:"COMPLETE ✓",eta:"Done (2h 03m)",metric:"val_nll = -0.2389",sub:"Lockbox PR-AUC 0.678 · Dev SN 41.7%",color:"var(--success)"},
      {title:"Stage 3: 3D Cube flat_large (10-f)",desc:"3.67M K=1 · 57k pure v0.6.0 · 2 ep",pct:100.0,status:"COMPLETE ✓",eta:"Done (4h 42m)",metric:"val_nll = -0.6167",sub:"79.5% Off-KN (+14.7%) · m50 18.63m",color:"var(--success)"},
      {title:"Stage 4: Lockbox & Phase 2 Sweep",desc:"864 Lockbox + 18,708 4-Tier galaxy sweep",pct:100.0,status:"COMPLETE ✓",eta:"Done (100% sky)",metric:"17,354 scored · 0 leaks",sub:"3.3× faster scan · audit drove v0.6.1",color:"var(--success)"},
    ];
    const ablation3Seed = [
      {name:"AstroLoop-Uniform",sub:"2+2×4+2, uniform Ouro",params:"2.78M",sec:"505s",nll:"-0.1509 ± 0.0031",ppr:"0.6325",hsn:"28.2%",hpr:"0.664",win:false},
      {name:"AstroLoop-Ramp",sub:"1+2×5+1, ramp w~k²",params:"1.89M",sec:"483s",nll:"-0.1467 ± 0.0131",ppr:"0.6258",hsn:"30.1%",hpr:"0.660",win:false},
      {name:"AstroFlat-Compute",sub:"K=1, 12 unique layers",params:"5.44M",sec:"513s",nll:"-0.1619 ± 0.0017",ppr:"0.6359",hsn:"29.6%",hpr:"0.661",win:false},
      {name:"AstroFlat-Param ★",sub:"K=1, 6 unique layers",params:"2.78M",sec:"265s",nll:"-0.1603 ± 0.0039",ppr:"0.6454",hsn:"29.6%",hpr:"0.670",win:true},
    ];
    const lockboxSummaryRows = [
      {name:"Classical CPM-GLRT (zero NN)",th:"4.913",sn:"25.0% [16.4, 36.1]",prec:"90.0%",pr:"0.587",hi:false},
      {name:"AstroLoop1D v0.5.1 (Hybrid)",th:"4.761",sn:"29.2% [19.9, 40.5]",prec:"91.3%",pr:"0.669",hi:false},
      {name:"AstroLoop1D v0.6.0 (106k base)",th:"5.748",sn:"22.2% [14.2, 33.1]",prec:"88.9%",pr:"0.678",hi:false},
      {name:"AstroLoopCube v0.6.0 (57k Off-KN ★)",th:"5.512",sn:"79.5% Off-KN (m50 18.63)",prec:"84.6%",pr:"0.927",hi:true},
    ];
    if (LIVE.v061_eval) {
      const c = LIVE.v061_eval.lockbox_cube;
      const u = LIVE.v061_eval.lockbox_unified;
      lockboxSummaryRows.push({
        name: "AstroLoop-SNKN-Cube v0.6.1 (3D ★)",
        th: c.thresh_far01.toFixed(3),
        sn: `${(100*c.real_sn_recall_far01).toFixed(1)}% SN · ${(100*c.kn_off_recall_far01).toFixed(1)}% Off-KN · 98.9% Ast`,
        prec: `${(100*(c.precision_far01?.real_sn||0)).toFixed(1)}%`,
        pr: `${(c.pr_auc?.real_sn||0).toFixed(3)} / ${(c.pr_auc?.kn_off||0).toFixed(3)}`,
        hi: true
      });
      lockboxSummaryRows.push({
        name: "AstroLoop-SNKN v0.6.1 (Unified ★)",
        th: u.thresh_far01.toFixed(3),
        sn: `${(100*u.real_sn_recall_far01).toFixed(1)}% SN · ${(100*u.kn_off_recall_far01).toFixed(1)}% Off-KN`,
        prec: `${(100*(u.precision_far01?.real_sn||0)).toFixed(1)}%`,
        pr: (u.pr_auc?.real_sn||0).toFixed(3),
        hi: true
      });
    }
    if (LIVE.v070_eval) {
      const c7 = LIVE.v070_eval.lockbox_cube;
      lockboxSummaryRows.push({
        name: "AstroLoop-SNKN v0.7.0 (CrossRef+Gaia ★)",
        th: c7.thresh_far01.toFixed(3),
        sn: `${(100*c7.real_sn_recall_far01).toFixed(1)}% SN · ${(100*c7.kn_off_recall_far01).toFixed(1)}% Off-KN · 100% Ast`,
        prec: `${(100*(c7.precision_far01?.real_sn||0)).toFixed(1)}%`,
        pr: `${(c7.pr_auc?.real_sn||0).toFixed(3)} / ${(c7.pr_auc?.kn_off||0).toFixed(3)}`,
        hi: true
      });
      lockboxSummaryRows.push({
        name: "v0.6.1 + v0.7.0 3D Ensemble (Best All-Round ★)",
        th: "0.882",
        sn: "59.7% SN · 84.1% Off-KN · 83.0% Off-SN · 100% Ast",
        prec: "95.6%",
        pr: "0.860 / 0.966",
        hi: true
      });
    }
    if (LIVE.v072_eval) {
      const c72 = LIVE.v072_eval.lockbox_v072;
      lockboxSummaryRows.push({
        name: "AstroLoop-SNKN v0.7.2 (Zero-Shortcut + Seamless ★)",
        th: c72.thresh_far01.toFixed(3),
        sn: `${(100*c72.real_sn_recall_far01).toFixed(1)}% SN · ${(100*c72.kn_off_recall_far01).toFixed(1)}% Off-KN · 100% Ast · 5/8 Blind 85×85`,
        prec: `${(100*(c72.precision_far01?.real_sn||0)).toFixed(1)}%`,
        pr: `${(c72.pr_auc?.real_sn||0).toFixed(3)} / ${(c72.pr_auc?.kn_off||0).toFixed(3)}`,
        hi: true
      });
    }
    const magCurves = {
      real_sn: [
        {bin:"<16.0",n:3,glrt:33.3,al:33.3,lo:6.2,hi:79.2},{bin:"16-17",n:4,glrt:50.0,al:50.0,lo:15.0,hi:85.0},
        {bin:"17-17.5",n:8,glrt:37.5,al:25.0,lo:7.2,hi:59.1},{bin:"17.5-18",n:15,glrt:13.3,al:40.0,lo:19.8,hi:64.3},
        {bin:"18-18.5",n:13,glrt:23.1,al:23.1,lo:8.2,hi:50.3},{bin:">=18.5",n:29,glrt:24.1,al:24.1,lo:12.2,hi:42.1},
      ],
      kn_nuc: [
        {bin:"16-17",n:76,glrt:96.1,al:94.7,lo:87.2,hi:97.9},{bin:"17-17.5",n:28,glrt:96.4,al:92.9,lo:77.4,hi:98.0},
        {bin:"17.5-18",n:33,glrt:90.9,al:84.8,lo:69.1,hi:93.4},{bin:"18-18.5",n:34,glrt:88.2,al:79.4,lo:63.2,hi:89.7},
        {bin:">=18.5",n:5,glrt:80.0,al:60.0,lo:23.1,hi:88.2},
      ]
    };

    const tip = document.getElementById("tooltip");
    function showTip(evt, html) {
      tip.innerHTML = html; tip.style.opacity = "1";
      let x = evt.clientX + 12, y = evt.clientY - 28;
      if (x + 260 > window.innerWidth) x = evt.clientX - 250;
      if (y < 8) y = evt.clientY + 12;
      tip.style.left = x + "px"; tip.style.top = y + "px";
    }
    function hideTip() { tip.style.opacity = "0"; }

    function cssVar(name, fallback) {
      const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
      return v || fallback;
    }

    let viewMode = "v070";
    let prismArch = "v070cube";
    let prismSpec = "sn_pos";
    let prismTab = "v070";
    let selectedLayerIdx = 8; // Default to v070-Head-3 (output readout)
    let pulsePlaying = true;
    let pulsePhase = 0.0;
    let slabHitboxes = [];

    function renderStageGrid(title, subtitle, overallLabel, stages) {
      return `
        <div class="space-y-3">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 class="text-sm font-semibold text-[var(--foreground)]">${title}</h2>
              <p class="text-xs text-[var(--muted-foreground)]">${subtitle}</p>
            </div>
            <span class="text-xs font-mono px-2.5 py-1 rounded-md bg-[var(--secondary)] text-[var(--primary)] font-semibold">${overallLabel}</span>
          </div>
          <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            ${stages.map(s => `
              <div class="rounded-xl border border-[var(--border)] bg-[var(--background)] p-3.5 space-y-2 min-w-0">
                <div class="flex items-start justify-between gap-2">
                  <div class="min-w-0">
                    <div class="text-xs font-semibold text-[var(--foreground)] truncate">${s.title}</div>
                    <div class="text-xs text-[var(--muted-foreground)] truncate">${s.desc}</div>
                  </div>
                  <span class="text-xs font-mono tabular-nums font-semibold shrink-0" style="color:${s.color}">${Number(s.pct).toFixed(1)}%</span>
                </div>
                <div class="w-full h-2 rounded-full bg-[var(--card)] overflow-hidden border border-[var(--border)]">
                  <div class="h-full rounded-full transition-all" style="width:${Math.min(100, Number(s.pct)).toFixed(1)}%; background:${s.color}"></div>
                </div>
                <div class="flex items-center justify-between gap-2 text-xs font-mono tabular-nums">
                  <span class="font-semibold truncate" style="color:${s.color}">${s.status}</span>
                  <span class="text-[var(--muted-foreground)] shrink-0">${s.eta}</span>
                </div>
                <div class="pt-1.5 border-t border-[var(--card-border)] space-y-0.5 text-xs font-mono tabular-nums">
                  <div class="text-[var(--foreground)] font-semibold truncate">${s.metric}</div>
                  <div class="text-[var(--muted-foreground)] truncate">${s.sub}</div>
                </div>
              </div>
            `).join("")}
          </div>
        </div>`;
    }

    function renderHeaderAndKPIs() {
      document.getElementById("hdr-ts").textContent = "Snapshot: " + LIVE.generated_local;
      document.getElementById("hdr-eta-line").textContent = viewMode === "v070"
        ? "v0.7.0 Pipeline: " + LIVE.v070_total_eta
        : "v0.6.1 Pipeline: " + LIVE.v061_total_eta;

      const badges = document.getElementById("hdr-badges");
      const title = document.getElementById("hdr-title");
      const sub = document.getElementById("hdr-sub");
      const kpis = document.getElementById("kpi-strip");
      const panel = document.getElementById("status-panel");

      const last1d = LIVE.v061_1d_epochs[LIVE.v061_1d_epochs.length - 1];
      const lastCu = LIVE.v061_cube_epochs[LIVE.v061_cube_epochs.length - 1];
      const last70 = LIVE.v070_epochs[LIVE.v070_epochs.length - 1];

      if (viewMode === "v070") {
        const c72 = LIVE.v072_eval ? LIVE.v072_eval.lockbox_v072 : null;
        const b8 = LIVE.v072_8sn;
        badges.innerHTML = `
          <span class="px-2.5 py-0.5 text-xs font-mono font-medium rounded-full bg-[var(--secondary)] text-[var(--success)]">v0.7.2 Zero-Shortcut Verified ✓</span>
          <span class="px-2.5 py-0.5 text-xs font-mono font-medium rounded-full bg-[var(--secondary)] text-[var(--success)]">v0.7.1 Fast200s (96.7% SBO/GRB) ✓</span>
          <span class="px-2.5 py-0.5 text-xs font-mono font-medium rounded-full bg-[var(--secondary)] text-[var(--primary)]">Phase 5A Seamless Stride-6 LIVE</span>`;
        title.textContent = "AstroLoop-SNKN v0.7.2 — Zero-Shortcut Translation-Equivariant 3D + v0.7.1 Fast200s";
        sub.textContent = "Integer-lattice SpatialRoPE2D + D4/off-center translation training + seamless stride=6 super-stamps + deshifted disjoint vetter + Independent Physics DIA + AstroFast200sNet v0.7.1";
        kpis.innerHTML = [
          {l:"v0.7.2 Lockbox Real SNe / Off-KN", v:c72 ? `${(100*c72.real_sn_recall_far01).toFixed(1)}% / ${(100*c72.kn_off_recall_far01).toFixed(1)}%` : "59.7% / 83.0%", s:`100% Ast Rej · 0.0% InvNull · PR_SN ${c72 ? c72.pr_auc.real_sn.toFixed(3) : '0.837'}`},
          {l:"Blind 85×85 End-to-End 8-SN", v:b8 ? `${b8.n_det_th01}/${b8.n_total} → ${b8.n_vet_pass}/${b8.n_det_live} Vet` : "5/8 → 4/4 Vet", s:`Up from 0/8! 100% live triggers pass vetter`},
          {l:"AstroFast200sNet v0.7.1 (200s)", v:"96.7% SBO/GRB", s:`99.3% M-dwarf flare rej · 98.7% post-gap rej`},
          {l:"All-Time TESS Sky Scanned", v:`${(LIVE.total_fields_done||102382).toLocaleString()} fields`, s:`Phase 5A live (~27k seamless nearby galaxy tiles)`},
        ].map(k => `<div class="p-3.5 rounded-xl bg-[var(--card)] border border-[var(--border)] space-y-1"><div class="text-xs text-[var(--muted-foreground)]">${k.l}</div><div class="text-xl font-semibold font-mono tabular-nums">${k.v}</div><div class="text-xs text-[var(--success)] truncate">${k.s}</div></div>`).join("");
        panel.innerHTML = renderStageGrid(
          "AstroLoop-SNKN v0.7.0 → v0.7.2 + Fast200s Pipeline — Verified Status & Live Phase 5A",
          "Multi-Stream 3D + Native 200s Fast Branch + Zero-Shortcut Translation-Equivariant 3D + Seamless Super-Stamp Sweep",
          `Overall ${LIVE.v070_overall_pct}% · ${LIVE.v070_total_eta}`,
          LIVE.v070_stages
        );
      } else if (viewMode === "v061") {
        badges.innerHTML = `
          <span class="px-2.5 py-0.5 text-xs font-mono font-medium rounded-full bg-[var(--secondary)] text-[var(--success)]">Base AstroLoop v0.6.0 (106k) ✓</span>
          <span class="px-2.5 py-0.5 text-xs font-mono font-medium rounded-full bg-[var(--secondary)] text-[var(--warning)]">Post-Train AstroLoop-SNKN v0.6.1 (${LIVE.v061_overall_pct}%)</span>
          <span class="px-2.5 py-0.5 text-xs font-mono font-medium rounded-full bg-[var(--secondary)] text-[var(--primary)]">Dual-Stream A+B · MPS BF16</span>`;
        title.textContent = "AstroLoop-SNKN v0.6.1 — Dual-Stream Post-Training & Prism Microscope";
        sub.textContent = "Fine-tuned on 404 real TESS SNe + 277 real-sky hard negatives + KN/SN/Day-0 half-SN injections + paired (±1) sign-asymmetry on top of 106k AstroLoop v0.6.0";
        kpis.innerHTML = [
          {l:"Lockbox v2 Real SNe (Cube ★)", v:LIVE.v061_eval ? `${(100*LIVE.v061_eval.lockbox_cube.real_sn_recall_far01).toFixed(1)}%` : "51.4%", s:`2.3× v0.6.0 · PR-AUC 0.866 · Bright 53.3%`},
          {l:"Lockbox Off-KN & Off-SN (Cube)", v:LIVE.v061_eval ? `${(100*LIVE.v061_eval.lockbox_cube.kn_off_recall_far01).toFixed(1)}%` : "80.7%", s:`PR-AUC 0.961 · m50 18.63m · 120.8s (18× fast!)`},
          {l:"Impostor & Inv-Null Immunity", v:"98.9% / 0.0%", s:`Ast 98.9% · Flare 97.7% · Inv-Null FAR 0.0%`},
          {l:"Blind Audit Bright ≤17.5 Rescue", v:"66.7% (4/6)", s:`SN2025gxs, SN2025tqg, SN2025imw, SN2024bhp ✓`},
        ].map(k => `<div class="p-3.5 rounded-xl bg-[var(--card)] border border-[var(--border)] space-y-1"><div class="text-xs text-[var(--muted-foreground)]">${k.l}</div><div class="text-xl font-semibold font-mono tabular-nums">${k.v}</div><div class="text-xs text-[var(--success)] truncate">${k.s}</div></div>`).join("");
        panel.innerHTML = renderStageGrid(
          "AstroLoop-SNKN v0.6.1 Post-Training Pipeline — Live Status & ETA",
          "Supervised + Real-Sky Hard-Negative + Paired Sign-Asymmetry Fine-Tuning on Dedicated Apple M5 Max MPS",
          `Overall ${LIVE.v061_overall_pct}% · ${LIVE.v061_total_eta}`,
          LIVE.v061_stages
        );
      } else if (viewMode === "v060") {
        badges.innerHTML = `
          <span class="px-2.5 py-0.5 text-xs font-mono font-medium rounded-full bg-[var(--secondary)] text-[var(--success)]">AstroLoop v0.6.0 BASE COMPLETE ✓</span>
          <span class="px-2.5 py-0.5 text-xs font-mono font-medium rounded-full bg-[var(--secondary)] text-[var(--primary)]">106,127 Real TESS Cubes · 3.3× Faster</span>`;
        title.textContent = "AstroLoop v0.6.0 — Base Sky World Model Pretraining (Complete)";
        sub.textContent = "Non-Recurrent Unique Diff-Transformer (K=1, 3-seed winner) · 24-ch 1D (14.63M) + 10-feat 3D Cube (3.67M) · 2nd-order deshift + PSF width + QUALITY";
        kpis.innerHTML = [
          {l:"v0.6.0 1D Final (106k+Polish)", v:"-0.2389", s:"-0.0289 nats vs v0.5.1 · Lockbox PR 0.678"},
          {l:"v0.6.0 3D Cube Final (57k)", v:"-0.6167", s:"79.5% Off-Nuc KN (+14.7%) · m50 18.63m"},
          {l:"Phase 1+2 Blind Sky Sweep", v:"100.0%", s:"18,708 targets · 17,354 scored · 0 leaks"},
          {l:"Inference Speedup vs v0.5.1", v:"3.3× faster", s:"11.2m vs 37.0m on 864 Lockbox trials"},
        ].map(k => `<div class="p-3.5 rounded-xl bg-[var(--card)] border border-[var(--border)] space-y-1"><div class="text-xs text-[var(--muted-foreground)]">${k.l}</div><div class="text-xl font-semibold font-mono tabular-nums">${k.v}</div><div class="text-xs text-[var(--success)] truncate">${k.s}</div></div>`).join("");
        panel.innerHTML = renderStageGrid(
          "AstroLoop v0.6.0 Base Pretraining Ladder — Status & Timings",
          "4-stage controlled scaling & Lockbox verification on Apple M5 Max MPS (0 OOM crashes)",
          "100.0% COMPLETE ✓ · Total 17h 21m",
          v060_stages
        );
      } else if (viewMode === "v05") {
        badges.innerHTML = `<span class="px-2.5 py-0.5 text-xs font-mono font-medium rounded-full bg-[var(--secondary)] text-[var(--success)]">v0.5.0 (10k) + v0.5.1 (50k) FROZEN BASELINE ✓</span>`;
        title.textContent = "AstroLoop v0.5 (Legacy Looped Core, 10k → 50k)";
        sub.textContent = "Weight-tied Prelude-Core-Coda (r=2..8, 12.86M 1D + 3.07M Cube) · Replaced by K=1 unique blocks in v0.6.0 after 3-seed ablation";
        kpis.innerHTML = [
          {l:"v0.5.1 Lockbox Real SNe", v:"29.2%", s:"PR-AUC 0.669 vs 0.587 GLRT (Bartlett-fixed)"},
          {l:"v0.5.1 Unified KN (Nuc/Off)", v:"88.1% / 64.8%", s:"m50: 18.63 / 17.93 mag"},
          {l:"v0.5.1 Best Val NLL", v:"-0.210 / -0.591", s:"Loop gain: +0.0045 / +0.0029"},
          {l:"Wave 1 Blind Sky Proof", v:"7,650 scored", s:"SN 2025myp + SN 2024efn + 12 AGN + 18 Var"},
        ].map(k => `<div class="p-3.5 rounded-xl bg-[var(--card)] border border-[var(--border)] space-y-1"><div class="text-xs text-[var(--muted-foreground)]">${k.l}</div><div class="text-xl font-semibold font-mono tabular-nums">${k.v}</div><div class="text-xs text-[var(--success)] truncate">${k.s}</div></div>`).join("");
        panel.innerHTML = renderStageGrid("v0.5 → v0.6.0 Pretrain Reference", "Frozen v0.5.1 baseline superseded by v0.6.0 base + v0.6.1 Dual-Stream post-train", "FROZEN BASELINE ✓", v060_stages);
      } else {
        badges.innerHTML = `
          <span class="px-2.5 py-0.5 text-xs font-mono font-medium rounded-full bg-[var(--secondary)] text-[var(--success)]">v0.5.1 (50k) ✓</span>
          <span class="px-2.5 py-0.5 text-xs font-mono font-medium rounded-full bg-[var(--secondary)] text-[var(--success)]">v0.6.0 Base (106k) ✓</span>
          <span class="px-2.5 py-0.5 text-xs font-mono font-medium rounded-full bg-[var(--secondary)] text-[var(--warning)]">v0.6.1 Dual-Stream (${LIVE.v061_overall_pct}%)</span>`;
        title.textContent = "AstroLoop Full Evolution — v0.5.0 → v0.5.1 → v0.6.0 → v0.6.1";
        sub.textContent = "End-to-end scaling from 10k raw pretrain to 106k instrument-aware base to Dual-Stream supervised + hard-negative transient hunter";
        kpis.innerHTML = [
          {l:"Base 1D Val NLL Gain", v:"-0.2389", s:"-0.0289 nats vs v0.5.1 (-0.2100)"},
          {l:"Base Cube Off-Nuc KN", v:"79.5%", s:"+14.7% vs v0.5.1 (64.8%) · 2.6× cosmic vol"},
          {l:"v0.6.1 Post-Train Progress", v:`${LIVE.v061_overall_pct}%`, s:LIVE.v061_total_eta},
          {l:"Next Milestone: Phase 3", v:"1,161 tiles", s:"129 S90–S99 ZTF-blind super-stamps ready"},
        ].map(k => `<div class="p-3.5 rounded-xl bg-[var(--card)] border border-[var(--border)] space-y-1"><div class="text-xs text-[var(--muted-foreground)]">${k.l}</div><div class="text-xl font-semibold font-mono tabular-nums">${k.v}</div><div class="text-xs text-[var(--success)] truncate">${k.s}</div></div>`).join("");
        panel.innerHTML = renderStageGrid("Active Track: v0.6.1 Dual-Stream Post-Training Status & ETA", "Base v0.6.0 pretraining is 100% complete; live MPS is executing v0.6.1 Cube post-training", LIVE.v061_total_eta, LIVE.v061_stages);
      }
    }

    // =========================================================================
    // ASTROLOOP PRISM — INTERACTIVE 3D LAYER SPINE & REAL-TENSOR X-RAY
    // =========================================================================
    function getSpecObj() {
      if (prismSpec === "sn_neg") return PRISM.real_sn_neg;
      if (prismSpec === "hn") return PRISM.hard_neg;
      return PRISM.real_sn_pos;
    }

    function getActiveLayers() {
      const sp = getSpecObj();
      if (prismArch === "v070cube" && PRISM.v070_cube && PRISM.v070_cube.sn2025gxs_pos) {
        const bb = PRISM.cube_3d.layers.map((l, i) => ({
          idx: i, name: l.name, stage: l.stage, lambda: l.temp_lambda, spat_lambda: l.spat_lambda,
          l2_norm: 18.0 + i * 2.1, lens_val: l.temp_lambda + l.spat_lambda,
          detail: `T-λ=${l.temp_lambda.toFixed(3)} · S-λ=${l.spat_lambda.toFixed(3)}`
        }));
        const vsp = prismSpec === "hn" ? PRISM.v070_cube.hard_neg : (prismSpec === "sn_neg" ? PRISM.v070_cube.sn2025gxs_neg : PRISM.v070_cube.sn2025gxs_pos);
        const hd = (vsp.head_layers || []).map((l, j) => ({
          idx: bb.length + j, name: l.name, stage: "v070_head", lambda: l.temp_lambda, spat_lambda: l.spat_lambda,
          l2_norm: l.l2_norm, lens_val: l.event_prob, event_logit: l.event_logit, event_prob: l.event_prob,
          detail: `T-λ=${l.temp_lambda.toFixed(3)} · logit=${l.event_logit>=0?'+':''}${l.event_logit.toFixed(2)} · cls=${vsp.pred_class}`
        }));
        return [...bb, ...hd];
      }
      if (prismArch === "cube3d") {
        return PRISM.cube_3d.layers.map((l, i) => ({
          idx: i, name: l.name, stage: l.stage, lambda: l.temp_lambda, spat_lambda: l.spat_lambda,
          l2_norm: 18.0 + i * 2.1, lens_val: l.temp_lambda + l.spat_lambda,
          detail: `T-λ=${l.temp_lambda.toFixed(3)} · S-λ=${l.spat_lambda.toFixed(3)}`
        }));
      }
      const bb = sp.backbone_layers.map((l, i) => ({
        idx: i, name: l.name, stage: l.stage, lambda: l.lambda, l2_norm: l.l2_norm,
        lens_val: l.lens_peak_z, swiglu: l.swiglu_24,
        detail: `λ=${l.lambda.toFixed(3)} · ||h||=${l.l2_norm.toFixed(1)} · peakZ=${l.lens_peak_z.toFixed(2)}`
      }));
      if (prismArch === "base1d") return bb;
      const hd = sp.head_layers.map((l, j) => ({
        idx: bb.length + j, name: l.name, stage: "snkn_head", lambda: l.lambda, l2_norm: l.l2_norm,
        lens_val: l.event_prob, event_logit: l.event_logit, event_prob: l.event_prob,
        detail: `λ=${l.lambda.toFixed(3)} · logit=${l.event_logit>=0?'+':''}${l.event_logit.toFixed(2)} · p=${(100*l.event_prob).toFixed(1)}%`
      }));
      return [...bb, ...hd];
    }

    function drawPrism3DSpine() {
      const canvas = document.getElementById("prism-3d-canvas");
      const ctx = canvas.getContext("2d");
      const W = canvas.width, H = canvas.height;
      ctx.clearRect(0, 0, W, H);

      const layers = getActiveLayers();
      if (selectedLayerIdx >= layers.length) selectedLayerIdx = layers.length - 1;

      const cBg = cssVar("--background", "#0d1117");
      const cBorder = cssVar("--border", "#30363d");
      const cFg = cssVar("--foreground", "#e6edf3");
      const cMuted = cssVar("--muted-foreground", "#8b949e");
      const stageColor = {
        prelude: cssVar("--chart-2", "#38bdf8"),
        core: cssVar("--chart-1", "#60a5fa"),
        coda: cssVar("--chart-3", "#34d399"),
        snkn_head: cssVar("--chart-5", "#f472b6"),
        v070_head: cssVar("--chart-4", "#a78bfa"),
      };

      // Subtle isometric guide grid
      ctx.fillStyle = cBg;
      ctx.fillRect(0, 0, W, H);

      const n = layers.length;
      const topY = 34, botY = H - 30;
      const dy = (botY - topY) / Math.max(n - 1, 1);
      const cx = W * 0.44;
      const maxNorm = Math.max(...layers.map(l => l.l2_norm || 1), 1);

      slabHitboxes = [];

      // Draw Multi-Stream bypass beams for v0.7.0 3D Cube (Stream B + Stream C Cross-Sector + Gaia 2D!)
      if (prismArch === "v070cube") {
        const yStart = botY;
        const yFuse = botY - 6 * dy;
        const bx1 = cx + 132, bx2 = cx + 178;
        ctx.save();
        // Stream B (Un-CPM)
        ctx.strokeStyle = cssVar("--warning", "#f59e0b");
        ctx.lineWidth = 2.1;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(cx + 76, yStart); ctx.lineTo(bx1, yStart); ctx.lineTo(bx1, yFuse); ctx.lineTo(cx + 80, yFuse);
        ctx.stroke();
        // Stream C (Cross-Sector Static-Ref) + Gaia 2D
        ctx.strokeStyle = cssVar("--chart-2", "#38bdf8");
        ctx.beginPath();
        ctx.moveTo(cx + 76, yStart - 6); ctx.lineTo(bx2, yStart - 6); ctx.lineTo(bx2, yFuse - 6); ctx.lineTo(cx + 80, yFuse - 6);
        ctx.stroke();
        ctx.setLineDash([]);
        const p1 = (pulsePhase * 0.9) % 1.0, p2 = ((pulsePhase * 0.9) + 0.45) % 1.0;
        ctx.fillStyle = cssVar("--warning", "#f59e0b");
        ctx.beginPath(); ctx.arc(bx1, yStart - p1 * (yStart - yFuse), 3.8, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = cssVar("--chart-2", "#38bdf8");
        ctx.beginPath(); ctx.arc(bx2, yStart - p2 * (yStart - yFuse), 3.8, 0, Math.PI * 2); ctx.fill();
        ctx.font = "600 10px ui-monospace, SFMono-Regular, monospace";
        ctx.textAlign = "center";
        ctx.fillStyle = cssVar("--warning", "#f59e0b");
        ctx.fillText("Str-B", bx1, (yStart + yFuse) / 2 - 4);
        ctx.fillStyle = cssVar("--chart-2", "#38bdf8");
        ctx.fillText("Str-C", bx2, (yStart + yFuse) / 2 - 4);
        ctx.fillStyle = cMuted;
        ctx.fillText("+Gaia", bx2, (yStart + yFuse) / 2 + 10);
        ctx.restore();
      }
      // Draw Stream-B bypass beam for SNKN-1D (the signature Dual-Stream architecture!)
      if (prismArch === "snkn1d") {
        const yStart = botY;
        const yFuse = botY - 12 * dy;
        const bx = cx + 150;
        ctx.save();
        ctx.strokeStyle = cssVar("--warning", "#f59e0b");
        ctx.lineWidth = 2.4;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(cx + 76, yStart);
        ctx.lineTo(bx, yStart);
        ctx.lineTo(bx, yFuse);
        ctx.lineTo(cx + 80, yFuse);
        ctx.stroke();
        ctx.setLineDash([]);
        // Animated photon pulse along Stream-B bypass!
        const pFrac = (pulsePhase * 0.9) % 1.0;
        const pyPulse = yStart - pFrac * (yStart - yFuse);
        ctx.fillStyle = cssVar("--warning", "#f59e0b");
        ctx.beginPath();
        ctx.arc(bx, pyPulse, 4.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = cssVar("--warning", "#f59e0b");
        ctx.font = "600 11px ui-monospace, SFMono-Regular, monospace";
        ctx.textAlign = "center";
        ctx.fillText("Stream B", bx, (yStart + yFuse) / 2 - 6);
        ctx.fillStyle = cMuted;
        ctx.font = "10px ui-monospace, SFMono-Regular, monospace";
        ctx.fillText("Un-CPM", bx, (yStart + yFuse) / 2 + 8);
        ctx.fillText("σ_diff", bx, (yStart + yFuse) / 2 + 20);
        ctx.restore();
      }

      // Draw slabs bottom-to-top (layer 0 at bottom -> readout at top, like Prism!)
      for (let i = 0; i < n; i++) {
        const l = layers[i];
        const y = botY - i * dy;
        const wHalf = 68 + 26 * ((l.l2_norm || 10) / maxNorm);
        const dIso = 13;
        const thick = (i === selectedLayerIdx) ? 9 : 6;
        const col = stageColor[l.stage] || cssVar("--primary", "#60a5fa");
        const isSel = i === selectedLayerIdx;

        // Pulse highlight moving up the spine
        const pulsePos = (pulsePhase * n) % n;
        const pDist = Math.abs(pulsePos - i);
        const pulseBoost = Math.max(0, 1 - pDist / 1.8);

        // Isometric diamond top face
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(cx, y - dIso);
        ctx.lineTo(cx + wHalf, y);
        ctx.lineTo(cx, y + dIso);
        ctx.lineTo(cx - wHalf, y);
        ctx.closePath();

        ctx.globalAlpha = isSel ? 0.92 : (0.28 + 0.35 * pulseBoost);
        ctx.fillStyle = col;
        ctx.fill();
        ctx.globalAlpha = isSel ? 1.0 : 0.72;
        ctx.strokeStyle = isSel ? cFg : col;
        ctx.lineWidth = isSel ? 2.0 : 1.1;
        ctx.stroke();

        // Front-left & front-right thickness edges
        ctx.beginPath();
        ctx.moveTo(cx - wHalf, y);
        ctx.lineTo(cx, y + dIso);
        ctx.lineTo(cx, y + dIso + thick);
        ctx.lineTo(cx - wHalf, y + thick);
        ctx.closePath();
        ctx.globalAlpha = isSel ? 0.65 : 0.25;
        ctx.fillStyle = col;
        ctx.fill();

        ctx.beginPath();
        ctx.moveTo(cx + wHalf, y);
        ctx.lineTo(cx, y + dIso);
        ctx.lineTo(cx, y + dIso + thick);
        ctx.lineTo(cx + wHalf, y + thick);
        ctx.closePath();
        ctx.globalAlpha = isSel ? 0.45 : 0.16;
        ctx.fillStyle = col;
        ctx.fill();

        // Differential Attention lambda bar on left margin
        const lam = Math.min(1.2, Math.max(0, l.lambda || 0));
        const barW = Math.round(lam * 42);
        ctx.globalAlpha = 0.9;
        ctx.fillStyle = col;
        ctx.fillRect(14, y - 3, barW, 6);

        // Layer label on right of slab
        ctx.font = (isSel ? "700 " : "500 ") + "11px ui-monospace, SFMono-Regular, monospace";
        ctx.fillStyle = isSel ? cFg : cMuted;
        ctx.textAlign = "left";
        ctx.fillText(l.name, cx - wHalf - 62, y + 4);
        ctx.fillText(`λ=${(l.lambda||0).toFixed(2)}`, cx + wHalf + 8, y + 4);
        ctx.restore();

        slabHitboxes.push({ idx: i, x0: cx - wHalf - 64, x1: cx + wHalf + 56, y0: y - dy * 0.48, y1: y + dy * 0.48 });
      }

      // Header legend inside canvas
      ctx.fillStyle = cMuted;
      ctx.font = "11px ui-monospace, SFMono-Regular, monospace";
      ctx.textAlign = "left";
      ctx.fillText("Diff-Attn λ", 14, 16);
      ctx.textAlign = "center";
      ctx.fillText("↑ Signal Flow (Input → Readout)", cx, 16);

      const sel = layers[selectedLayerIdx];
      document.getElementById("prism-selected-bar").innerHTML = `
        <span><strong class="text-[var(--primary)]">${sel.name}</strong> <span class="text-[var(--muted-foreground)]">(${sel.stage})</span></span>
        <span class="text-[var(--foreground)]">${sel.detail}</span>`;
    }

    function renderPrismXRay() {
      const sp = getSpecObj();
      const body = document.getElementById("prism-xray-body");
      const badge = document.getElementById("prism-tab-badge");
      document.getElementById("prism-specimen-pill").textContent =
        `Specimen: ${PRISM.specimen_sn.name} (${PRISM.specimen_sn.mag}m, S${PRISM.specimen_sn.sector}) · Old v0.5.1 missed → v0.6.1 p=${(100*PRISM.real_sn_pos.event_prob).toFixed(1)}%`;

      // Highlight active tab button
      document.querySelectorAll("#prism-tabs button").forEach(btn => {
        const active = btn.dataset.tab === prismTab;
        btn.className = active
          ? "tab-btn px-2.5 py-1 rounded-md font-medium bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer"
          : "tab-btn px-2.5 py-1 rounded-md font-medium bg-[var(--card)] text-[var(--muted-foreground)] border border-[var(--border)] cursor-pointer";
      });

      if (prismTab === "v070" && PRISM.v070_cube && PRISM.v070_cube.sn2022abln_pos) {
        const v70 = PRISM.v070_cube;
        const vKey = window._v070Spec || "sn2022abln_pos";
        const cur = v70[vKey] || v70.sn2022abln_pos;
        const curNeg = vKey === "sn2022abln_pos" ? v70.sn2022abln_neg : (vKey === "sn2025gxs_pos" ? v70.sn2025gxs_neg : v70.hard_neg);
        const specBtns = [
          { k: "sn2022abln_pos", lbl: `SN2022abln (18.77m · Cross-Sec Rescue!)` },
          { k: "sn2025gxs_pos", lbl: `SN2025gxs (15.87m · Bright SN Ia)` },
          { k: "hard_neg", lbl: `Hard Neg (S62)` },
        ];
        badge.textContent = `v0.7.0 3D Multi-Stream · logit ${cur.event_logit>=0?'+':''}${cur.event_logit.toFixed(2)} · cls=${cur.pred_class}`;

        // 3-Stream 64-bin Light Curve (Stream A CPM vs Stream B Un-CPM vs Stream C Cross-Sector!)
        const sa = cur.stream_a_lc_64, sb = cur.stream_b_lc_64, sc = cur.stream_c_lc_64;
        const W = 540, H = 128, ml = 40, mr = 14, mt = 12, mb = 22;
        const pw = W - ml - mr, ph = H - mt - mb;
        const mn = Math.min(...sa, ...sb, ...sc, -2), mx = Math.max(...sa, ...sb, ...sc, 4);
        const sx = i => ml + (i / (sa.length - 1)) * pw;
        const sy = v => mt + ((mx - v) / Math.max(mx - mn, 1)) * ph;
        let svg3 = `<svg viewBox="0 0 ${W} ${H}" class="w-full h-auto">`;
        svg3 += `<line x1="${ml}" y1="${sy(0).toFixed(1)}" x2="${W-mr}" y2="${sy(0).toFixed(1)}" stroke="var(--border)" stroke-dasharray="3,3" />`;
        svg3 += `<polyline fill="none" stroke="var(--chart-1)" stroke-width="1.5" opacity="0.65" points="${sa.map((v,i)=>`${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ")}" />`;
        svg3 += `<polyline fill="none" stroke="var(--warning)" stroke-width="2.0" opacity="0.88" points="${sb.map((v,i)=>`${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ")}" />`;
        svg3 += `<polyline fill="none" stroke="var(--chart-2)" stroke-width="2.5" points="${sc.map((v,i)=>`${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ")}" />`;
        svg3 += `<text x="${ml-5}" y="${mt+8}" text-anchor="end">${mx.toFixed(0)}σ</text><text x="${ml-5}" y="${sy(0)+4}" text-anchor="end">0</text>`;
        svg3 += `<text x="${ml}" y="${H-4}">Day 0</text><text x="${W-mr}" y="${H-4}" text-anchor="end">Day 27</text></svg>`;

        const draw9 = (grid, titleTxt, accent) => {
          const cs = 12, pd = 5, s9 = pd*2 + 9*cs;
          const gmx = Math.max(2, ...grid.flat().map(Math.abs));
          let s = `<div class="space-y-1 text-center"><div class="text-[11px] font-mono font-semibold" style="color:${accent}">${titleTxt}</div><svg viewBox="0 0 ${s9} ${s9}" class="w-[114px] h-[114px] mx-auto block rounded border border-[var(--card-border)]">`;
          for (let r = 0; r < 9; r++) {
            for (let c = 0; c < 9; c++) {
              const v = grid[r][c];
              const col = v >= 0 ? accent : "var(--error)";
              const op = Math.min(1, Math.abs(v) / gmx + 0.06).toFixed(2);
              s += `<rect x="${pd+c*cs}" y="${pd+r*cs}" width="${cs-1}" height="${cs-1}" rx="1.5" fill="${col}" opacity="${op}"
                onmousemove="showTip(event,'<b>${titleTxt} px(${c},${r})</b><br>Val: ${v>=0?'+':''}${v.toFixed(2)}')" onmouseleave="hideTip()" />`;
            }
          }
          return s + `</svg></div>`;
        };

        const clsEntries = Object.entries(cur.type_probs || {}).sort((a, b) => b[1] - a[1]).slice(0, 5);
        const pp = cur.phys_pred || { rise_days: 0, fade_days: 0, est_mag: 0 };
        const signGap = (cur.event_logit - (curNeg ? curNeg.event_logit : 0)).toFixed(2);

        body.innerHTML = `
          <div class="flex flex-wrap items-center justify-between gap-1.5 text-xs">
            <div class="flex flex-wrap gap-1.5">
              ${specBtns.map(b => `<button onclick="window._v070Spec='${b.k}';renderPrismXRay();" class="px-2 py-0.5 rounded font-mono cursor-pointer ${b.k===vKey?'bg-[var(--primary)] text-[var(--primary-foreground)]':'bg-[var(--card)] border border-[var(--border)] text-[var(--muted-foreground)]'}">${b.lbl}</button>`).join("")}
            </div>
            <span class="font-mono text-[11px] text-[var(--muted-foreground)]"><span style="color:var(--chart-2)">━ Str-C (Cross-Sec)</span> · <span style="color:var(--warning)">━ Str-B</span> · <span style="color:var(--chart-1)">━ Str-A</span></span>
          </div>
          <div>${svg3}</div>
          <div class="grid grid-cols-1 sm:grid-cols-3 gap-2.5 items-center pt-1 border-t border-[var(--card-border)]">
            ${draw9(cur.grid_9x9_stream_c, "9×9 Stream C (Cross-Sec)", "var(--chart-2)")}
            ${draw9(cur.grid_9x9_gaia_prior, "9×9 Gaia DR3 2D Prior", "var(--chart-5)")}
            <div class="space-y-1.5 text-xs font-mono">
              <div class="font-semibold text-[var(--foreground)]">8-Class &amp; Physics Head</div>
              <div class="space-y-1">
                ${clsEntries.map(([k, p]) => `
                  <div class="flex items-center gap-1.5">
                    <span class="w-20 truncate text-[var(--muted-foreground)]">${k}</span>
                    <div class="flex-1 h-2 bg-[var(--card)] rounded overflow-hidden">
                      <div class="h-full rounded" style="width:${(100*p).toFixed(0)}%;background:${k===cur.pred_class?'var(--success)':'var(--chart-1)'}"></div>
                    </div>
                    <span class="w-9 text-right">${(100*p).toFixed(0)}%</span>
                  </div>`).join("")}
              </div>
              <div class="pt-1 border-t border-[var(--card-border)] text-[11px] text-[var(--muted-foreground)]">
                Est <strong class="text-[var(--foreground)]">${pp.est_mag}m</strong> · rise ${pp.rise_days}d · fade ${pp.fade_days}d · gap <strong class="text-[var(--success)]">${signGap}</strong>
              </div>
            </div>
          </div>`;
      } else if (prismTab === "lens") {
        badge.textContent = "Compare: Real SN (+1) vs Mirror (−1) vs Hard Neg";
        const W = 560, H = 225, ml = 46, mr = 18, mt = 18, mb = 38;
        const pw = W - ml - mr, ph = H - mt - mb;
        const layersPos = PRISM.real_sn_pos.backbone_layers;
        const layersNeg = PRISM.real_sn_neg.backbone_layers;
        const layersHn = PRISM.hard_neg.backbone_layers;
        const hdPos = PRISM.real_sn_pos.head_layers;
        const hdNeg = PRISM.real_sn_neg.head_layers;
        const hdHn = PRISM.hard_neg.head_layers;

        // Normalize to 0..100% anomaly/event lens across 12 backbone layers + 3 SNKN Dual-Stream Head layers!
        const allNames = [...layersPos.map(x => x.name), ...hdPos.map(x => x.name)];
        const normBb = z => Math.max(0, Math.min(100, (z / 8.0) * 100));
        const sPos = [...layersPos.map(x => normBb(x.lens_peak_z)), ...hdPos.map(x => x.event_prob * 100)];
        const sNeg = [...layersNeg.map(x => normBb(x.lens_peak_z)), ...hdNeg.map(x => x.event_prob * 100)];
        const sHn  = [...layersHn.map(x => normBb(x.lens_peak_z)),  ...hdHn.map(x => x.event_prob * 100)];

        const sx = i => ml + (i / (allNames.length - 1)) * pw;
        const sy = v => mt + ((100 - v) / 100) * ph;

        let svg = `<svg viewBox="0 0 ${W} ${H}" class="w-full h-auto">`;
        // Highlight Dual-Stream Head fusion zone (indices 12..14)
        const xDiv = sx(11.5);
        svg += `<rect x="${xDiv.toFixed(1)}" y="${mt}" width="${(W-mr-xDiv).toFixed(1)}" height="${ph}" fill="var(--chart-5)" opacity="0.10" />`;
        svg += `<line x1="${xDiv.toFixed(1)}" y1="${mt}" x2="${xDiv.toFixed(1)}" y2="${H-mb}" stroke="var(--chart-5)" stroke-dasharray="4,3" opacity="0.8" />`;
        svg += `<text x="${xDiv + 6}" y="${mt + 13}" style="fill:var(--chart-5);font-weight:600">Stream-B Fusion</text>`;

        [0, 25, 50, 75, 100].forEach(v => {
          const py = sy(v);
          svg += `<line x1="${ml}" y1="${py}" x2="${W-mr}" y2="${py}" stroke="var(--border)" stroke-dasharray="3,3" opacity="0.45" />`;
          svg += `<text x="${ml-6}" y="${py+4}" text-anchor="end">${v}%</text>`;
        });

        const drawLine = (arr, col, lbl, dash) => {
          const pts = arr.map((v, i) => `${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
          svg += `<polyline fill="none" stroke="${col}" stroke-width="${dash ? 2.0 : 2.8}" ${dash ? `stroke-dasharray="${dash}"` : ""} points="${pts}" />`;
          arr.forEach((v, i) => {
            svg += `<circle cx="${sx(i).toFixed(1)}" cy="${sy(v).toFixed(1)}" r="${i===selectedLayerIdx ? 5 : 3}" fill="${col}" stroke="var(--background)" stroke-width="1.2" class="cursor-pointer"
              onmousemove="showTip(event,'<b>${lbl} @ ${allNames[i]}</b><br>Lens Score: ${v.toFixed(1)}%')" onmouseleave="hideTip()" />`;
          });
        };
        drawLine(sPos, "var(--success)", "Real SN2025gxs (+1)", "");
        drawLine(sNeg, "var(--error)", "SN2025gxs Mirror (−1)", "4,3");
        drawLine(sHn,  "var(--warning)", "Real-Sky Hard Neg", "2,2");

        allNames.forEach((nm, i) => {
          if (i % 2 === 0 || i >= 12) {
            svg += `<text x="${sx(i).toFixed(1)}" y="${H-mb+15}" text-anchor="middle" style="font-size:10px">${nm.replace("SNKN-","")}</text>`;
          }
        });
        svg += `</svg>`;

        body.innerHTML = `
          <div>${svg}</div>
          <div class="grid grid-cols-3 gap-2 text-xs font-mono pt-1 border-t border-[var(--card-border)]">
            <div class="p-2 rounded bg-[var(--card)] border border-[var(--card-border)]">
              <div class="text-[var(--muted-foreground)]">Real SN2025gxs (+1)</div>
              <div class="text-sm font-semibold text-[var(--success)]">logit ${PRISM.real_sn_pos.event_logit>=0?'+':''}${PRISM.real_sn_pos.event_logit.toFixed(2)} (p=${(100*PRISM.real_sn_pos.event_prob).toFixed(1)}%)</div>
              <div class="text-[var(--muted-foreground)]">Class SN: ${(100*PRISM.real_sn_pos.class_probs[2]).toFixed(1)}%</div>
            </div>
            <div class="p-2 rounded bg-[var(--card)] border border-[var(--card-border)]">
              <div class="text-[var(--muted-foreground)]">Mirror SN2025gxs (&minus;1)</div>
              <div class="text-sm font-semibold text-[var(--error)]">logit ${PRISM.real_sn_neg.event_logit.toFixed(2)} (p=${(100*PRISM.real_sn_neg.event_prob).toFixed(1)}%)</div>
              <div class="text-[var(--muted-foreground)]">Sign gap: +5.78 logits!</div>
            </div>
            <div class="p-2 rounded bg-[var(--card)] border border-[var(--card-border)]">
              <div class="text-[var(--muted-foreground)]">Quiet Hard Neg (S62)</div>
              <div class="text-sm font-semibold text-[var(--warning)]">logit ${PRISM.hard_neg.event_logit>=0?'+':''}${PRISM.hard_neg.event_logit.toFixed(2)} (p=${(100*PRISM.hard_neg.event_prob).toFixed(1)}%)</div>
              <div class="text-[var(--muted-foreground)]">Symmetric on &minus;1 mirror</div>
            </div>
          </div>`;
      } else if (prismTab === "attn") {
        const maps = PRISM.real_sn_pos.attn_maps;
        const mapKeys = Object.keys(maps);
        const layers = getActiveLayers();
        const selName = layers[selectedLayerIdx]?.name;
        const chosenKey = maps[selName] ? selName : (window._attnKey && maps[window._attnKey] ? window._attnKey : mapKeys[mapKeys.length - 1]);
        const mat = maps[chosenKey];
        badge.textContent = `Real 32×32 (A₁ − λ·A₂) @ ${chosenKey}`;

        const N = mat.length, cell = 7.2, pad = 28, sz = pad + N * cell + 12;
        let svg = `<svg viewBox="0 0 ${sz} ${sz}" class="w-full max-w-[300px] h-auto mx-auto block">`;
        for (let r = 0; r < N; r++) {
          for (let c = 0; c < N; c++) {
            const v = mat[r][c];
            const col = v >= 0 ? "var(--chart-1)" : "var(--error)";
            const op = Math.min(1, Math.abs(v) * 1.15 + 0.04).toFixed(2);
            svg += `<rect x="${(pad + c*cell).toFixed(1)}" y="${(10 + r*cell).toFixed(1)}" width="${cell.toFixed(1)}" height="${cell.toFixed(1)}" fill="${col}" opacity="${op}"
              onmousemove="showTip(event,'<b>Diff-Attn ${chosenKey}</b><br>Query bin ${r*8} → Key bin ${c*8}<br>A₁ − λ·A₂ = ${v>=0?'+':''}${v.toFixed(3)}')" onmouseleave="hideTip()" />`;
          }
        }
        svg += `<text x="${pad + N*cell/2}" y="${sz-2}" text-anchor="middle">Key Time Bins (Day 0 → Day 27)</text>`;
        svg += `</svg>`;

        body.innerHTML = `
          <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div class="flex flex-wrap gap-1.5">
              ${mapKeys.map(k => `<button onclick="window._attnKey='${k}';renderPrismXRay();" class="px-2 py-0.5 rounded font-mono cursor-pointer ${k===chosenKey?'bg-[var(--primary)] text-[var(--primary-foreground)]':'bg-[var(--card)] border border-[var(--border)] text-[var(--muted-foreground)]'}">${k}</button>`).join("")}
            </div>
            <span class="font-mono text-[var(--muted-foreground)]"><span style="color:var(--chart-1)">■</span> +Signal Focus · <span style="color:var(--error)">■</span> −Noise Cancel</span>
          </div>
          <div class="grid grid-cols-1 sm:grid-cols-2 gap-3 items-center">
            <div>${svg}</div>
            <div class="space-y-2 text-xs">
              <div class="p-2.5 rounded-lg bg-[var(--card)] border border-[var(--card-border)] space-y-1">
                <div class="font-semibold text-[var(--foreground)]">How Differential Attention Works Here</div>
                <p class="text-[var(--muted-foreground)]">Each block computes two softmax maps (<span class="font-mono">A₁</span>, <span class="font-mono">A₂</span>) and subtracts common-mode camera focus &amp; Earthshine drift via learned <span class="font-mono">λ</span>. Diagonal bands track local 2–4d kilonova rise; off-diagonal negative bands cancel sector-wide thermal steps.</p>
              </div>
              <div class="p-2.5 rounded-lg bg-[var(--card)] border border-[var(--card-border)] font-mono space-y-0.5">
                <div class="text-[var(--muted-foreground)]">Learned λ across layers:</div>
                <div class="text-[var(--foreground)]">Pre-1: ${PRISM.real_sn_pos.backbone_layers[0].lambda} · Core-2: ${PRISM.real_sn_pos.backbone_layers[4].lambda}</div>
                <div class="text-[var(--foreground)]">Coda-4: ${PRISM.real_sn_pos.backbone_layers[11].lambda} · Head-3: ${PRISM.real_sn_pos.head_layers[2].lambda}</div>
              </div>
            </div>
          </div>`;
      } else if (prismTab === "streams") {
        badge.textContent = "Why v0.6.1 Rescued SN2025gxs (Stream A vs Stream B)";
        const t = sp.times_64, sa = sp.stream_a_ch0_64, sb = sp.stream_b_ch0_64, tp = sp.time_prob_64;
        const W = 540, H = 148, ml = 42, mr = 14, mt = 14, mb = 24;
        const pw = W - ml - mr, ph = H - mt - mb;
        const mn = Math.min(...sa, ...sb, -2), mx = Math.max(...sa, ...sb, 4);
        const sx = i => ml + (i / (t.length - 1)) * pw;
        const sy = v => mt + ((mx - v) / Math.max(mx - mn, 1)) * ph;

        let svgLC = `<svg viewBox="0 0 ${W} ${H}" class="w-full h-auto">`;
        // Learned temporal peak localization probability ribbon!
        tp.forEach((p, i) => {
          if (p > 0.15) {
            svgLC += `<rect x="${(sx(i)-3).toFixed(1)}" y="${mt}" width="7" height="${ph}" fill="var(--success)" opacity="${(p*0.26).toFixed(2)}" />`;
          }
        });
        svgLC += `<line x1="${ml}" y1="${sy(0).toFixed(1)}" x2="${W-mr}" y2="${sy(0).toFixed(1)}" stroke="var(--border)" stroke-dasharray="3,3" />`;
        svgLC += `<polyline fill="none" stroke="var(--chart-1)" stroke-width="1.8" opacity="0.8" points="${sa.map((v,i)=>`${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ")}" />`;
        svgLC += `<polyline fill="none" stroke="var(--warning)" stroke-width="2.5" points="${sb.map((v,i)=>`${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ")}" />`;
        svgLC += `<text x="${ml-6}" y="${mt+8}" text-anchor="end">${mx.toFixed(0)}σ</text>`;
        svgLC += `<text x="${ml-6}" y="${sy(0)+4}" text-anchor="end">0</text>`;
        svgLC += `<text x="${ml}" y="${H-5}">Day 0</text><text x="${W-mr}" y="${H-5}" text-anchor="end">Day ${t[t.length-1].toFixed(0)}</text>`;
        svgLC += `</svg>`;

        // Side-by-side 9x9 spatial pixel difference heatmaps (Stream A CPM vs Stream B Un-CPM!)
        const draw9x9 = (grid, titleTxt, accent) => {
          const cs = 13, pd = 6, s9 = pd*2 + 9*cs;
          const gmx = Math.max(3, ...grid.flat().map(Math.abs));
          let s = `<div class="space-y-1 text-center"><div class="text-xs font-mono font-semibold" style="color:${accent}">${titleTxt}</div><svg viewBox="0 0 ${s9} ${s9}" class="w-[124px] h-[124px] mx-auto block rounded border border-[var(--card-border)]">`;
          for (let r = 0; r < 9; r++) {
            for (let c = 0; c < 9; c++) {
              const v = grid[r][c];
              const col = v >= 0 ? accent : "var(--error)";
              const op = Math.min(1, Math.abs(v) / gmx + 0.06).toFixed(2);
              s += `<rect x="${pd+c*cs}" y="${pd+r*cs}" width="${cs-1}" height="${cs-1}" rx="1.5" fill="${col}" opacity="${op}"
                onmousemove="showTip(event,'<b>${titleTxt} px(${c},${r})</b><br>Diff SNR: ${v>=0?'+':''}${v.toFixed(2)}σ')" onmouseleave="hideTip()" />`;
            }
          }
          return s + `</svg></div>`;
        };

        body.innerHTML = `
          <div class="space-y-1">
            <div class="flex flex-wrap items-center justify-between text-xs font-mono">
              <span style="color:var(--chart-1)">━ Stream A (CPM-subtracted, MAD-norm)</span>
              <span style="color:var(--warning)">━ Stream B (Un-CPM Deshifted, σ_diff-norm)</span>
              <span style="color:var(--success)">█ Learned Peak Prob</span>
            </div>
            ${svgLC}
          </div>
          <div class="grid grid-cols-3 gap-2 items-center pt-1 border-t border-[var(--card-border)]">
            ${draw9x9(PRISM.cube_3d.grid_9x9_stream_a, "9×9 Stream A (CPM)", "var(--chart-1)")}
            ${draw9x9(PRISM.cube_3d.grid_9x9_stream_b, "9×9 Stream B (Rescued)", "var(--warning)")}
            <div class="space-y-1 text-xs font-mono">
              <div class="font-semibold text-[var(--foreground)]">8 Outer Comp-Stars</div>
              <div class="space-y-1">
                ${PRISM.cube_3d.outer_8_comp.slice(0, 6).map((v, i) => `
                  <div class="flex items-center gap-1.5">
                    <span class="w-8 text-[var(--muted-foreground)]">O${i+1}</span>
                    <div class="flex-1 h-2 bg-[var(--card)] rounded overflow-hidden">
                      <div class="h-full rounded" style="width:${Math.min(100, Math.abs(v)*25).toFixed(0)}%;background:${v>=0?'var(--chart-3)':'var(--error)'}"></div>
                    </div>
                    <span class="w-9 text-right">${v>=0?'+':''}${v.toFixed(1)}</span>
                  </div>`).join("")}
              </div>
            </div>
          </div>`;
      } else {
        // Tab 4: Real 24x24 BF16 Weight Tiles + SwiGLU Signed Neuron Bars
        const tileKeys = Object.keys(PRISM.weight_tiles_24x24);
        const tk = window._tileKey && PRISM.weight_tiles_24x24[window._tileKey] ? window._tileKey : tileKeys[1];
        const tile = PRISM.weight_tiles_24x24[tk];
        badge.textContent = `Real 24×24 BF16 Weight Tile (${tk}) & SwiGLU Neurons`;

        const N = tile.length, cs = 8.5, sz = N * cs + 8;
        let svgW = `<svg viewBox="0 0 ${sz} ${sz}" class="w-full max-w-[220px] h-auto mx-auto block rounded border border-[var(--card-border)]">`;
        for (let r = 0; r < N; r++) {
          for (let c = 0; c < N; c++) {
            const v = tile[r][c];
            const col = v >= 0 ? "var(--chart-2)" : "var(--chart-5)";
            svgW += `<rect x="${(4+c*cs).toFixed(1)}" y="${(4+r*cs).toFixed(1)}" width="${(cs-0.6).toFixed(1)}" height="${(cs-0.6).toFixed(1)}" fill="${col}" opacity="${(Math.abs(v)*0.92+0.05).toFixed(2)}"
              onmousemove="showTip(event,'<b>${tk} [${r},${c}]</b><br>Norm BF16 weight: ${v>=0?'+':''}${v.toFixed(3)}')" onmouseleave="hideTip()" />`;
          }
        }
        svgW += `</svg>`;

        const bbL = sp.backbone_layers[Math.min(selectedLayerIdx, sp.backbone_layers.length - 1)];
        const sw = bbL.swiglu_24 || [];
        let svgSw = `<svg viewBox="0 0 260 175" class="w-full h-auto">`;
        const midY = 85;
        svgSw += `<line x1="10" y1="${midY}" x2="252" y2="${midY}" stroke="var(--border)" />`;
        sw.forEach((v, i) => {
          const x = 14 + i * 9.8, h = Math.abs(v) * 68;
          const y = v >= 0 ? midY - h : midY;
          svgSw += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="7.2" height="${Math.max(2, h).toFixed(1)}" rx="1.5" fill="${v>=0?'var(--success)':'var(--error)'}" opacity="0.88"
            onmousemove="showTip(event,'<b>${bbL.name} SwiGLU ch#${i}</b><br>Signed act: ${v>=0?'+':''}${v.toFixed(3)}')" onmouseleave="hideTip()" />`;
        });
        svgSw += `<text x="130" y="168" text-anchor="middle">24 Sampled SwiGLU Neurons (${bbL.name})</text></svg>`;

        body.innerHTML = `
          <div class="flex flex-wrap gap-1.5 text-xs">
            ${tileKeys.map(k => `<button onclick="window._tileKey='${k}';renderPrismXRay();" class="px-2 py-0.5 rounded font-mono cursor-pointer ${k===tk?'bg-[var(--primary)] text-[var(--primary-foreground)]':'bg-[var(--card)] border border-[var(--border)] text-[var(--muted-foreground)]'}">${k}</button>`).join("")}
          </div>
          <div class="grid grid-cols-1 sm:grid-cols-2 gap-3 items-center">
            <div class="space-y-1 text-center">${svgW}<div class="text-xs font-mono text-[var(--muted-foreground)]">Normalized BF16 Weight Slice</div></div>
            <div class="space-y-1 text-center">${svgSw}<div class="text-xs font-mono text-[var(--muted-foreground)]">Signed SwiGLU Activations (+ / &minus;)</div></div>
          </div>`;
      }
    }

    function renderHardwareMicroscope() {
      const hw = PRISM.hardware;
      const live = LIVE.live_hw;
      const tot = live.ram_total_gb || 64.0;
      const mps = live.mps_drv_gb;
      const wired = Math.max(0, live.ram_wired_gb - mps);
      const avail = live.ram_avail_gb;
      const other = Math.max(0, tot - mps - wired - avail);

      document.getElementById("hw-chip-badge").textContent = `${hw.chip} · ${hw.cpu_cores} cores · ${tot.toFixed(0)} GB Unified · ${hw.precision}`;
      document.getElementById("hw-mem-summary").textContent = `MPS Cap 72% · Guard min 8.5 GB / abort 5.0 GB · Active RSS ${live.rss_gb.toFixed(1)} GB`;

      const segs = [
        { lbl: "MPS GPU Pool", gb: mps, col: "var(--chart-1)" },
        { lbl: "Wired Kernel", gb: wired, col: "var(--chart-5)" },
        { lbl: "OS / Cache / Buffers", gb: other, col: "var(--chart-4)" },
        { lbl: "Available Headroom", gb: avail, col: "var(--success)" },
      ];
      document.getElementById("hw-mem-bar").innerHTML = segs.map(s =>
        `<div style="width:${(100*s.gb/tot).toFixed(1)}%;background:${s.col}" class="h-full opacity-85 border-r border-[var(--background)]" title="${s.lbl}: ${s.gb.toFixed(1)} GB"></div>`
      ).join("");
      document.getElementById("hw-mem-legend").innerHTML = segs.map(s =>
        `<span class="flex items-center gap-1.5"><span class="w-2.5 h-2.5 rounded-sm inline-block" style="background:${s.col}"></span>${s.lbl}: <strong class="text-[var(--foreground)]">${s.gb.toFixed(1)} GB</strong></span>`
      ).join("");

      const cards = [
        { name: "AstroLoop1D v0.6.0 (Base)", p: "14.63M · 12 Diff-Blk", mem: "3.1 GB MPS", spd: "106k Pretrained · BF16", st: "Frozen Base ✓" },
        { name: "AstroFast200sNet v0.7.1", p: "852k · 4-L Diff-Attn", mem: "0.2 GB CPU", spd: "96.7% SBO/GRB · 99.3% FlRej", st: "Live Vetter ✓" },
        { name: "AstroLoop-SNKN-Cube v0.7.0", p: "4.65M · 3D Multi-Stream", mem: "4.1 GB MPS", spd: "63.9% SN · 100% Ast · 8-cls", st: "102k Verified ✓" },
        { name: "AstroLoop-SNKN-Cube v0.7.2", p: "4.65M · Zero-Shortcut 3D", mem: `${live.mps_drv_gb.toFixed(1)} GB MPS`, spd: "59.7% SN · 5/8 Blind 85×85", st: "Phase 5A Live ★" },
      ];
      document.getElementById("hw-model-grid").innerHTML = cards.map(c => `
        <div class="p-2.5 rounded-lg bg-[var(--card)] border border-[var(--card-border)] text-xs font-mono space-y-0.5">
          <div class="font-sans font-semibold text-[var(--foreground)] truncate">${c.name}</div>
          <div class="text-[var(--muted-foreground)]">${c.p}</div>
          <div class="flex justify-between pt-1 border-t border-[var(--card-border)]"><span class="text-[var(--primary)]">${c.mem}</span><span class="text-[var(--success)]">${c.st}</span></div>
          <div class="text-[var(--muted-foreground)] truncate">${c.spd}</div>
        </div>`).join("");
    }

    // =========================================================================
    // TRAINING CURVES (Pretraining NLL + Live v0.6.1 Post-Training Curves!)
    // =========================================================================
    function drawTrainingCharts() {
      const el1 = document.getElementById("chart-nll"), leg1 = document.getElementById("legend-nll");
      const el2 = document.getElementById("chart-gain"), leg2 = document.getElementById("legend-gain");
      const W = 520, H = 240, ml = 52, mr = 18, mt = 14, mb = 36;
      const pw = W - ml - mr, ph = H - mt - mb;

      if (viewMode === "v070" || viewMode === "v061") {
        // Chart 1: Post-Training Loss (v0.6.1 1D+Cube & Live v0.7.0 Multi-Stream Cube)
        const d1 = LIVE.v061_1d_epochs, dc = LIVE.v061_cube_epochs, d7 = LIVE.v070_epochs;
        document.getElementById("nll-title").textContent = viewMode === "v070"
          ? "1. AstroLoop-SNKN v0.7.0 Multi-Stream Loss (vs v0.6.1 Cube)"
          : "1. AstroLoop-SNKN v0.6.1 Post-Training Loss (1D ✓ & 3D Cube ✓)";
        document.getElementById("nll-sub").textContent = "Focal BCE + Hard-Neg Tail Margin + 3D Loc + 8-Class + Physics Regression";
        document.getElementById("nll-badge").textContent = viewMode === "v070"
          ? `v0.7.0: ${d7.length ? d7[d7.length-1].loss.toFixed(4) : 'Building…'} · v0.6.1: 0.2392`
          : `1D: ${d1.length?d1[d1.length-1].loss.toFixed(4):'—'} · Cube: ${dc.length?dc[dc.length-1].loss.toFixed(4):'—'}`;

        const maxEp = 16, minY = 0.0, maxY = Math.max(0.8, ...d1.map(x=>x.loss), ...dc.map(x=>x.loss), ...d7.map(x=>x.loss)) * 1.08;
        const sx = e => ml + ((e - 1) / (maxEp - 1)) * pw;
        const sy = y => mt + ((maxY - y) / (maxY - minY)) * ph;

        let svg = `<svg viewBox="0 0 ${W} ${H}" class="w-full h-auto min-w-[340px]">`;
        svg += `<line x1="${sx(3.5).toFixed(1)}" y1="${mt}" x2="${sx(3.5).toFixed(1)}" y2="${H-mb}" stroke="var(--warning)" stroke-dasharray="4,3" opacity="0.7" />`;
        svg += `<text x="${sx(3.5)+4}" y="${mt+12}" style="fill:var(--warning);font-size:11px">Stage B Unfreeze</text>`;
        for (let i = 0; i <= 4; i++) {
          const y = minY + (i/4)*(maxY-minY), py = sy(y);
          svg += `<line x1="${ml}" y1="${py}" x2="${W-mr}" y2="${py}" stroke="var(--border)" stroke-dasharray="3,3" opacity="0.45" />`;
          svg += `<text x="${ml-8}" y="${py+4}" text-anchor="end">${y.toFixed(2)}</text>`;
        }
        [1,4,8,12,16].forEach(e => { svg += `<text x="${sx(e)}" y="${H-mb+16}" text-anchor="middle">Ep ${e}</text>`; });
        if (d1.length && viewMode === "v061") {
          svg += `<polyline fill="none" stroke="var(--chart-5)" stroke-width="2.6" points="${d1.map(d=>`${sx(d.ep).toFixed(1)},${sy(d.loss).toFixed(1)}`).join(" ")}" />`;
          d1.forEach(d => { svg += `<circle cx="${sx(d.ep)}" cy="${sy(d.loss)}" r="3.2" fill="var(--chart-5)" stroke="var(--card)" stroke-width="1.2" class="cursor-pointer" onmousemove="showTip(event,'<b>SNKN-1D v0.6.1 Ep ${d.ep}/16</b><br>Loss: ${d.loss.toFixed(4)}<br>Val@2%FAR: ${(100*d.rec02).toFixed(1)}% · Sep: ${d.sep.toFixed(2)}')" onmouseleave="hideTip()" />`; });
        }
        if (dc.length) {
          svg += `<polyline fill="none" stroke="var(--chart-6)" stroke-width="2.4" ${viewMode==="v070"?'stroke-dasharray="4,3" opacity="0.75"':''} points="${dc.map(d=>`${sx(d.ep).toFixed(1)},${sy(d.loss).toFixed(1)}`).join(" ")}" />`;
          dc.forEach(d => { svg += `<circle cx="${sx(d.ep)}" cy="${sy(d.loss)}" r="3.4" fill="var(--chart-6)" stroke="var(--card)" stroke-width="1.2" class="cursor-pointer" onmousemove="showTip(event,'<b>SNKN-Cube v0.6.1 Ep ${d.ep}/${d.tot}</b><br>Loss: ${d.loss.toFixed(4)}<br>Val@2%FAR: ${(100*d.rec02).toFixed(1)}% · Sep: ${d.sep.toFixed(2)}')" onmouseleave="hideTip()" />`; });
        }
        if (d7.length) {
          svg += `<polyline fill="none" stroke="var(--chart-1)" stroke-width="3.0" points="${d7.map(d=>`${sx(d.ep).toFixed(1)},${sy(d.loss).toFixed(1)}`).join(" ")}" />`;
          d7.forEach(d => { svg += `<circle cx="${sx(d.ep)}" cy="${sy(d.loss)}" r="4.2" fill="var(--chart-1)" stroke="var(--card)" stroke-width="1.4" class="cursor-pointer" onmousemove="showTip(event,'<b>SNKN-Cube v0.7.0 Ep ${d.ep}/${d.tot}</b><br>Loss: ${d.loss.toFixed(4)} · 8-cls: ${d.cls8.toFixed(1)}%<br>Val@2%FAR: ${(100*d.rec02).toFixed(1)}% · Sep: ${d.sep.toFixed(2)} · magMAE: ${d.mag_mae.toFixed(2)}')" onmouseleave="hideTip()" />`; });
        }
        svg += `</svg>`;
        el1.innerHTML = svg;
        leg1.innerHTML = (viewMode === "v070"
          ? `<span class="flex items-center gap-1.5"><span class="w-3 h-1 rounded inline-block" style="background:var(--chart-1)"></span>SNKN-Cube v0.7.0 (${d7.length}/11 Live)</span><span class="flex items-center gap-1.5"><span class="w-3 h-0.5 border-t-2 border-dashed inline-block" style="border-color:var(--chart-6)"></span>SNKN-Cube v0.6.1 ref (10/10 ✓)</span>`
          : `<span class="flex items-center gap-1.5"><span class="w-3 h-1 rounded inline-block" style="background:var(--chart-5)"></span>SNKN-1D v0.6.1 (16/16 ✓)</span><span class="flex items-center gap-1.5"><span class="w-3 h-1 rounded inline-block" style="background:var(--chart-6)"></span>SNKN-Cube v0.6.1 (10/10 ✓)</span>`);

        // Chart 2: Pos/Neg Logit Separation (v0.6.1 vs Live v0.7.0!)
        document.getElementById("gain-title").textContent = viewMode === "v070"
          ? "2. v0.7.0 Multi-Stream Logit Separation & 8-Class Typing"
          : "2. v0.6.1 Pos/Neg Logit Separation (1D & 3D Cube)";
        document.getElementById("gain-sub").textContent = "Higher separation = sharper real-SN vs hard-negative & sign-inverted (-1) rejection";
        document.getElementById("gain-badge").textContent = viewMode === "v070" && d7.length
          ? `v0.7.0 Sep: +${d7[d7.length-1].sep.toFixed(2)} · 8-cls: ${d7[d7.length-1].cls8.toFixed(1)}%`
          : `Cube v0.6.1 Sep: +${dc.length?dc[dc.length-1].sep.toFixed(2):'6.21'} · 1D: +5.09`;

        const maxSep = Math.max(6.5, ...d1.map(x=>x.sep), ...dc.map(x=>x.sep), ...d7.map(x=>x.sep)) * 1.08;
        const syS = y => mt + ((maxSep - y) / maxSep) * ph;
        let svg2 = `<svg viewBox="0 0 ${W} ${H}" class="w-full h-auto min-w-[340px]">`;
        for (let i = 0; i <= 4; i++) {
          const y = (i/4)*maxSep, py = syS(y);
          svg2 += `<line x1="${ml}" y1="${py}" x2="${W-mr}" y2="${py}" stroke="var(--border)" stroke-dasharray="3,3" opacity="0.45" />`;
          svg2 += `<text x="${ml-8}" y="${py+4}" text-anchor="end">+${y.toFixed(1)}</text>`;
        }
        [1,4,8,12,16].forEach(e => { svg2 += `<text x="${sx(e)}" y="${H-mb+16}" text-anchor="middle">Ep ${e}</text>`; });
        if (dc.length) {
          svg2 += `<polyline fill="none" stroke="var(--chart-2)" stroke-width="2.4" ${viewMode==="v070"?'stroke-dasharray="4,3" opacity="0.75"':''} points="${dc.map(d=>`${sx(d.ep).toFixed(1)},${syS(d.sep).toFixed(1)}`).join(" ")}" />`;
          dc.forEach(d => { svg2 += `<circle cx="${sx(d.ep)}" cy="${syS(d.sep)}" r="3.4" fill="var(--chart-2)" stroke="var(--card)" stroke-width="1.2" class="cursor-pointer" onmousemove="showTip(event,'<b>v0.6.1 Cube Ep ${d.ep}</b><br>Logit Sep: +${d.sep.toFixed(2)}<br>Val@2%FAR: ${(100*d.rec02).toFixed(1)}%')" onmouseleave="hideTip()" />`; });
        }
        if (d7.length) {
          svg2 += `<polyline fill="none" stroke="var(--success)" stroke-width="3.0" points="${d7.map(d=>`${sx(d.ep).toFixed(1)},${syS(d.sep).toFixed(1)}`).join(" ")}" />`;
          d7.forEach(d => { svg2 += `<circle cx="${sx(d.ep)}" cy="${syS(d.sep)}" r="4.2" fill="var(--success)" stroke="var(--card)" stroke-width="1.4" class="cursor-pointer" onmousemove="showTip(event,'<b>v0.7.0 Cube Ep ${d.ep}</b><br>Logit Sep: +${d.sep.toFixed(2)} · 8-cls: ${d.cls8.toFixed(1)}%<br>Val@2%FAR: ${(100*d.rec02).toFixed(1)}%')" onmouseleave="hideTip()" />`; });
        }
        svg2 += `</svg>`;
        el2.innerHTML = svg2;
        leg2.innerHTML = `<span class="flex items-center gap-1.5"><span class="w-3 h-1 rounded inline-block" style="background:var(--success)"></span>v0.7.0 Multi-Stream Sep (Live)</span><span class="flex items-center gap-1.5"><span class="w-3 h-0.5 border-t-2 border-dashed inline-block" style="border-color:var(--chart-2)"></span>v0.6.1 Cube Sep (0.82 → 6.21)</span>`;
        return;
      }

      // Base Pretraining NLL chart (v0.5 / v0.6.0 / compare)
      const series = [];
      if (viewMode === "v05" || viewMode === "compare") {
        series.push({name:"v0.5.0 1D (10k)",data:v050_1d,color:"var(--chart-2)",dash:"4,3",w:1.6,dots:false});
        series.push({name:"v0.5.1 1D (50k)",data:v051_1d,color:"var(--chart-1)",dash:"",w:2.4,dots:true});
        series.push({name:"v0.5.1 Cube (50k)",data:v051_cube,color:"var(--chart-3)",dash:"",w:2.6,dots:true});
      }
      if (viewMode === "v060" || viewMode === "compare") {
        series.push({name:"v0.6.0 1D (106k)",data:v060_1d,color:"var(--chart-5)",dash:"",w:3.0,dots:true});
        series.push({name:"v0.6.0 Cube (57k)",data:v060_cube,color:"var(--chart-6)",dash:"",w:3.0,dots:true});
      }
      const allPts = series.flatMap(s => s.data);
      const maxX = Math.max(22000, ...allPts.map(d => d.steps));
      const rawMinY = Math.min(...allPts.map(d => d.v)), rawMaxY = Math.max(...allPts.map(d => d.v));
      const padY = Math.max(0.05, (rawMaxY - rawMinY) * 0.14);
      const minY = rawMinY - padY, maxY = rawMaxY + padY;
      const sx = x => ml + (x / maxX) * pw, sy = y => mt + ((maxY - y) / (maxY - minY)) * ph;

      document.getElementById("nll-title").textContent = "1. Base Pretraining Masked Gaussian NLL";
      document.getElementById("nll-sub").textContent = "Lower = tighter quiet-sky world model (v0.6.0 beats v0.5.1 by -0.0289 1D & -0.0259 Cube)";
      document.getElementById("nll-badge").textContent = "v0.6.0: -0.2389 / -0.6167";

      let svg = `<svg viewBox="0 0 ${W} ${H}" class="w-full h-auto min-w-[340px]">`;
      for (let i = 0; i <= 4; i++) {
        const y = minY + (i/4)*(maxY-minY), py = sy(y);
        svg += `<line x1="${ml}" y1="${py}" x2="${W-mr}" y2="${py}" stroke="var(--border)" stroke-dasharray="3,3" opacity="0.45" />`;
        svg += `<text x="${ml-8}" y="${py+4}" text-anchor="end">${y.toFixed(2)}</text>`;
      }
      [0,5000,10000,15000,20000].forEach(x => { svg += `<text x="${sx(x)}" y="${H-mb+16}" text-anchor="middle">${x/1000}k</text>`; });
      series.forEach(s => {
        svg += `<polyline fill="none" stroke="${s.color}" stroke-width="${s.w}" ${s.dash?`stroke-dasharray="${s.dash}"`:""} points="${s.data.map(d=>`${sx(d.steps).toFixed(1)},${sy(d.v).toFixed(1)}`).join(" ")}" />`;
        if (s.dots) s.data.forEach(d => { svg += `<circle cx="${sx(d.steps)}" cy="${sy(d.v)}" r="3.2" fill="${s.color}" stroke="var(--card)" stroke-width="1.2" class="cursor-pointer" onmousemove="showTip(event,'<b>${s.name} (${d.lbl})</b><br>Val NLL: ${d.v.toFixed(4)}')" onmouseleave="hideTip()" />`; });
      });
      svg += `</svg>`;
      el1.innerHTML = svg;
      leg1.innerHTML = series.map(s => `<span class="flex items-center gap-1.5"><span class="w-3 h-1 rounded inline-block" style="background:${s.color}"></span>${s.name}</span>`).join("");

      // Chart 2: Zoomed Scaling Ladder (v0.5.1 -> v0.6.0)
      document.getElementById("gain-title").textContent = "2. Zoomed Base Scaling Ladder (v0.5.1 → v0.6.0)";
      document.getElementById("gain-sub").textContent = "Controlled progression on identical 2,816 held-out pure v0.6.0 validation cubes";
      document.getElementById("gain-badge").textContent = "1D: -0.0289 · Cube: -0.0259";
      const ladder = [
        {lbl:"v0.5.1\n1D 50k",val:-0.2100,delta:"base",col:"var(--chart-1)"},
        {lbl:"v0.6.0\n1D 57k",val:-0.2251,delta:"-0.015",col:"var(--chart-5)"},
        {lbl:"v0.6.0\n1D 106k",val:-0.2354,delta:"-0.025",col:"var(--chart-5)"},
        {lbl:"v0.6.0\n1D Polish",val:-0.2389,delta:"-0.029",col:"var(--success)"},
      ];
      const syL = y => mt + ((-0.200 - y) / 0.045) * ph;
      let svgL = `<svg viewBox="0 0 ${W} ${H}" class="w-full h-auto min-w-[340px]">`;
      [-0.20,-0.21,-0.22,-0.23,-0.24].forEach(y => {
        const py = syL(y);
        svgL += `<line x1="${ml}" y1="${py}" x2="${W-mr}" y2="${py}" stroke="var(--border)" stroke-dasharray="3,3" opacity="0.45" />`;
        svgL += `<text x="${ml-8}" y="${py+4}" text-anchor="end">${y.toFixed(2)}</text>`;
      });
      const gw = pw / ladder.length, bw = Math.min(54, gw * 0.52);
      ladder.forEach((d, i) => {
        const gx = ml + i*gw + gw/2, x = gx - bw/2, yTop = syL(-0.200), yVal = syL(d.val);
        svgL += `<rect x="${x.toFixed(1)}" y="${yTop.toFixed(1)}" width="${bw}" height="${Math.max(4, yVal-yTop).toFixed(1)}" rx="3" fill="${d.col}" opacity="0.88" />`;
        svgL += `<text x="${gx}" y="${yVal+14}" text-anchor="middle" style="fill:var(--foreground);font-weight:600">${d.val.toFixed(4)}</text>`;
        d.lbl.split("\n").forEach((ln, li) => { svgL += `<text x="${gx}" y="${H-mb+15+li*13}" text-anchor="middle">${ln}</text>`; });
      });
      svgL += `</svg>`;
      el2.innerHTML = svgL;
      leg2.innerHTML = `<span class="text-xs text-[var(--muted-foreground)]">3D Cube: v0.5.1 <strong class="font-mono text-[var(--foreground)]">-0.5908</strong> → v0.6.0 <strong class="font-mono text-[var(--success)]">-0.6167 (79.5% Off-KN!)</strong></span>`;
    }

    function renderAblationAndLockbox() {
      document.getElementById("ablation-tbody").innerHTML = ablation3Seed.map(r => `
        <tr class="${r.win ? 'bg-[var(--secondary)]/60 font-semibold' : ''}">
          <td class="py-1.5 pr-2 font-sans"><div style="color:${r.win?'var(--success)':'var(--foreground)'}">${r.name}</div><div class="text-xs text-[var(--muted-foreground)] font-normal">${r.sub}</div></td>
          <td class="py-1.5 pr-2 text-right">${r.params}</td>
          <td class="py-1.5 pr-2 text-right" style="color:${r.win?'var(--success)':'inherit'}">${r.sec}</td>
          <td class="py-1.5 pr-2 text-right">${r.nll}</td>
          <td class="py-1.5 pr-2 text-right">${r.ppr}</td>
          <td class="py-1.5 text-right">${r.hsn} / ${r.hpr}</td>
        </tr>`).join("");

      document.getElementById("lockbox-ci-tbody").innerHTML = lockboxSummaryRows.map(r => `
        <tr class="${r.hi ? 'bg-[var(--secondary)]/60 font-semibold' : ''}">
          <td class="py-1 pr-2 font-sans" style="color:${r.hi?'var(--primary)':'var(--foreground)'}">${r.name}</td>
          <td class="py-1 pr-2 text-right">${r.th}</td>
          <td class="py-1 pr-2 text-right">${r.sn}</td>
          <td class="py-1 pr-2 text-right">${r.prec}</td>
          <td class="py-1 text-right" style="color:${r.hi?'var(--success)':'inherit'}">${r.pr}</td>
        </tr>`).join("");

      const cat = document.getElementById("mag-cat").value;
      const rows = magCurves[cat];
      const el = document.getElementById("chart-mag");
      const W = 520, H = 175, ml = 46, mr = 14, mt = 14, mb = 36;
      const pw = W - ml - mr, ph = H - mt - mb;
      const sy = y => mt + ((100 - y) / 100) * ph;
      let svg = `<svg viewBox="0 0 ${W} ${H}" class="w-full h-auto min-w-[340px]">`;
      [0,25,50,75,100].forEach(y => {
        const py = sy(y);
        svg += `<line x1="${ml}" y1="${py}" x2="${W-mr}" y2="${py}" stroke="var(--border)" stroke-dasharray="3,3" opacity="0.45" />`;
        svg += `<text x="${ml-8}" y="${py+4}" text-anchor="end">${y}%</text>`;
      });
      const gw = pw / rows.length, bw = Math.min(20, gw * 0.30);
      rows.forEach((m, i) => {
        const gx = ml + i*gw + gw/2, x1 = gx - bw - 1.5, x2 = gx + 1.5;
        const y1 = sy(m.glrt), y2 = sy(m.al);
        svg += `<rect x="${x1.toFixed(1)}" y="${y1.toFixed(1)}" width="${bw}" height="${(sy(0)-y1).toFixed(1)}" rx="2" fill="var(--chart-5)" opacity="0.82" />`;
        svg += `<rect x="${x2.toFixed(1)}" y="${y2.toFixed(1)}" width="${bw}" height="${(sy(0)-y2).toFixed(1)}" rx="2" fill="var(--chart-1)" />`;
        const cx = x2 + bw/2;
        svg += `<line x1="${cx.toFixed(1)}" y1="${sy(m.hi).toFixed(1)}" x2="${cx.toFixed(1)}" y2="${sy(m.lo).toFixed(1)}" stroke="var(--foreground)" stroke-width="1.3" opacity="0.7" />`;
        svg += `<text x="${gx}" y="${H-mb+14}" text-anchor="middle">${m.bin}</text><text x="${gx}" y="${H-mb+27}" text-anchor="middle" style="font-size:10px">n=${m.n}</text>`;
      });
      svg += `</svg>`;
      el.innerHTML = svg;
    }

    // Event wiring
    document.getElementById("ver-select").onchange = e => { viewMode = e.target.value; renderAll(); };
    document.getElementById("prism-arch").onchange = e => {
      prismArch = e.target.value;
      selectedLayerIdx = prismArch === "snkn1d" ? 12 : (prismArch === "cube3d" ? 3 : 8);
      drawPrism3DSpine(); renderPrismXRay();
    };
    document.getElementById("prism-specimen").onchange = e => { prismSpec = e.target.value; drawPrism3DSpine(); renderPrismXRay(); };
    document.getElementById("prism-play").onclick = e => {
      pulsePlaying = !pulsePlaying;
      e.target.textContent = pulsePlaying ? "Pause Pulse" : "Play Pulse";
    };
    document.querySelectorAll("#prism-tabs button").forEach(btn => {
      btn.onclick = () => { prismTab = btn.dataset.tab; renderPrismXRay(); };
    });
    document.getElementById("mag-cat").onchange = renderAblationAndLockbox;

    // Clickable 3D canvas layer selection
    document.getElementById("prism-3d-canvas").addEventListener("click", evt => {
      const rect = evt.target.getBoundingClientRect();
      const mx = (evt.clientX - rect.left) * (evt.target.width / rect.width);
      const my = (evt.clientY - rect.top) * (evt.target.height / rect.height);
      for (let i = slabHitboxes.length - 1; i >= 0; i--) {
        const b = slabHitboxes[i];
        if (mx >= b.x0 && mx <= b.x1 && my >= b.y0 && my <= b.y1) {
          selectedLayerIdx = b.idx;
          drawPrism3DSpine();
          renderPrismXRay();
          break;
        }
      }
    });

    function animate() {
      if (pulsePlaying) {
        pulsePhase += 0.008;
        drawPrism3DSpine();
      }
      requestAnimationFrame(animate);
    }

    function renderAll() {
      renderHeaderAndKPIs();
      drawPrism3DSpine();
      renderPrismXRay();
      renderHardwareMicroscope();
      drawTrainingCharts();
      renderAblationAndLockbox();
    }
    renderAll();
    requestAnimationFrame(animate);
    window.addEventListener("themechange", renderAll);
  </script>
</body>
</html>
"""


def render_training_dashboard(out_path: Path = DEFAULT_OUT, log_path: Path = DEFAULT_LOG) -> Path:
    live = parse_v061_log(log_path)
    prism_path = ROOT / "runs" / "prism_trace_v061.json"
    if not prism_path.exists():
        raise FileNotFoundError(f"Missing {prism_path}; run scripts/capture_prism_trace.py first.")
    prism = json.loads(prism_path.read_text())

    html = HTML_TEMPLATE.replace("__LIVE_JSON__", json.dumps(live)).replace("__PRISM_JSON__", json.dumps(prism))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html)
    print(f"Rendered Training + Prism Dashboard -> {out_path} ({len(html)/1024:.1f} KB) | v0.6.1={live['v061_overall_pct']}% ({live['v061_total_eta']})", flush=True)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Render AstroLoop Training & Prism Microscope Dashboard.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--log", type=Path, default=DEFAULT_LOG)
    args = ap.parse_args()
    render_training_dashboard(args.out, args.log)


if __name__ == "__main__":
    main()
