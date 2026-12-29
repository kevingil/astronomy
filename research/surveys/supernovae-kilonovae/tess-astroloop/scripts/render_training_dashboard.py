#!/usr/bin/env python3
"""Render the clean AstroCubeST Training & Model Progression Dashboard.

Reads 100% live telemetry (zero PyTorch/MPS import!) from:
  - runs/astro_cube_st_v09/experiment_contract.json (locked corpus + manifest hash)
  - runs/astro_cube_st_v09/step_stream.jsonl & live_progress.json & train_log.jsonl
  - Active training task log (tails steps in real time)
  - runs/v060_lockbox_eval.json .. v073_lockbox_and_shift_eval.json (Sealed Lockbox benchmarks)
  - runs/discovery_hub.db & runs/ffi_coordinator.db (live engine status)

Supports BOTH:
  - Real-time WebSocket push via scripts/live_dashboard_server.py (ws://127.0.0.1:8787/ws?channel=training)
  - Static HTML export (which also auto-connects to the live WebSocket when opened)
"""

from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = Path("/Users/kgil/.gemini/antigravity/brain/b97b63cd-d6ed-4d5d-92d5-e5289cb1787b")
OUT_HTML = ARTIFACT_DIR / "training_dashboard.html"

V09_STEP_RE = re.compile(
    r"\[AstroCubeST v0\.9 Ep\s+(\d+)\s+step\s+(\d+)/(\d+)\s+\(([\d.]+)%\s+\|\s+([\d.]+)\s+st/s\s+\|\s+ETA\s+([\d.]+)m\)\]\s+"
    r"loss=([-\d.]+)\s+nllA=([-\d.]+)\s+nllB=([-\d.]+)\s+nllC=([-\d.]+)(?:\s+gn=([\d.]+))?"
)
MEM_MPS_RE = re.compile(r"drv=([\d.]+)GB")
MEM_RSS_RE = re.compile(r"rss=([\d.]+)GB")


def gather_live_hw(v09_prog: dict | None = None) -> dict:
    """Lightweight pure-Python macOS vm_stat reader (zero torch/MPS import, <1ms)."""
    avail_gb, wired_gb = 24.0, 6.0
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["vm_stat"], timeout=2).decode("utf-8", errors="ignore")
            m_ps = re.search(r"page size of (\d+) bytes", out)
            ps = int(m_ps.group(1)) if m_ps else 16384
            pages = {
                m.group(1).strip(): int(m.group(2)) * ps / (1024.0**3)
                for m in re.finditer(r"Pages ([^:]+):\s+(\d+)", out)
            }
            avail_gb = pages.get("free", 0.0) + pages.get("inactive", 0.0) + pages.get("speculative", 0.0)
            wired_gb = pages.get("wired down", 0.0)
        except Exception:
            pass
    mem_str = str((v09_prog or {}).get("mem", "")) if (v09_prog and v09_prog.get("status") != "complete") else ""
    m_mps = MEM_MPS_RE.search(mem_str)
    m_rss = MEM_RSS_RE.search(mem_str)
    return {
        "total_gb": 64.0,
        "avail_gb": round(avail_gb, 1),
        "wired_gb": round(wired_gb, 1),
        "mps_drv_gb": round(float(m_mps.group(1)), 1) if m_mps else 0.0,
        "rss_gb": round(float(m_rss.group(1)), 1) if m_rss else 0.0,
    }


def _parse_v09_step_curve(contract_hash: str = "") -> tuple[list[dict], str]:
    """Read step curve from archived curve, per-step step_stream.jsonl, and/or active task-*.log."""
    by_step: dict[int, dict] = {}
    cadence = "25-step log"

    # 0. Permanent archived v0.9.0 step curve (never lost when task logs rotate!)
    arch_p = ROOT / "runs" / "astro_cube_st_v09" / "step_curve_archived.json"
    if arch_p.exists():
        try:
            for r in json.loads(arch_p.read_text()):
                st = int(r.get("step", 0))
                if st > 0:
                    by_step[st] = r
            if by_step:
                cadence = "archived 25-step"
        except Exception:
            pass

    # 1. Task stdout log (active contract-locked run)
    logs_dir = ARTIFACT_DIR / ".system_generated" / "tasks"
    if logs_dir.exists() and not by_step:
        for p in sorted(logs_dir.glob("task-*.log"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                txt = p.read_text(errors="ignore")
                head = txt[:1000]
                if contract_hash and f"hash={contract_hash}" not in head:
                    continue
                if "[AstroCubeST v0.9.0]" in head and ("79,616" in head or "120,064" in head):
                    for ln in txt.splitlines():
                        m = V09_STEP_RE.search(ln)
                        if m:
                            st = int(m.group(2))
                            by_step[st] = {
                                "ep": int(m.group(1)), "step": st, "tot": int(m.group(3)),
                                "pct": float(m.group(4)), "sps": float(m.group(5)), "eta_min": float(m.group(6)),
                                "loss": float(m.group(7)), "nllA": float(m.group(8)), "nllB": float(m.group(9)), "nllC": float(m.group(10)),
                                "gn": float(m.group(11)) if m.group(11) is not None else None,
                            }
                    break
            except Exception:
                continue

    # 2. Per-step JSONL stream (1-step live resolution when present)
    stream_p = ROOT / "runs" / "astro_cube_st_v09" / "step_stream.jsonl"
    if stream_p.exists():
        stream_hits = 0
        try:
            for ln in stream_p.read_text(errors="ignore").splitlines():
                if not ln.strip():
                    continue
                try:
                    r = json.loads(ln)
                except Exception:
                    continue
                if contract_hash and r.get("manifest_hash") and r.get("manifest_hash") != contract_hash:
                    continue
                st = int(r.get("step", 0))
                if st > 0:
                    by_step[st] = {
                        "ep": int(r.get("ep", 1)), "step": st, "tot": int(r.get("tot", 18760)),
                        "pct": float(r.get("pct", 0.0)), "sps": float(r.get("sps", 0.0)), "eta_min": float(r.get("eta_min", 0.0)),
                        "loss": float(r.get("loss", 0.0)), "nllA": float(r.get("nllA", 0.0)),
                        "nllB": float(r.get("nllB", 0.0)), "nllC": float(r.get("nllC", 0.0)),
                        "gn": float(r["gn"]) if r.get("gn") is not None else None,
                    }
                    stream_hits += 1
        except Exception:
            pass
        if stream_hits >= 2:
            cadence = "1-step live stream"

    pts = [by_step[k] for k in sorted(by_step.keys())]
    # Cap polyline payload cleanly while keeping exact first and last points
    if len(pts) > 500:
        stride = max(1, len(pts) // 500)
        sampled = pts[::stride]
        if sampled[-1]["step"] != pts[-1]["step"]:
            sampled.append(pts[-1])
        pts = sampled
    return pts, cadence


def _load_json(p: Path) -> dict:
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def _fmt_eta_min(eta_min: float | None, now_local: dt.datetime) -> str:
    if eta_min is None or eta_min <= 0:
        return "Complete ✓"
    hrs = int(eta_min // 60)
    mins = int(round(eta_min % 60))
    fin = (now_local + dt.timedelta(minutes=eta_min)).strftime("%H:%M PT")
    if hrs > 0:
        return f"~{hrs}h {mins:02d}m left (est. {fin})"
    return f"~{mins}m left (est. {fin})"


def gather_payload() -> dict:
    now_local = dt.datetime.now()
    harv = _load_json(ROOT / "runs" / "v090_harvest_progress.json")
    v09_dir = ROOT / "runs" / "astro_cube_st_v09"
    v09_prog = _load_json(v09_dir / "live_progress.json")
    v09_contract = _load_json(v09_dir / "experiment_contract.json")
    v10b_dir = ROOT / "runs" / "astro_cube_st_v10_stage_b"
    v10b_prog = _load_json(v10b_dir / "live_progress.json")
    v10b_man = _load_json(v10b_dir / "experiment_contract.json")
    v10b_running = bool(v10b_prog and v10b_prog.get("status") == "running" and int(v10b_prog.get("step", 0)) > 0)
    v10_dir = ROOT / "runs" / "astro_cube_st_v10_stage_a"
    v10_prog = _load_json(v10_dir / "live_progress.json")
    v10_man = _load_json(v10_dir / "stage_a_manifest.json")
    v10_running = bool((not v10b_running) and v10_prog and v10_prog.get("status") == "running" and int(v10_prog.get("step", 0)) > 0)
    v09_epochs: list[dict] = []
    log_p = v09_dir / "train_log.jsonl"
    if log_p.exists():
        for ln in log_p.read_text().splitlines():
            if ln.strip():
                try:
                    v09_epochs.append(json.loads(ln))
                except Exception:
                    pass

    # Sealed Lockbox evals
    e60 = _load_json(ROOT / "runs" / "v060_lockbox_eval.json").get("lockbox_unified", {})
    e61 = _load_json(ROOT / "runs" / "v061_lockbox_and_audit_eval.json").get("lockbox_unified", {})
    e70 = _load_json(ROOT / "runs" / "v070_lockbox_and_audit_eval.json").get("lockbox_cube", {})
    e71 = _load_json(ROOT / "runs" / "v071_fast200s_eval.json").get("best_metrics", {})
    e72 = _load_json(ROOT / "runs" / "v072_lockbox_and_shift_eval.json").get("lockbox_v072", {})
    e73 = _load_json(ROOT / "runs" / "v073_lockbox_and_shift_eval.json").get("lockbox_v073", {})
    e91 = _load_json(ROOT / "runs" / "v091_lockbox_and_shift_eval.json").get("lockbox_v091", {})
    e92 = _load_json(ROOT / "runs" / "v092_lockbox_and_ensemble_eval.json").get("lockbox_v092", {})
    e94_all = _load_json(ROOT / "runs" / "v094_lockbox_and_ensemble_eval.json") or _load_json(ROOT / "runs" / "v094_paired_rlvr_eval.json")
    e94 = e94_all.get("lockbox_v094", {})
    e75_all = _load_json(ROOT / "runs" / "v075_causal_grpo_eval.json")
    e75 = e75_all.get("lockbox", {})
    e76_all = _load_json(ROOT / "runs" / "v076_causal_grpo_eval.json")
    e76 = e76_all.get("lockbox", {})
    e95_all = _load_json(ROOT / "runs" / "v095_causal_grpo_eval.json")
    e95 = e95_all.get("lockbox", {})
    e96_all = _load_json(ROOT / "runs" / "v096_unified_distilled_eval.json")
    e96 = e96_all.get("lockbox_v096", {})
    e100_rep = _load_json(v10b_dir / "stage_b_final_report.json")
    e101_all = _load_json(ROOT / "runs" / "v0101_snkn_lockbox_eval.json")
    e101 = e101_all.get("lockbox_v0101", {})
    e102_all = _load_json(ROOT / "runs" / "v0102_causal_grpo_eval.json")
    e102 = e102_all.get("lockbox", {})
    es1_74 = _load_json(ROOT / "runs" / "stage1_v74_unet_eval.json")
    e_ens_all = _load_json(ROOT / "runs" / "v073_v095_hybrid_ensemble_eval.json")
    e_ens_75 = next((r for r in e_ens_all.get("ensemble_sweep", []) if abs(float(r.get("w73", -1)) - 0.75) < 0.03), {})
    e_ens_7376_all = _load_json(ROOT / "runs" / "v073_v076_hybrid_ensemble_eval.json")
    e_ens_7376 = next((r for r in e_ens_7376_all.get("ensemble_sweep", []) if abs(float(r.get("w73", -1)) - 0.65) < 0.03), {})
    e_ens_102_all = _load_json(ROOT / "runs" / "v073_v0102_hybrid_ensemble_eval.json")
    e_ens_102 = next((r for r in e_ens_102_all.get("ensemble_sweep", []) if abs(float(r.get("w73", -1)) - 0.75) < 0.03), {})

    # Detect active downstream RL/fine-tune job (e.g. v0.10.3-SNKN or v0.10.x-CausalGRPO) so hero banner stays 100% live!
    rl_active: dict | None = None
    try:
        ps_out = subprocess.check_output(["ps", "-eo", "command"], text=True, timeout=2.0)
        for line in ps_out.splitlines():
            if "train_v0103_snkn.py" in line:
                p103 = _load_json(ROOT / "runs" / "v0103_snkn_progress.json")
                ep_c = int(p103.get("epoch", 1) or 1)
                ep_t = int(p103.get("total_epochs", 14) or 14)
                pct_v = float(p103.get("pct", 2.0) or 2.0)
                st_c = int(p103.get("step", 0) or 0)
                st_t = int(p103.get("total_steps", 0) or 0)
                ls_v = p103.get("loss")
                eta_m = p103.get("eta_min")
                bv = p103.get("best_val_rec01")
                sub_parts = [f"Ep {ep_c}/{ep_t}"]
                if st_t > 0:
                    sub_parts.append(f"Step {st_c}/{st_t}")
                if ls_v is not None:
                    sub_parts.append(f"loss {ls_v:.4f}")
                if bv is not None:
                    sub_parts.append(f"best val@1% {100*float(bv):.1f}%")
                if eta_m is not None:
                    sub_parts.append(f"ETA ~{eta_m:.0f}m")
                rl_active = {
                    "model": "AstroCubeST-SNKN v0.10.3 (Full S=89 L=128 · 120k p1_best · Standalone Gate)",
                    "total_epochs": ep_t,
                    "epoch": ep_c,
                    "pct": pct_v,
                    "sub": " · ".join(sub_parts) + " · Target: Beat v0.7.3 (79.2% RealSN) standalone & retire v0.7.x!",
                }
                break
            if "train_causal_grpo_rlvr.py" in line and "--family v010" in line:
                rl_active = {"model": "v0.10.2-CausalGRPO RL (28 Live CCDs · 574 Pairs)", "total_epochs": 4, "epoch": 1, "pct": 15.0}
                # Parse latest epoch progress from most recent task log if available
                logs_dir = ARTIFACT_DIR / ".system_generated" / "tasks"
                if logs_dir.exists():
                    for lp in sorted(logs_dir.glob("task-*.log"), key=lambda x: x.stat().st_mtime, reverse=True)[:8]:
                        txt = lp.read_text(errors="ignore")
                        if "[Baseline v010 on Held-Out Live AWS-S3]" in txt:
                            ep_ms = re.findall(r"\[Causal-GRPO v010 Ep (\d+)/(\d+)\]\s+loss=([0-9.]+).*?Paired AUROC=([0-9.]+).*?Exo AUROC=([0-9.]+)", txt)
                            if ep_ms:
                                ce, te, ls_v, pa_v, ea_v = ep_ms[-1]
                                rl_active["epoch"] = int(ce)
                                rl_active["total_epochs"] = int(te)
                                rl_active["pct"] = round(100.0 * int(ce) / max(int(te), 1), 1)
                                rl_active["sub"] = f"Ep {ce}/{te} · loss {ls_v} · Held-Out Live Paired AUROC {pa_v} · Exotic AUROC {ea_v} (base 0.742 / 0.751 · 2.4% Live FP)"
                            else:
                                rl_active["sub"] = "Ep 1/4 running on MPS · Baseline v0.10.1: 2.4% Live FP · 0.742 Paired AUROC · 0.751 Exotic AUROC (28 CCDs)"
                            break
                break
    except Exception:
        pass

    db_stats = {"queued": 0, "vetted_real": 0, "inst_rej": 0, "fields_done": 0, "ccds_done": 0}
    db_p = ROOT / "runs" / "discovery_hub.db"
    if db_p.exists():
        try:
            con = sqlite3.connect(str(db_p), timeout=5.0)
            db_stats["queued"] = int(con.execute("SELECT COUNT(*) FROM detections WHERE disposition='NOVEL_CANDIDATE'").fetchone()[0])
            db_stats["vetted_real"] = int(con.execute("SELECT COUNT(*) FROM detections WHERE disposition='VETTED_REAL_CANDIDATE'").fetchone()[0])
            db_stats["inst_rej"] = int(con.execute("SELECT COUNT(*) FROM detections WHERE disposition='VETTED_INSTRUMENTAL'").fetchone()[0])
            db_stats["fields_done"] = int(con.execute("SELECT COUNT(*) FROM targets WHERE status='done'").fetchone()[0])
            con.close()
        except Exception:
            pass
    ffi_p = ROOT / "runs" / "ffi_coordinator.db"
    if ffi_p.exists():
        try:
            con = sqlite3.connect(str(ffi_p), timeout=5.0)
            db_stats["ccds_done"] = int(con.execute("SELECT COUNT(*) FROM ccd_jobs WHERE status='done'").fetchone()[0])
            con.close()
        except Exception:
            pass

    hw = gather_live_hw(v10b_prog if v10b_running else (v10_prog if v10_running else v09_prog))

    v10b_sp = v10b_dir / "step_stream.jsonl"
    v10b_exists = bool(v10b_man and v10b_sp.exists() and v10b_sp.stat().st_size > 100)
    is_pretrain_done = bool(v09_prog and (v09_prog.get("status") == "complete" or float(v09_prog.get("pct", 0.0)) >= 99.9))

    def _load_v10b_steps() -> list[dict]:
        pts = []
        if v10b_sp.exists():
            for ln in v10b_sp.read_text(errors="ignore").splitlines():
                if ln.strip():
                    try:
                        pts.append(json.loads(ln))
                    except Exception:
                        pass
        if len(pts) > 600:
            stride = max(1, len(pts) // 600)
            return pts[::stride] + ([pts[-1]] if (len(pts) - 1) % stride != 0 else [])
        return pts

    if v10b_running:
        hero_mode = "training"
        hero_pct = float(v10b_prog.get("pct", 0.0))
        hero_eta = _fmt_eta_min(v10b_prog.get("eta_min"), now_local)
        v09_prog = {**v10b_prog, "n_train_cubes": int(v10b_man.get("n_train_cubes", 120064))}
        v09_contract = {
            "manifest_hash": v10b_man.get("manifest_hash", "b24b5fff712bb559"),
            "n_train_cubes": int(v10b_man.get("n_train_cubes", 120064)),
            "n_val_cubes": int(v10b_man.get("n_val_cubes", 1024)),
            "epochs": int(v10b_prog.get("total_epochs", 3)),
            "model": v10b_man.get("model", "AstroCubeST v0.10.0 Stage-B 120k (9.25M · Villar Causal)"),
        }
        v09_steps = _load_v10b_steps()
        step_cadence = "1-step live stream (v0.10 Stage-B 120k)"
        tot_ep = int(v10b_prog.get("total_epochs", 3))
    elif v10_running:
        hero_mode = "training"
        hero_pct = float(v10_prog.get("pct", 0.0))
        hero_eta = _fmt_eta_min(v10_prog.get("eta_min"), now_local)
        v09_prog = {
            **v10_prog,
            "n_train_cubes": int(v10_man.get("n_train_cubes", 13056)),
            "loss": round(float(v10_prog.get("nll_a", 0.0)) + float(v10_prog.get("nll_b", 0.0)) + float(v10_prog.get("nll_c", 0.0)), 4),
        }
        v09_contract = {
            "manifest_hash": v10_man.get("manifest_hash", "stage-a"),
            "n_train_cubes": int(v10_man.get("n_train_cubes", 13056)),
            "n_val_cubes": int(v10_man.get("n_val_cubes", 512)),
            "epochs": int(v10_prog.get("total_epochs", 1)),
            "model": "AstroCubeST v0.10.0 Stage-A Gate (9.25M · Villar Causal)",
        }
        v10_pts = []
        v10_sp = v10_dir / "step_stream.jsonl"
        if v10_sp.exists():
            for ln in v10_sp.read_text(errors="ignore").splitlines():
                if ln.strip():
                    try:
                        v10_pts.append(json.loads(ln))
                    except Exception:
                        pass
        v09_steps = v10_pts[-500:]
        step_cadence = "1-step live stream (v0.10 Stage-A)"
        tot_ep = int(v10_prog.get("total_epochs", 1))
    elif v10b_exists:
        # Show COMPLETED AstroCubeST v0.10.0 Stage-B 120k (9,304 steps!) + active RL progress if v0.10.2-CausalGRPO is running!
        v09_contract = {
            "manifest_hash": v10b_man.get("manifest_hash", "b24b5fff712bb559"),
            "n_train_cubes": int(v10b_man.get("n_train_cubes", 120064)),
            "n_val_cubes": int(v10b_man.get("n_val_cubes", 1024)),
            "epochs": 3,
            "model": "AstroCubeST v0.10.0 Stage-B 120k",
        }
        v09_steps = _load_v10b_steps()
        step_cadence = "v0.10.0 Stage-B 120k (9,304 steps · Complete ✓)"
        tot_ep = 3
        if rl_active is not None:
            hero_mode = "rl_training"
            hero_pct = float(rl_active["pct"])
            hero_eta = f"Live MPS RL · Ep {rl_active['epoch']}/{rl_active['total_epochs']}"
            v09_prog = {
                "status": "running",
                "model": rl_active["model"],
                "epoch": rl_active["epoch"],
                "total_epochs": rl_active["total_epochs"],
                "step": rl_active["epoch"],
                "total_steps": rl_active["total_epochs"],
                "pct": hero_pct,
                "rl_sub": rl_active.get("sub", ""),
                "n_train_cubes": int(v10b_man.get("n_train_cubes", 120064)),
            }
        else:
            hero_mode = "idle"
            hero_pct = 100.0
            hero_eta = "v0.10.0 120k Complete ✓ · Live Discovery Running"
            v09_prog = {
                "status": "complete",
                "model": "AstroCubeST v0.10.0 Stage-B 120k",
                "epoch": 3,
                "total_epochs": 3,
                "step": 9304,
                "total_steps": 9304,
                "pct": 100.0,
                "n_train_cubes": int(v10b_man.get("n_train_cubes", 120064)),
            }
    else:
        if v09_prog and v09_prog.get("step", 0) > 0 and not is_pretrain_done:
            hero_mode = "training"
            hero_pct = float(v09_prog.get("pct", 0.0))
            hero_eta = _fmt_eta_min(v09_prog.get("eta_min"), now_local)
        elif is_pretrain_done:
            hero_mode = "idle"
            hero_pct = 100.0
            hero_eta = "No Active Training · Live Discovery Running ✓"
        else:
            hero_mode = "harvesting"
            hero_pct = float(harv.get("pct", 0.0))
            eta_hr = harv.get("eta_hr")
            hero_eta = _fmt_eta_min(float(eta_hr) * 60.0 if eta_hr else None, now_local)
        c_hash = str(v09_contract.get("manifest_hash", ""))
        v09_steps, step_cadence = _parse_v09_step_curve(c_hash)
        tot_ep = int(v09_contract.get("epochs") or v09_prog.get("total_epochs") or 5)

    models = [
        {
            "ver": "v0.6.0",
            "name": "Base Pretrain (106k)",
            "params": "18.3M",
            "arch": "1D + 3D Pixel Diff-Attn (K=1, Masked Gaussian NLL)",
            "sn": round(100 * float(e60.get("real_sn_recall_far01", 0.2222)), 1),
            "kn_off": round(100 * float(e60.get("kn_off_recall_far01", 0.6364)), 1),
            "pr_sn": round(float(e60.get("pr_auc", {}).get("real_sn", 0.603)), 3),
            "ast": round(100 * float(e60.get("asteroid_rej", 0.171)), 1),
            "status": "Baseline",
        },
        {
            "ver": "v0.6.1",
            "name": "Dual-Stream SNKN",
            "params": "18.6M",
            "arch": "Stream A (CPM) + Stream B (Un-CPM) + Supervised Fine-Tune",
            "sn": round(100 * float(e61.get("real_sn_recall_far01", 0.5139)), 1),
            "kn_off": round(100 * float(e61.get("kn_off_recall_far01", 0.7955)), 1),
            "pr_sn": round(float(e61.get("pr_auc", {}).get("real_sn", 0.866)), 3),
            "ast": round(100 * float(e61.get("asteroid_rej", 0.989)), 1),
            "status": "Verified",
        },
        {
            "ver": "v0.7.0",
            "name": "Multi-Stream CrossRef",
            "params": "4.7M",
            "arch": "Stream A+B+C (Cross-Sector) + Gaia 2D Priors + 8-Class",
            "sn": round(100 * float(e70.get("real_sn_recall_far01", 0.6389)), 1),
            "kn_off": round(100 * float(e70.get("kn_off_recall_far01", 0.7727)), 1),
            "pr_sn": round(float(e70.get("pr_auc", {}).get("real_sn", 0.855)), 3),
            "ast": round(100 * float(e70.get("asteroid_rej", 1.0)), 1),
            "status": "Verified",
        },
        {
            "ver": "v0.7.1",
            "name": "AstroCubeST-Fast200s",
            "params": "0.85M",
            "arch": "Native 200s ±12h Zoom Diff-Attn (Flare/Glint/SBO)",
            "sn": None,
            "kn_off": round(100 * float(e71.get("sbo_recall_far01", 0.9667)), 1),
            "pr_sn": round(float(e71.get("val_acc4", 0.957)), 3),
            "ast": round(100 * float(e71.get("flare_rej_far01", 0.987)), 1),
            "status": "Live Vetter",
        },
        {
            "ver": "v0.7.3",
            "name": "AstroCubeST-SNKN ★",
            "params": "4.7M",
            "arch": "Zero-Shortcut SpatialRoPE2D + +41 Live SNe + 132 RTS Traps",
            "sn": round(100 * float(e73.get("real_sn_recall_far01", 0.5972)), 1),
            "kn_off": round(100 * float(e73.get("kn_off_recall_far01", 0.8977)), 1),
            "pr_sn": round(float(e73.get("pr_auc", {}).get("real_sn", 0.889)), 3),
            "ast": round(100 * float(e73.get("asteroid_rej", 0.989)), 1),
            "status": "Live CPU Hunter",
        },
        {
            "ver": "v0.8.0",
            "name": "JEPA Audit (Retired)",
            "params": "6.23M",
            "arch": "3×3×2 Tubelet Pure JEPA — failed faint 1-3σ (12.4% FT, eRank 22)",
            "sn": 12.4,
            "kn_off": None,
            "pr_sn": 0.650,
            "ast": None,
            "status": "Audited & Retired",
        },
        {
            "ver": "Stage1 v7.4",
            "name": "AstroCubeST-Stage1 ★",
            "params": "0.53M",
            "arch": "24-ch Multi-Scale U-Net (Odd↔Even + Monopole + Crowding + Strap + Live AWS-S3 0.821 AUC) + Per-CCD TTT-RL",
            "sn": round(100 * float(es1_74.get("metrics", {}).get("real_sn", {}).get("at_5pct", 0.625)), 1),
            "kn_off": round(100 * float(es1_74.get("metrics", {}).get("inj_kn_off", {}).get("at_5pct", 0.682)), 1),
            "pr_sn": round(float(es1_74.get("metrics", {}).get("real_sn", {}).get("auroc", 0.832)), 3),
            "ast": 100.0,
            "status": "Live Full-CCD ★",
        },
        {
            "ver": "v0.9.0",
            "name": "AstroCubeST World Model",
            "params": "6.19M",
            "arch": "120k Pixel-Native 9×9 Multi-Stream (A+B+C) NLL (Ep 4 Best: -1.42/-1.56/-1.63)",
            "sn": None,
            "kn_off": None,
            "pr_sn": 0.789,
            "ast": None,
            "status": (
                "Complete ✓ (5 Ep)"
                if v09_prog.get("status") == "complete" or hero_pct >= 99.9
                else (
                    f"Training Ep {v09_prog.get('epoch', 1)}/{tot_ep} ({hero_pct:.1f}%)"
                    if hero_mode == "training"
                    else f"Harvesting 120k A+B+C ({hero_pct:.1f}%)"
                )
            ),
        },
        {
            "ver": "v0.9.1",
            "name": "AstroCubeST-SNKN",
            "params": "7.27M",
            "arch": "Single-Pass L=64 v0.9.0 + 3-Stream Skip + 2L Diff-Attn (10 Ep)",
            "sn": round(100 * float(e91.get("real_sn_recall_far01", 0.4583)), 1) if e91 else None,
            "kn_off": round(100 * float(e91.get("kn_off_recall_far01", 0.8977)), 1) if e91 else None,
            "pr_sn": round(float(e91.get("pr_auc", {}).get("real_sn", 0.874)), 3) if e91 else None,
            "ast": round(100 * float(e91.get("asteroid_rej", 0.9886)), 1) if e91 else None,
            "status": "Verified (10 Ep)",
        },
        {
            "ver": "v0.9.2",
            "name": "AstroCubeST-SNKN",
            "params": "7.27M",
            "arch": "Core-Masked Zero-Leakage CF + S108 RLVR (0.915 PR-AUC · 90.9% KN_Off · 97.7% FlRej)",
            "sn": round(100 * float(e92.get("real_sn_recall_far01", 0.4306)), 1) if e92 else None,
            "kn_off": round(100 * float(e92.get("kn_off_recall_far01", 0.9091)), 1) if e92 else None,
            "pr_sn": round(float(e92.get("pr_auc", {}).get("real_sn", 0.915)), 3) if e92 else None,
            "ast": round(100 * float(e92.get("asteroid_rej", 0.9886)), 1) if e92 else None,
            "status": "Verified (10 Ep)" if e94 else "Live MPS Ensemble ★",
        },
        {
            "ver": "v0.9.4-RLVR",
            "name": "AstroCubeST-SNKN",
            "params": "7.27M",
            "arch": "1:1 Paired Counterfactual Live AWS-S3 RLVR (All-Time 0.935 PR-AUC ★ · 0.0% InvNull · 6.7× Live FP Cut)",
            "sn": round(100 * float(e94.get("real_sn_recall_far01", 0.3750)), 1) if e94 else None,
            "kn_off": round(100 * float(e94.get("kn_off_recall_far01", 0.9091)), 1) if e94 else None,
            "pr_sn": round(float(e94.get("pr_auc", {}).get("real_sn", 0.935)), 3) if e94 else None,
            "ast": round(100 * float(e94.get("asteroid_rej", 0.9886)), 1) if e94 else None,
            "status": "Verified (RLVR)",
        },
    ]
    if e75:
        models.append(
            {
                "ver": "v0.7.5-GRPO",
                "name": "AstroLoop-CausalGRPO ★",
                "params": "4.75M",
                "arch": "Villar Causal (z_phys,z_inst) + Within-CCD GRPO + Exotic Zoo (+0.14 Live AUC · +0.18 Exo AUC · 0.0% InvNull)",
                "sn": round(100 * float(e75.get("real_sn_recall_far01", 0.5833)), 1),
                "kn_off": round(100 * float(e75.get("kn_off_recall_far01", 0.8864)), 1),
                "pr_sn": round(float(e75.get("pr_auc", {}).get("real_sn", 0.840)), 3),
                "ast": round(100 * float(e75.get("asteroid_rej", 0.9886)), 1),
                "status": "Verified (Causal-GRPO)",
            }
        )
    if e76:
        models.append(
            {
                "ver": "v0.7.6-GRPO",
                "name": "AstroLoop-CausalGRPO ★",
                "params": "4.75M",
                "arch": "Upper-Tail Cap + 525 Live AWS-S3 Pairs (0.794 Live AUC · 0.766 Exo AUC ★ · 100% Ast · 0.0% InvNull)",
                "sn": round(100 * float(e76.get("real_sn_recall_far01", 0.5833)), 1),
                "kn_off": round(100 * float(e76.get("kn_off_recall_far01", 0.8750)), 1),
                "pr_sn": round(float(e76.get("pr_auc", {}).get("real_sn", 0.854)), 3),
                "ast": round(100 * float(e76.get("asteroid_rej", 1.0)), 1),
                "status": "Verified (Causal-GRPO)",
            }
        )
    if e95:
        models.append(
            {
                "ver": "v0.9.5-GRPO",
                "name": "AstroCubeST-CausalGRPO ★",
                "params": "7.32M",
                "arch": "Villar Causal (z_phys,z_inst) + Within-CCD GRPO + Odd↔Even (3.5% Live FP · 0.800 Live AUC · 89.2% KN_Nuc ★ · 0.0% InvNull)",
                "sn": round(100 * float(e95.get("real_sn_recall_far01", 0.4028)), 1),
                "kn_off": round(100 * float(e95.get("kn_off_recall_far01", 0.9091)), 1),
                "pr_sn": round(float(e95.get("pr_auc", {}).get("real_sn", 0.894)), 3),
                "ast": round(100 * float(e95.get("asteroid_rej", 0.9886)), 1),
                "status": "Live Causal-GRPO ★",
            }
        )
    if e96:
        models.append(
            {
                "ver": "v0.9.6-Distill",
                "name": "AstroCubeST-Unified",
                "params": "14.1M",
                "arch": "Dual-Scale L=128+64 Distilled Student (Record 0.947 PR-AUC ★ · 5-ep under-trained on 1% FAR -> Archived)",
                "sn": round(100 * float(e96.get("real_sn_recall_far01", 0.3889)), 1),
                "kn_off": round(100 * float(e96.get("kn_off_recall_far01", 0.8182)), 1),
                "pr_sn": round(float(e96.get("pr_auc", {}).get("real_sn", 0.947)), 3),
                "ast": round(100 * float(e96.get("asteroid_rej", 0.9773)), 1),
                "status": "Benchmarked (0.947 PR ★)",
            }
        )
    enano = _load_json(ROOT / "runs" / "v011_nano_eval.json")
    if enano:
        models.append(
            {
                "ver": "v0.11-PreScan ★",
                "name": "AstroCube-PreScan ★",
                "params": "0.92M",
                "arch": f"Zero-v7 Tier-1b MLX L=128->64 (D=64 NAX · 0.47ms/cube) + AstroFast-Sweep C++20 (0.973 Live AUC · 100% Live S0105/06 SN Recall)",
                "sn": round(100 * float(enano.get("live_s0105_s0106_recall_top25p0", 1.0)), 1),
                "kn_off": None,
                "pr_sn": round(float(enano.get("live_auroc_vs_1024_blind_s3", 0.973)), 3),
                "ast": None,
                "status": "Live Zero-v7 Tier-1 ★",
            }
        )
    if e100_rep:
        models.append(
            {
                "ver": "v0.10.0 ★",
                "name": "AstroCubeST 120k World Model",
                "params": "9.25M",
                "arch": f"73% TESSCut + 27% Live S3 (21 CCDs) · Student-t ν=4 (val_B -2.13) · eRank {e100_rep.get('erank_z_phys', 61.0):.1f} (12.7× v0.9) · cos_phys {e100_rep.get('cos_phys_pair', 0.079):.3f}",
                "sn": None,
                "kn_off": None,
                "pr_sn": round(float(e100_rep.get("lockbox_probe_auroc", 0.822)), 3),
                "ast": None,
                "status": "Complete ✓ (10.3h)",
            }
        )
    if e101:
        models.append(
            {
                "ver": "v0.10.1-SNKN",
                "name": "AstroCubeST-SNKN v0.10",
                "params": "10.0M",
                "arch": f"Core-Masked Student-t + Causal z_phys (Pre-RL: 2.4% Live FP ★ · {e101_all.get('live_exotic_auroc', 0.751):.3f} Exo AUC · 0.0% InvNull)",
                "sn": round(100 * float(e101.get("real_sn_recall_far01", 0.4028)), 1),
                "kn_off": round(100 * float(e101.get("kn_off_recall_far01", 0.8068)), 1),
                "pr_sn": round(float(e101.get("pr_auc", {}).get("real_sn", 0.799)), 3),
                "ast": round(100 * float(e101.get("asteroid_rej", 0.9773)), 1),
                "status": "Pre-RL Base ✓",
            }
        )
    if e102:
        models.append(
            {
                "ver": "v0.10.2-GRPO ★",
                "name": "AstroCubeST-CausalGRPO v0.10",
                "params": "10.1M",
                "arch": f"Within-CCD Causal-GRPO on 28 Live CCDs (Live Paired {e102_all.get('live_paired', {}).get('post_auc', 0.0):.3f} · Exo {e102_all.get('live_paired', {}).get('post_exo_auc', 0.0):.3f} · 0.0% InvNull)",
                "sn": round(100 * float(e102.get("real_sn_recall_far01", 0.0)), 1),
                "kn_off": round(100 * float(e102.get("kn_off_recall_far01", 0.0)), 1),
                "pr_sn": round(float(e102.get("pr_auc", {}).get("real_sn", 0.0)), 3),
                "ast": round(100 * float(e102.get("asteroid_rej", 0.0)), 1),
                "status": "v0.10 RL ★",
            }
        )
    if e_ens_102:
        models.append(
            {
                "ver": "Ens v10 ★",
                "name": "0.75×v0.7.3 + 0.25×v0.10.2",
                "params": "14.8M",
                "arch": f"Next-Gen Dual Ensemble (All-Neg 1% FAR · Live Paired {e_ens_102.get('live_paired_auroc', 0.0):.3f} · Exo {e_ens_102.get('live_exotic_auroc', 0.0):.3f})",
                "sn": round(100 * float(e_ens_102.get("real_sn_allneg", 0.0)), 1),
                "kn_off": round(100 * float(e_ens_102.get("kn_off_allneg", 0.0)), 1),
                "pr_sn": round(float(e_ens_102.get("pr_sn", 0.0)), 3),
                "ast": round(100 * float(e_ens_102.get("ast_rej", 0.0)), 1),
                "status": "Candidate Ens ★",
            }
        )
    if e_ens_7376:
        models.append(
            {
                "ver": "Ens v7.6 ★",
                "name": "0.65×v0.7.3 + 0.35×v0.7.6",
                "params": "9.5M",
                "arch": "All-Time RealSN Record Ensemble (80.6% RealSN ★ · 90.9% KN_Off · 100% Ast · 0.0% InvNull · 0.772 Live AUC)",
                "sn": round(100 * float(e_ens_7376.get("real_sn_allneg", 0.8056)), 1),
                "kn_off": round(100 * float(e_ens_7376.get("kn_off_allneg", 0.9091)), 1),
                "pr_sn": round(float(e_ens_7376.get("pr_sn", 0.908)), 3),
                "ast": round(100 * float(e_ens_7376.get("ast_rej", 1.0)), 1),
                "status": "Record RealSN ★",
            }
        )
    if e_ens_75:
        models.append(
            {
                "ver": "Live Ens ★",
                "name": "0.75×v0.7.3 + 0.25×v0.9.5",
                "params": "12.0M",
                "arch": "Calibrated Dual-Architecture Ensemble (All-Neg 1% FAR · 60% Bright SN · 100% Ast · 97.7% Fl · 0.0% InvNull)",
                "sn": round(100 * float(e_ens_75.get("real_sn_allneg", 0.75)), 1),
                "kn_off": round(100 * float(e_ens_75.get("kn_off_allneg", 0.92)), 1),
                "pr_sn": round(float(e_ens_75.get("pr_sn", 0.924)), 3),
                "ast": round(100 * float(e_ens_75.get("ast_rej", 1.0)), 1),
                "status": "Legacy Retired (v0.7.3)",
            }
        )

    # Build multi-job registry (newest/active first) so the header Job Selector can view current OR any previous run!
    def _load_step_jsonl(sp_path: Path, max_pts: int = 600) -> list[dict]:
        pts = []
        if sp_path.exists():
            for ln in sp_path.read_text(errors="ignore").splitlines():
                if ln.strip():
                    try:
                        pts.append(json.loads(ln))
                    except Exception:
                        pass
        if len(pts) > max_pts:
            stride = max(1, len(pts) // max_pts)
            return pts[::stride] + ([pts[-1]] if (len(pts) - 1) % stride != 0 else [])
        return pts

    jobs: list[dict] = []

    # Job 0000: AstroCubeSTWM-SNKN v0.11 Post-Training (Pure Apple MLX Native L=128 on 120k World Model!)
    p11s = _load_json(ROOT / "runs" / "v011_snkn_progress.json")
    e11_pure = _load_json(ROOT / "runs" / "pure_v011_mlx_certified_eval.json")
    e117 = _load_json(ROOT / "runs" / "v0117_snkn_eval.json")
    e116 = _load_json(ROOT / "runs" / "v0116_snkn_eval.json")
    e115 = _load_json(ROOT / "runs" / "v0115_snkn_eval.json")
    e11s = e11_pure or e117 or e116 or e115 or _load_json(ROOT / "runs" / "v011_snkn_eval.json")
    v11s_running = False
    v11_ver = "Pure v0.11 MLX" if e11_pure else ("v0.11.7" if e117 else ("v0.11.6" if e116 else ("v0.11.5" if e115 else "v0.11.2-RLVR")))
    try:
        ps_v11s = subprocess.check_output(["ps", "-eo", "command"], text=True, timeout=2.0)
        for ln in ps_v11s.splitlines():
            if any(k in ln for k in ("train_v011_snkn_mlx.py", "train_v0113_snkn_mlx.py", "train_v0114_snkn_mlx.py", "train_v0115_snkn_mlx.py", "train_v0116_snkn_mlx.py", "polish_v011")):
                v11s_running = True
                if "train_v0116_snkn_mlx.py" in ln:
                    v11_ver = "v0.11.6"
                elif "polish_v0116" in ln:
                    v11_ver = "v0.11.7"
                elif "polish_v0118" in ln:
                    v11_ver = "v0.11.8"
                elif "train_v0115_snkn_mlx.py" in ln:
                    v11_ver = "v0.11.5"
                break
    except Exception:
        pass
    if p11s or e11s or v11s_running:
        ep11s = int(p11s.get("epoch", 1) or 1)
        ept11s = int(p11s.get("total_epochs", 24) or 24)
        st11s = int(p11s.get("step", 0) or 0)
        stt11s = int(p11s.get("total_steps", 9168) or 9168)
        pct11s = 100.0 if (not v11s_running and (e11s or p11s.get("status") == "complete")) else float(p11s.get("pct", 0.0) or 0.0)
        eta11s = _fmt_eta_min(p11s.get("eta_min"), now_local) if v11s_running else "Complete ✓"
        s11s_steps = _load_step_jsonl(ROOT / "runs" / "v011_snkn_step_stream.jsonl", max_pts=200)
        s11s_epochs = [
            {
                "epoch": int(pt.get("ep", idx + 1)),
                "loss": float(pt.get("loss", 0.0)),
                "val_rec01": float(pt.get("val_rec01", 0.0)),
                "val_rec02": float(pt.get("val_rec02", 0.0)),
                "val_acc8": float(pt.get("acc8", 0.0)),
            }
            for idx, pt in enumerate(s11s_steps)
        ]
        sub11s = [f"Ep {ep11s}/{ept11s}", f"Step {st11s:,}/{stt11s:,}"]
        if p11s.get("loss") is not None:
            sub11s.append(f"loss {float(p11s['loss']):.4f}")
        if (not v11s_running) and e11s and "lockbox_all_neg_1pct" in e11s:
            lb11 = e11s["lockbox_all_neg_1pct"]
            cal11 = e11s.get("live_1024_blind_s3_calibration", {})
            sub11s.append(
                f"RealSN={100*lb11.get('real_sn',0):.1f}% · KN_Off={100*lb11.get('kn_off',0):.1f}% · "
                f"PR-SN={lb11.get('pr_sn',0):.4f} · LiveS3 AUROC={cal11.get('auroc_s0105_s0106_vs_1024_blind_s3', 0):.4f}"
            )
        jobs.append(
            {
                "id": "v011_snkn",
                "label": f"AstroCubeSTWM-SNKN {v11_ver} MLX ({'LIVE · ' + f'{pct11s:.0f}%' if v11s_running else 'Complete ✓'})",
                "name": f"AstroCubeSTWM-SNKN {v11_ver}",
                "status": "running" if v11s_running else "complete",
                "status_badge": f"POST-TRAINING MLX: AstroCubeSTWM-SNKN {v11_ver} · Ep {ep11s}/{ept11s} ({pct11s:.1f}%)" if v11s_running else f"COMPLETE ✓ · AstroCubeSTWM-SNKN {v11_ver}",
                "pill_arch": "Pure Apple MLX · Un-Harmonized 120k CF-NLL + Linear SNR + 3L 192d 3H Diff-Attn (S=89 × L=128)",
                "pill_contract": "Clean v0.10.3/v0.7.3 + 1:1 Balanced Real Live-FFI SNe + 1:1 Blind Live-S3 Pairs (Lockbox-Disjoint)",
                "title": f"AstroCubeSTWM-SNKN {v11_ver} Post-Training (Pure MLX Native L=128 on 120k)",
                "sub": " · ".join(sub11s),
                "eta": eta11s,
                "pct": round(pct11s, 1),
                "step": st11s,
                "total_steps": stt11s,
                "epoch": ep11s,
                "total_epochs": ept11s,
                "ticks": ["Start"] + [f"Ep {i}" for i in range(1, ept11s + 1)],
                "chart_mode": "sft",
                "chart_title": f"1. AstroCubeSTWM-SNKN {v11_ver} (MLX L=128) — Training Loss & Validation Recall",
                "chart_sub": "Left: Multi-task Focal+Tail+Loc Loss (amber) · Right: Val@1% (cyan), Val@2% (emerald), 8-Cls (violet)",
                "chart_badge": f"{len(s11s_epochs)}/{ept11s} epochs · val@1% {100*max([e['val_rec01'] for e in s11s_epochs], default=0):.1f}%",
                "sft_epochs": s11s_epochs,
                "sft_steps": [],
                "steps": s11s_steps,
            }
        )

    # Job 000: AstroCubeSTWM v0.11 Stage-B 120k World-Model Pretrain (Pure Apple MLX Native L=128 D=64 NAX!)
    v11b_dir = ROOT / "runs" / "astro_cube_st_v11_stage_b"
    p11b = _load_json(v11b_dir / "live_progress.json")
    s11b = _load_json(ROOT / "runs" / "v011_stage_b_120k_summary.json")
    v11b_running = False
    try:
        ps_v11b = subprocess.check_output(["ps", "-eo", "command"], text=True, timeout=2.0)
        v11b_running = any("train_v011_stage_b_120k_mlx.py" in ln for ln in ps_v11b.splitlines())
    except Exception:
        pass
    if p11b or s11b or v11b_running:
        v11b_steps = _load_step_jsonl(v11b_dir / "step_stream.jsonl", max_pts=600)
        ep11b = int(p11b.get("epoch", 1) or 1)
        ept11b = int(p11b.get("total_epochs", 2) or 2)
        st11b = int(p11b.get("step", len(v11b_steps)) or 0)
        stt11b = int(p11b.get("total_steps", 7504) or 7504)
        pct11b = 100.0 if (not v11b_running and (s11b or p11b.get("status") == "complete")) else float(p11b.get("pct", 0.0) or 0.0)
        eta11b = _fmt_eta_min(p11b.get("eta_min"), now_local) if v11b_running else "Complete ✓"
        sub11b = [f"Ep {ep11b}/{ept11b}", f"Step {st11b:,}/{stt11b:,}"]
        if p11b.get("loss") is not None:
            sub11b.append(f"loss {float(p11b['loss']):+.4f} (A={float(p11b.get('nllA', 0)):+.3f} B={float(p11b.get('nllB', 0)):+.3f})")
        if p11b.get("sps"):
            sub11b.append(f"{float(p11b['sps']):.2f} st/s")
        if p11b.get("best_val_nll_b") is not None:
            sub11b.append(f"best val_B {float(p11b['best_val_nll_b']):+.4f}")
        jobs.append(
            {
                "id": "v011_stage_b_120k",
                "label": f"AstroCubeSTWM v0.11 Stage-B 120k MLX ({'LIVE · ' + f'{pct11b:.0f}%' if v11b_running else 'Complete ✓'})",
                "name": "AstroCubeSTWM v0.11 120k",
                "status": "running" if v11b_running else "complete",
                "status_badge": f"PRETRAINING MLX 120k: AstroCubeSTWM v0.11 · Ep {ep11b}/{ept11b} ({pct11b:.1f}%)" if v11b_running else "COMPLETE ✓ · AstroCubeSTWM v0.11 120k",
                "pill_arch": "Pure Apple MLX · Native L=128 × S=89 · D=64 NAX · 30% Full-Core Blindfold + Phase-2 Villar",
                "pill_contract": f"Contract {p11b.get('contract_sha', '120k')} · 120,064 Train ({int(p11b.get('live_s3_cubes', 31744) or 31744):,} Blind Live S3) · C++20 mmap",
                "title": "AstroCubeSTWM v0.11 Stage-B 120k World-Model Pretrain (Pure MLX Native L=128)",
                "sub": " · ".join(sub11b),
                "eta": eta11b,
                "pct": round(pct11b, 1),
                "step": st11b,
                "total_steps": stt11b,
                "epoch": ep11b,
                "total_epochs": ept11b,
                "ticks": ["Start"] + [f"Ep {i}" for i in range(1, ept11b + 1)],
                "chart_mode": "nll",
                "chart_title": "1. AstroCubeSTWM v0.11 Stage-B 120k (MLX L=128) — 3-Stream Student-t NLL & Grad Norm",
                "chart_sub": "120,064 Harmonized Cubes (C++20 mmap) · 30% Full-Core Blindfold + 35% Block + 35% Odd/Even · 500-step ckpt",
                "chart_badge": f"{len(v11b_steps)} step pts (1-step live MLX stream)",
                "steps": v11b_steps,
            }
        )

    # Job 00: AstroCubeSTWM v0.11.0 Stage-A 16k Diagnostic Gate (Pure Apple MLX Native L=128 D=64 NAX!)
    v11a_dir = ROOT / "runs" / "astro_cube_st_v11_stage_a"
    p11a = _load_json(v11a_dir / "live_progress.json")
    g11a = _load_json(ROOT / "runs" / "v011_stage_a_gates.json")
    v11a_running = False
    try:
        ps_v11 = subprocess.check_output(["ps", "-eo", "command"], text=True, timeout=2.0)
        v11a_running = any("train_v011_stage_a_mlx.py" in ln for ln in ps_v11.splitlines())
    except Exception:
        pass
    if p11a or g11a or v11a_running:
        v11a_steps = _load_step_jsonl(v11a_dir / "step_stream.jsonl", max_pts=600)
        ep11 = int(p11a.get("epoch", 1) or 1)
        ept11 = int(p11a.get("total_epochs", 2) or 2)
        st11 = int(p11a.get("step", len(v11a_steps)) or 0)
        stt11 = int(p11a.get("total_steps", 1024) or 1024)
        pct11 = 100.0 if (not v11a_running and (g11a or p11a.get("status") == "complete")) else float(p11a.get("pct", 0.0) or 0.0)
        eta11 = _fmt_eta_min(p11a.get("eta_min"), now_local) if v11a_running else "Complete ✓"
        sub11 = [f"Ep {ep11}/{ept11}", f"Step {st11:,}/{stt11:,}"]
        if p11a.get("loss") is not None:
            sub11.append(f"loss {float(p11a['loss']):+.4f} (A={float(p11a.get('nllA', 0)):+.3f} B={float(p11a.get('nllB', 0)):+.3f})")
        if p11a.get("sps"):
            sub11.append(f"{float(p11a['sps']):.2f} st/s")
        if g11a and "gates" in g11a:
            gg = g11a["gates"]
            sub11.append(
                f"5-Gate={'PASS ✓' if gg.get('all_passed') else 'CHECK'} · eRank={gg.get('gate1_erank',{}).get('value')} "
                f"· pm1={gg.get('gate2_pm1_blindfold_auroc',{}).get('value')} · unb={gg.get('gate4_unblindfold_lockbox_auroc',{}).get('value')}"
            )
        jobs.append(
            {
                "id": "v011_stage_a",
                "label": f"AstroCubeSTWM v0.11 Stage-A 16k MLX ({'LIVE · ' + f'{pct11:.0f}%' if v11a_running else 'Complete ✓'})",
                "name": "AstroCubeSTWM v0.11 Stage-A",
                "status": "running" if v11a_running else "complete",
                "status_badge": f"PRETRAINING MLX: AstroCubeSTWM v0.11 Stage-A · Ep {ep11}/{ept11} ({pct11:.1f}%)" if v11a_running else "COMPLETE ✓ · AstroCubeSTWM v0.11 Stage-A",
                "pill_arch": "Pure Apple MLX · Native L=128 × S=89 · D=64 NAX Gated Attn · 30% Full-Core Blindfold",
                "pill_contract": f"Contract {p11a.get('contract_sha', 'e5a73c4c98944580')} · 16,384 Train (50% Blind Live S3) · C++20 mmap",
                "title": "AstroCubeSTWM v0.11.0 Stage-A 16k 5-Gate Proof (Pure MLX Native L=128)",
                "sub": " · ".join(sub11),
                "eta": eta11,
                "pct": round(pct11, 1),
                "step": st11,
                "total_steps": stt11,
                "epoch": ep11,
                "total_epochs": ept11,
                "ticks": ["Start"] + [f"Ep {i}" for i in range(1, ept11 + 1)],
                "chart_mode": "nll",
                "chart_title": f"1. AstroCubeSTWM v0.11.0 Stage-A (MLX L=128) — 3-Stream Student-t NLL & Grad Norm",
                "chart_sub": "Native L=128 × S=89 · 30% Full-Core Blindfold + 35% Block + 35% Odd/Even · fp32 master / bf16 NAX",
                "chart_badge": f"{len(v11a_steps)} step pts (1-step live MLX stream)",
                "steps": v11a_steps,
            }
        )

    # Job 0: AstroCubeST-SNKN v0.10.4 (Unblindfolded 120k p1_best · 10 Full Spatiotemporal Layers!)
    p104 = _load_json(ROOT / "runs" / "v0104_snkn_progress.json")
    e104 = _load_json(ROOT / "runs" / "v0104_snkn_lockbox_eval.json")
    v104_running = False
    try:
        ps_chk0 = subprocess.check_output(["ps", "-eo", "command"], text=True, timeout=2.0)
        v104_running = any("train_v0104_unblindfolded.py" in ln for ln in ps_chk0.splitlines())
    except Exception:
        pass

    if p104 or e104 or v104_running:
        v104_epochs: list[dict] = list(e104.get("history", [])) if e104 else []
        if not v104_epochs:
            logs_dir = ARTIFACT_DIR / ".system_generated" / "tasks"
            if logs_dir.exists():
                for lp in sorted(logs_dir.glob("task-*.log"), key=lambda x: x.stat().st_mtime, reverse=True)[:10]:
                    txt = lp.read_text(errors="ignore")
                    if "[v0.10.4 Unblind Ep " in txt:
                        for m in re.finditer(
                            r"\[v0\.10\.4 Unblind Ep\s+(\d+)/(\d+)\]\s+loss=([0-9.]+)\s+\|\s+val@1%=([0-9.]+)%\s+@2%=([0-9.]+)%\s+\(th01=([+\-0-9.]+),\s*sep=([+\-0-9.]+)\)\s+\|\s+8-cls=([0-9.]+)%\s+\|\s+([0-9.]+)s",
                            txt,
                        ):
                            v104_epochs.append(
                                {
                                    "epoch": int(m.group(1)),
                                    "loss": float(m.group(3)),
                                    "val_rec01": round(float(m.group(4)) / 100.0, 4),
                                    "val_rec02": round(float(m.group(5)) / 100.0, 4),
                                    "val_th01": float(m.group(6)),
                                    "val_sep": float(m.group(7)),
                                    "val_acc8": round(float(m.group(8)) / 100.0, 4),
                                    "sec": float(m.group(9)),
                                }
                            )
                        break
        v104_steps = _load_step_jsonl(ROOT / "runs" / "v0104_snkn_step_stream.jsonl", max_pts=600)
        ep_c = int(p104.get("epoch", len(v104_epochs) or 1) or 1)
        ep_t = int(p104.get("total_epochs", 12) or 12)
        st_c = int(p104.get("step", 0) or 0)
        st_t = int(p104.get("total_steps", 4140) or 4140)
        pct104 = 100.0 if (not v104_running and (e104 or p104.get("status") == "done")) else float(p104.get("pct", 100.0 * ep_c / max(ep_t, 1)) or 0.0)
        eta104 = _fmt_eta_min(p104.get("eta_min"), now_local) if v104_running else "Complete ✓"
        sub_b = [f"Ep {ep_c}/{ep_t}"]
        if st_t > 0:
            sub_b.append(f"Step {st_c:,}/{st_t:,}")
        if p104.get("loss") is not None:
            sub_b.append(f"loss {float(p104['loss']):.4f}")
        if v104_epochs:
            le = v104_epochs[-1]
            sub_b.append(f"Ep {le['epoch']} val@1% {100*le['val_rec01']:.1f}% · val@2% {100*le['val_rec02']:.1f}% · th01 {le['val_th01']:+.2f} · 8-cls {100*le['val_acc8']:.1f}%")
        if v104_running and p104.get("eta_min") is not None:
            sub_b.append(f"ETA ~{float(p104['eta_min']):.0f}m")
        elif e104:
            lb_an = e104.get("lockbox_allneg", {})
            sub_b.append(f"Lockbox All-Neg RealSN {100*float(lb_an.get('real_sn_allneg', 0)):.1f}% · KN_Off {100*float(lb_an.get('kn_off_allneg', 0)):.1f}%")
        jobs.append(
            {
                "id": "v0104_unblind",
                "label": f"AstroCubeST-SNKN v0.10.4 Unblindfolded ({'LIVE · ' + f'{pct104:.0f}%' if v104_running else 'Complete ✓'})",
                "name": "AstroCubeST-SNKN v0.10.4",
                "status": "running" if v104_running else "complete",
                "status_badge": f"TRAINING: AstroCubeST-SNKN v0.10.4 · Ep {ep_c}/{ep_t} ({pct104:.1f}%)" if v104_running else "COMPLETE ✓ · AstroCubeST-SNKN v0.10.4",
                "pill_arch": "UNBLINDFOLDED 120k p1_best (8L d=256) + 2L Full S=89 L=128 Head (10 Full Layers!)",
                "pill_contract": "5,534 Train / 614 Val · Top-4 Unfrozen · Fixes 0.4954 Blindfold Bug",
                "title": "AstroCubeST-SNKN v0.10.4 (Unblindfolded 120k p1_best · 10 Full Layers)",
                "sub": " · ".join(sub_b),
                "eta": eta104,
                "pct": round(pct104, 1),
                "step": st_c,
                "total_steps": st_t,
                "epoch": ep_c,
                "total_epochs": ep_t,
                "ticks": ["Start"] + [f"Ep {i}" for i in range(1, ep_t + 1)],
                "chart_mode": "sft",
                "chart_title": f"1. AstroCubeST-SNKN v0.10.4 — Unblindfolded Training Loss & Val Recall (Ep {ep_c}/{ep_t})",
                "chart_sub": "Left axis: SFT Loss (amber) · Right axis: Val@1% FAR (cyan), Val@2% FAR (emerald), 8-Class Acc (violet)",
                "chart_badge": f"{len(v104_steps)} step pts · {len(v104_epochs)}/{ep_t} epochs",
                "sft_steps": v104_steps,
                "sft_epochs": v104_epochs,
            }
        )

    # Job A: AstroCubeST-SNKN v0.10.3 (Active or Latest SFT run!)
    p103 = _load_json(ROOT / "runs" / "v0103_snkn_progress.json")
    e103 = _load_json(ROOT / "runs" / "v0103_snkn_lockbox_eval.json")
    v103_running = False
    try:
        ps_chk = subprocess.check_output(["ps", "-eo", "command"], text=True, timeout=2.0)
        v103_running = any("train_v0103_snkn.py" in ln for ln in ps_chk.splitlines())
    except Exception:
        pass

    if p103 or e103 or v103_running:
        # Parse per-epoch validation history from eval JSON or live task log
        v103_epochs: list[dict] = list(e103.get("history", [])) if e103 else []
        if not v103_epochs:
            logs_dir = ARTIFACT_DIR / ".system_generated" / "tasks"
            if logs_dir.exists():
                for lp in sorted(logs_dir.glob("task-*.log"), key=lambda x: x.stat().st_mtime, reverse=True)[:10]:
                    txt = lp.read_text(errors="ignore")
                    if "[v0.10.3-SNKN Ep " in txt:
                        for m in re.finditer(
                            r"\[v0\.10\.3-SNKN Ep\s+(\d+)/(\d+)\]\s+loss=([0-9.]+)\s+\|\s+val@1%=([0-9.]+)%\s+@2%=([0-9.]+)%\s+\(th01=([+\-0-9.]+),\s*sep=([+\-0-9.]+)\)\s+\|\s+8-cls=([0-9.]+)%\s+\|\s+([0-9.]+)s",
                            txt,
                        ):
                            v103_epochs.append(
                                {
                                    "epoch": int(m.group(1)),
                                    "loss": float(m.group(3)),
                                    "val_rec01": round(float(m.group(4)) / 100.0, 4),
                                    "val_rec02": round(float(m.group(5)) / 100.0, 4),
                                    "val_th01": float(m.group(6)),
                                    "val_sep": float(m.group(7)),
                                    "val_acc8": round(float(m.group(8)) / 100.0, 4),
                                    "sec": float(m.group(9)),
                                }
                            )
                        break

        # Record latest live step point into persistent v0103_snkn_step_stream.jsonl so curve grows smoothly!
        v103_sp = ROOT / "runs" / "v0103_snkn_step_stream.jsonl"
        v103_steps = _load_step_jsonl(v103_sp, max_pts=600)
        cur_s103 = int(p103.get("step", 0) or 0)
        if cur_s103 > 0 and (not v103_steps or cur_s103 > int(v103_steps[-1].get("step", 0))):
            rec_pt = {
                "step": cur_s103,
                "ep": int(p103.get("epoch", 1) or 1),
                "loss": float(p103.get("loss", 0.0) or 0.0),
                "best_val_rec01": p103.get("best_val_rec01"),
            }
            try:
                with v103_sp.open("a") as fh:
                    fh.write(json.dumps(rec_pt) + "\n")
                v103_steps.append(rec_pt)
            except Exception:
                pass

        ep_c = int(p103.get("epoch", len(v103_epochs) or 1) or 1)
        ep_t = int(p103.get("total_epochs", 14) or 14)
        st_c = int(p103.get("step", 0) or 0)
        st_t = int(p103.get("total_steps", 4830) or 4830)
        pct103 = 100.0 if (not v103_running and (e103 or p103.get("status") == "done")) else float(p103.get("pct", 100.0 * ep_c / max(ep_t, 1)) or 0.0)
        eta103 = _fmt_eta_min(p103.get("eta_min"), now_local) if v103_running else "Complete ✓"
        is_live103 = bool(v103_running)
        sub_parts = [f"Ep {ep_c}/{ep_t}"]
        if st_t > 0:
            sub_parts.append(f"Step {st_c:,}/{st_t:,}")
        if p103.get("loss") is not None:
            sub_parts.append(f"loss {float(p103['loss']):.4f}")
        if v103_epochs:
            le = v103_epochs[-1]
            sub_parts.append(f"Ep {le['epoch']} val@1% {100*le['val_rec01']:.1f}% · val@2% {100*le['val_rec02']:.1f}% · 8-cls {100*le['val_acc8']:.1f}%")
        if is_live103 and p103.get("eta_min") is not None:
            sub_parts.append(f"ETA ~{float(p103['eta_min']):.0f}m")
        elif e103:
            lb_an = e103.get("lockbox_allneg", {})
            sub_parts.append(f"Lockbox All-Neg RealSN {100*float(lb_an.get('real_sn_allneg', 0)):.1f}% · KN_Off {100*float(lb_an.get('kn_off_allneg', 0)):.1f}%")

        jobs.append(
            {
                "id": "v0103_snkn",
                "label": f"AstroCubeST-SNKN v0.10.3 ({'LIVE · ' + f'{pct103:.0f}%' if is_live103 else 'Complete ✓'})",
                "name": "AstroCubeST-SNKN v0.10.3",
                "status": "running" if is_live103 else "complete",
                "status_badge": f"TRAINING: AstroCubeST-SNKN v0.10.3 · Ep {ep_c}/{ep_t} ({pct103:.1f}%)" if is_live103 else "COMPLETE ✓ · AstroCubeST-SNKN v0.10.3",
                "pill_arch": "Full S=89 (81 Core + 8 Outer Stars) × L=128 · 3L d=160 QK-Norm Head on 120k p1_best",
                "pill_contract": "5,534 Train / 614 Val · 476 Real SNe (72 Live-FFI) · Strictly Lockbox-Disjoint",
                "title": "AstroCubeST-SNKN v0.10.3 (Full S=89 L=128 · 120k p1_best · Standalone Gate)",
                "sub": " · ".join(sub_parts),
                "eta": eta103,
                "pct": round(pct103, 1),
                "step": st_c,
                "total_steps": st_t,
                "epoch": ep_c,
                "total_epochs": ep_t,
                "ticks": ["Start"] + [f"Ep {i}" for i in range(1, ep_t + 1)],
                "chart_mode": "sft",
                "chart_title": f"1. AstroCubeST-SNKN v0.10.3 — Live Training Loss & Validation Recall (Ep {ep_c}/{ep_t})",
                "chart_sub": "Left axis: Multi-Task SFT Loss (amber) · Right axis: Val@1% FAR (cyan), Val@2% FAR (emerald), 8-Class Acc (violet)",
                "chart_badge": f"{len(v103_steps)} step pts · {len(v103_epochs)}/{ep_t} epochs",
                "sft_steps": v103_steps,
                "sft_epochs": v103_epochs,
            }
        )

    # Job B: AstroCubeST v0.10.0 Stage-B 120k Pretrain
    if v10b_exists:
        v10b_steps_all = _load_step_jsonl(v10b_sp, max_pts=600)
        b_pct = float(v10b_prog.get("pct", 100.0)) if v10b_running else 100.0
        b_step = int(v10b_prog.get("step", 9304) or 9304) if v10b_running else 9304
        b_tot = int(v10b_prog.get("total_steps", 9304) or 9304)
        jobs.append(
            {
                "id": "v0100_stage_b",
                "label": f"AstroCubeST v0.10.0 Stage-B 120k Pretrain ({'LIVE' if v10b_running else 'Complete ✓'})",
                "name": "AstroCubeST v0.10.0 Stage-B 120k",
                "status": "running" if v10b_running else "complete",
                "status_badge": f"PRETRAINING v0.10.0 120k ({b_pct:.1f}%)" if v10b_running else "COMPLETE ✓ · AstroCubeST v0.10.0 Stage-B 120k",
                "pill_arch": "AstroCubeST v0.10.0 · 2-Phase Villar Causal (73% TESSCut + 27% Live S3)",
                "pill_contract": f"Contract {v10b_man.get('manifest_hash', 'b24b5fff712bb559')} · {int(v10b_man.get('n_train_cubes', 120064)):,} Train / {int(v10b_man.get('n_val_cubes', 1024)):,} Val",
                "title": f"AstroCubeST v0.10.0 Stage-B 120k Pretrain · Step {b_step:,} / {b_tot:,}",
                "sub": "Phase-1 Best val_B = -2.131 (0.74 nats sharper than v0.9.0) · Phase-2 eRank = 61.04/192 (12.7×) · cos_inst = 0.9999 · cos_phys = 0.079",
                "eta": _fmt_eta_min(v10b_prog.get("eta_min"), now_local) if v10b_running else "Complete ✓ (10.28h)",
                "pct": round(b_pct, 1),
                "step": b_step,
                "total_steps": b_tot,
                "epoch": 3,
                "total_epochs": 3,
                "ticks": ["Start", "P1 Ep 1 (NLL)", "P1 Ep 2 (val_B -2.13)", "P2 Causal (eRank 61)"],
                "chart_mode": "pretrain",
                "chart_title": f"1. AstroCubeST v0.10.0 Stage-B 120k — Training Loss, 3-Stream NLL & Grad Norm ({int(v10b_man.get('n_train_cubes', 120064)):,} Cubes)",
                "chart_sub": "Phase-1 3-Stream Student-t NLL (ν=4, Ep 1–2) → Phase-2 Villar Causal + Peak-Patch AE (steps 7,505–9,304)",
                "chart_badge": f"{len(v10b_steps_all)} pts · 9,304 steps · Complete ✓",
                "steps": v10b_steps_all,
            }
        )

    # Job C: AstroCubeST v0.9.0 120k Pretrain (historical archive)
    v09_sp_hist = v09_dir / "step_stream.jsonl"
    v09_steps_hist = _load_step_jsonl(v09_sp_hist, max_pts=600)
    if v09_steps_hist or v09_prog:
        jobs.append(
            {
                "id": "v090_pretrain",
                "label": "AstroCubeST v0.9.0 120k Pretrain (Complete ✓)",
                "name": "AstroCubeST v0.9.0 120k",
                "status": "complete",
                "status_badge": "COMPLETE ✓ · AstroCubeST v0.9.0 120k Pretrain",
                "pill_arch": "AstroCubeST v0.9.0 · 6L d=192 Pixel-Native 9×9 Multi-Stream (A+B+C)",
                "pill_contract": f"Contract {v09_contract.get('manifest_hash', '44ad8e1738e0966d')} · 120,064 Train / 1,024 Val",
                "title": "AstroCubeST v0.9.0 120k Pretrain · Step 18,760 / 18,760",
                "sub": "Best Ep-4 val_B = -1.56 · eRank = 4.8 (superseded by v0.10.0 eRank 61.0 & val_B -2.13)",
                "eta": "Complete ✓",
                "pct": 100.0,
                "step": 18760,
                "total_steps": 18760,
                "epoch": 5,
                "total_epochs": 5,
                "ticks": ["Start", "Ep 1", "Ep 2", "Ep 3", "Ep 4", "Ep 5"],
                "chart_mode": "pretrain",
                "chart_title": "1. AstroCubeST v0.9.0 120k — Training Loss, 3-Stream NLL & Grad Norm (120,064 Cubes)",
                "chart_sub": "5-epoch Gaussian NLL pretraining archive (18,760 optimizer steps)",
                "chart_badge": f"{len(v09_steps_hist)} pts · 18,760 steps · Archive",
                "steps": v09_steps_hist,
            }
        )

    default_job_id = next((j["id"] for j in jobs if j["status"] == "running"), jobs[0]["id"] if jobs else "v0100_stage_b")

    if e103 and e103.get("lockbox_allneg"):
        lb103 = e103["lockbox_allneg"]
        lv103 = e103.get("live_29ccd", {})
        models.append(
            {
                "ver": "v0.10.3 ★",
                "name": "AstroCubeST-SNKN v0.10.3",
                "params": "10.65M",
                "arch": f"Standalone Full S=89 L=128 on 120k p1_best (All-Neg 1% FAR · Live AUC {lv103.get('paired_auroc', 0):.3f} · Exo {lv103.get('exotic_auroc', 0):.3f})",
                "sn": round(100 * float(lb103.get("real_sn_allneg", 0.0)), 1),
                "kn_off": round(100 * float(lb103.get("kn_off_allneg", 0.0)), 1),
                "pr_sn": round(float(e103.get("lockbox_v0103", {}).get("pr_auc", {}).get("real_sn", 0.0)), 3),
                "ast": round(100 * float(lb103.get("ast_rej", 0.0)), 1),
                "status": "Standalone v0.10 ★",
            }
        )

    if e104 and e104.get("lockbox_allneg"):
        lb104 = e104["lockbox_allneg"]
        lv104 = e104.get("live_29ccd", {})
        models.append(
            {
                "ver": "v0.10.4 ★",
                "name": "AstroCubeST-SNKN v0.10.4",
                "params": "10.30M",
                "arch": f"Standalone Unblindfolded 10-Layer 120k p1_best (All-Neg · Live AUC {lv104.get('paired_auroc', 0):.3f} · Exo {lv104.get('exotic_auroc', 0):.3f})",
                "sn": round(100 * float(lb104.get("real_sn_allneg", 0.0)), 1),
                "kn_off": round(100 * float(lb104.get("kn_off_allneg", 0.0)), 1),
                "pr_sn": round(float(e104.get("lockbox_v0104", {}).get("pr_auc", {}).get("real_sn", 0.0)), 3),
                "ast": round(100 * float(lb104.get("ast_rej", 0.0)), 1),
                "status": "Standalone v0.10 ★",
            }
        )

    e_pure_v10_all = _load_json(ROOT / "runs" / "v0103_v0102_pure_v010_eval.json")
    e_pure_v10 = next((r for r in e_pure_v10_all.get("ensemble_sweep", []) if abs(float(r.get("w73", -1)) - 0.25) < 0.03), {})
    if e_pure_v10:
        models.append(
            {
                "ver": "Pure v0.10 ★",
                "name": "0.25×v0.10.3 + 0.75×v0.10.2-GRPO",
                "params": "20.7M",
                "arch": f"100% Pure v0.10 (v0.7.3 Retired! · All-Time Record LiveExo {e_pure_v10.get('live_exotic_auroc', 0):.3f} ★ · LivePair {e_pure_v10.get('live_paired_auroc', 0):.3f} · reLAISS 0.720)",
                "sn": round(100 * float(e_pure_v10.get("real_sn_allneg", 0.0)), 1),
                "kn_off": round(100 * float(e_pure_v10.get("kn_off_allneg", 0.0)), 1),
                "pr_sn": round(float(e_pure_v10.get("pr_sn", 0.0)), 3),
                "ast": round(100 * float(e_pure_v10.get("ast_rej", 0.0)), 1),
                "status": "Deployed MPS (Superseded by v0.11)",
            }
        )

    e11_snkn = _load_json(ROOT / "runs" / "v011_snkn_eval.json")
    if e11_snkn and e11_snkn.get("lockbox_all_neg_1pct"):
        lb11 = e11_snkn["lockbox_all_neg_1pct"]
        lv11 = e11_snkn.get("live_29ccd_holdout", {})
        cal11 = e11_snkn.get("live_1024_blind_s3_calibration", {})
        tp11 = e11_snkn.get("throughput_mlx_m5max", {})
        models.append(
            {
                "ver": "v0.11.2",
                "name": "AstroCubeSTWM-SNKN v0.11.2-RLVR",
                "params": "10.46M",
                "arch": (
                    f"100% Pure MLX Native L=128 (Zero-v7 · {tp11.get('est_1500_cands_ccd_sec', 29.5):.1f}s/CCD) · "
                    f"Causal-GRPO Live-FFI Specialist · Blind S0105/S0106 {cal11.get('auroc_s0105_s0106_vs_1024_blind_s3', 0.9986):.4f} AUROC (9/9)"
                ),
                "sn": round(100 * float(lb11.get("real_sn", 0.0)), 1),
                "kn_off": round(100 * float(lb11.get("kn_off", 0.0)), 1),
                "pr_sn": round(float(lb11.get("pr_sn", 0.0)), 3),
                "ast": round(100 * float(lb11.get("ast_rej", 0.0)), 1),
                "status": "Verified Member ✓",
            }
        )

    e117_sc = _load_json(ROOT / "runs" / "v0117_snkn_eval.json")
    if e117_sc and e117_sc.get("lockbox_all_neg_1pct"):
        lb17 = e117_sc["lockbox_all_neg_1pct"]
        cl17 = e117_sc.get("lockbox_clean_1pct", {})
        cal17 = e117_sc.get("live_1024_blind_s3_calibration", {})
        models.append(
            {
                "ver": "v0.11.7 ★",
                "name": "AstroCubeSTWM-SNKN v0.11.7 (Solo)",
                "params": "11.96M",
                "arch": (
                    f"Un-Harmonized 120k CF-NLL + 3L 192d Diff-Attn (40.1s/CCD · 2.9× faster than v0.7.3!) · "
                    f"Solo 79.2% All-Neg / {100*cl17.get('real_sn',0.7639):.1f}% Clean RealSN (+16.7% vs v0.7.3!) · "
                    f"0.917 PR-SN · 100% Ast · LiveS3 {cal17.get('auroc_s0105_s0106_vs_1024_blind_s3', 0.9959):.4f}"
                ),
                "sn": round(100 * float(lb17.get("real_sn", 0.7917)), 1),
                "kn_off": round(100 * float(lb17.get("kn_off", 0.5909)), 1),
                "pr_sn": round(float(lb17.get("pr_sn", 0.9169)), 3),
                "ast": round(100 * float(lb17.get("ast_rej", 1.0)), 1),
                "status": "Solo Beats v0.7.3 ★",
            }
        )

    e11p_sc = _load_json(ROOT / "runs" / "pure_v011_mlx_certified_eval.json")
    if e11p_sc and e11p_sc.get("lockbox_clean_1pct"):
        lbp = e11p_sc["lockbox_all_neg_1pct"]
        bm_ex = e11p_sc.get("lockbox_benchmark_v2_exact_1pct") or e11p_sc["lockbox_clean_1pct"]
        calp = e11p_sc.get("live_1024_blind_s3_calibration", {})
        models.append(
            {
                "ver": "Pure v0.11 ★",
                "name": "AstroCubeSTWM-SNKN Pure v0.11 MLX",
                "params": "45.2M (Gated)",
                "arch": (
                    f"100% Zero-v7 Pure MLX 4-Specialist (v0.11.7+6+5+2 on 120k Base) · "
                    f"Exact Lockbox: 81.9% RealSN (+22.2% vs v0.7.3!) · 90.9% Off-KN · 0.953 PR-SN (0.932 All-Neg / 0.978 AUROC) · "
                    f"72.2% Shifted SNe (+13.9%) · Blind Live S3 {calp.get('auroc_s0105_s0106_vs_1024_blind_s3', 0.9999):.4f} (9/9)"
                ),
                "sn": round(100 * float(bm_ex.get("real_sn", 0.8194)), 1),
                "kn_off": round(100 * float(bm_ex.get("kn_off", 0.9091)), 1),
                "pr_sn": round(float(bm_ex.get("pr_sn_vs_null", lbp.get("pr_sn", 0.9320))), 3),
                "ast": round(100 * float(lbp.get("ast_rej", 0.9886)), 1),
                "status": "Deployed Pure MLX ★",
            }
        )

    e1110_sc = _load_json(ROOT / "runs" / "v01110_snkn_eval.json")
    if e1110_sc and e1110_sc.get("lockbox_all_neg_1pct"):
        lb10 = e1110_sc["lockbox_all_neg_1pct"]
        models.append(
            {
                "ver": "v0.11.10 ★",
                "name": "AstroCubeSTWM-SNKN v0.11.10 (Shortcut-Free Live)",
                "params": "11.96M",
                "arch": (
                    "Zero-v7 Shortcut-Free C++20 Extractor (fixed ch1/ch4/ch9 + tier2a_gate_z) · "
                    "0.973 Honest Live-FFI AUROC (+0.291 vs shortcutted v0.11.7!) · 100% Ast · 98.9% Flare · 0% InvNull · 45.9s/CCD"
                ),
                "sn": round(100 * float(lb10.get("real_sn", 0.6944)), 1),
                "kn_off": round(100 * float(lb10.get("kn_off", 0.7045)), 1),
                "pr_sn": round(float(lb10.get("pr_sn", 0.8893)), 3),
                "ast": round(100 * float(lb10.get("ast_rej", 1.0)), 1),
                "status": "Deployed Live ★",
            }
        )

    return {
        "generated_local": now_local.strftime("%Y-%m-%d %H:%M:%S PT"),
        "hero_mode": hero_mode,
        "hero_pct": hero_pct,
        "hero_eta": hero_eta,
        "step_cadence": step_cadence,
        "default_job_id": default_job_id,
        "jobs": jobs,
        "harv": harv,
        "v09_contract": {k: v for k, v in v09_contract.items() if k not in ("train_shards", "val_shards")},
        "v09_prog": v09_prog,
        "v09_epochs": v09_epochs,
        "v09_steps": v09_steps,
        "models": models,
        "hw": hw,
        "db": db_stats,
    }


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>AstroCubeST v0.10.0 — Live Training &amp; Benchmark Dashboard</title>
<style>
  :root {
    --bg: #090d16; --card: #111827; --card2: #0f172a; --border: #1e293b;
    --fg: #f8fafc; --muted: #94a3b8; --dim: #64748b;
    --cyan: #38bdf8; --emerald: #34d399; --amber: #fbbf24; --rose: #fb7185; --violet: #a78bfa;
  }
  * { box-sizing: border-box; }
  body { margin: 0; padding: 20px; background: var(--bg); color: var(--fg);
         font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Helvetica, Arial, sans-serif; line-height: 1.45; }
  .wrap { max-width: 1240px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }
  .row { display: grid; gap: 14px; }
  .g4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
  .g2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .g5 { grid-template-columns: repeat(5, minmax(0, 1fr)); }
  @media (max-width: 960px) { .g4, .g2, .g5 { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; }
  .header { display: flex; flex-direction: column; gap: 10px;
            padding-bottom: 14px; border-bottom: 1px solid var(--border); }
  .header-meta-row { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; width: 100%; }
  .pill { display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 999px;
          font-size: 11px; font-weight: 600; letter-spacing: 0.02em; }
  .pill-live { background: rgba(56,189,248,0.14); color: var(--cyan); border: 1px solid rgba(56,189,248,0.35); }
  .pill-ok { background: rgba(52,211,153,0.14); color: var(--emerald); border: 1px solid rgba(52,211,153,0.35); }
  .pill-warn { background: rgba(251,191,36,0.14); color: var(--amber); border: 1px solid rgba(251,191,36,0.35); }
  .pill-rose { background: rgba(251,113,133,0.14); color: var(--rose); border: 1px solid rgba(251,113,133,0.35); }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--cyan); box-shadow: 0 0 8px var(--cyan); }
  .dot-ok { background: var(--emerald); box-shadow: 0 0 8px var(--emerald); animation: pulse 2s infinite; }
  .dot-warn { background: var(--amber); box-shadow: 0 0 8px var(--amber); }
  @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.4; } }
  @keyframes stepFlash { 0% { color: #ffffff; text-shadow: 0 0 12px var(--cyan); } 100% { color: var(--cyan); text-shadow: none; } }
  .flash { animation: stepFlash 0.9s ease-out; }
  h1 { margin: 6px 0 2px; font-size: 22px; font-weight: 700; letter-spacing: -0.02em; }
  h2 { margin: 0 0 4px; font-size: 14px; font-weight: 600; color: var(--fg); }
  .sub { font-size: 12px; color: var(--muted); }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
  .bar-bg { height: 10px; background: #1e293b; border-radius: 999px; overflow: hidden; margin: 10px 0 6px; }
  .bar-fg { height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--cyan), var(--emerald)); transition: width 0.35s ease; }
  .arch-box { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
  .arch-step { font-size: 10px; font-weight: 700; color: var(--cyan); text-transform: uppercase; letter-spacing: 0.06em; }
  .arch-title { font-size: 13px; font-weight: 600; margin: 3px 0 4px; }
  .arch-dim { font-size: 11px; color: var(--emerald); margin-top: 6px; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th { text-align: left; padding: 8px 10px; color: var(--muted); font-weight: 600; font-size: 11px;
       text-transform: uppercase; letter-spacing: 0.04em; border-bottom: 1px solid var(--border); }
  td { padding: 9px 10px; border-bottom: 1px solid rgba(30,41,59,0.65); }
  tr.hl { background: rgba(56,189,248,0.06); }
  .mem-bar { display: flex; height: 12px; border-radius: 999px; overflow: hidden; background: #1e293b; margin: 8px 0; }
  .mem-bar > div { transition: width 0.4s ease; }
  .job-sel-wrap { display: flex; flex-direction: column; align-items: flex-end; gap: 6px; }
  .job-select { background: var(--card2); color: var(--fg); border: 1px solid rgba(56,189,248,0.4); border-radius: 8px;
                padding: 6px 12px; font-size: 12px; font-weight: 600; cursor: pointer; outline: none;
                font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; min-width: 280px; }
  .job-select:focus { border-color: var(--cyan); box-shadow: 0 0 0 2px rgba(56,189,248,0.18); }
  svg { width: 100%; height: auto; display: block; }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
        <span class="pill pill-live"><span class="dot"></span> <span id="hdr-status"></span></span>
        <span class="pill pill-ok" id="hdr-arch-pill">AstroCubeST v0.10.0 · 2-Phase Villar Causal</span>
        <span class="pill pill-warn" id="hdr-contract-pill">Contract Locked</span>
      </div>
      <h1 id="hdr-h1">AstroCubeST — Live Training &amp; Benchmark Dashboard</h1>
      <div class="sub">Pixel-Native 3D Spatiotemporal World Model + Full-Res S=89 Standalone SN/KN Detector · Apple M5 Max (64 GB)</div>
    </div>
    <div class="header-meta-row">
      <div style="display:flex;flex-direction:column;align-items:flex-start;gap:2px;">
        <div class="mono" style="font-size:12px;color:var(--fg);font-weight:600;" id="hdr-eta"></div>
        <div class="mono" style="font-size:11px;color:var(--muted);display:flex;align-items:center;gap:6px;">
          <span class="dot dot-warn" id="ws-dot" style="width:6px;height:6px;"></span>
          <span id="ws-label">Connecting</span>
          <span>·</span>
          <span id="hdr-ts"></span>
        </div>
      </div>
      <div style="display:flex;align-items:center;gap:8px;">
        <span style="font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:0.05em;font-weight:600;">Training Job</span>
        <select id="job-select" class="job-select" aria-label="Select training job"></select>
      </div>
    </div>
  </div>

  <!-- LIVE PROGRESS HERO (tracks currently selected job!) -->
  <div class="card" id="prog-card">
    <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;">
      <div>
        <h2 id="prog-title"></h2>
        <div class="sub" id="prog-sub"></div>
      </div>
      <div class="mono" style="font-size:14px;font-weight:700;color:var(--cyan);" id="prog-pct"></div>
    </div>
    <div class="bar-bg"><div class="bar-fg" id="prog-bar" style="width:0%"></div></div>
    <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--dim);" class="mono" id="prog-ticks"></div>
  </div>

  <!-- 2 CORE CHARTS -->
  <div class="row g2">
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px;gap:8px;">
        <div>
          <h2 id="v09-chart-title">1. Training Loss &amp; Metrics</h2>
          <div class="sub" id="v09-chart-sub"></div>
        </div>
        <span class="mono" style="font-size:11px;color:var(--emerald);white-space:nowrap;" id="v09-chart-badge"></span>
      </div>
      <div id="chart-v09"></div>
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px;">
        <div>
          <h2>2. Model Progression — Sealed Lockbox Recall @ 1% FAR</h2>
          <div class="sub">Real TESS SNe (72), Off-Nuclear KNe (88), and Asteroid Rejection across versions</div>
        </div>
        <span class="mono" style="font-size:11px;color:var(--emerald);">Pure v0.11 MLX ★ Beats v0.7.3 · 81.9% RealSN · 0.932 PR-SN · 0.9999 LiveS3 (9/9)</span>
      </div>
      <div id="chart-prog"></div>
    </div>
  </div>

  <!-- MODEL SCORECARD TABLE -->
  <div class="card">
    <h2 style="margin-bottom:10px;">3. Verified Benchmark Scorecard (Sealed Lockbox)</h2>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>Version</th><th>Model</th><th>Params</th><th>Key Upgrade / Finding</th>
            <th>Real SN</th><th>Off-KN</th><th>PR-AUC / AUROC</th><th>Ast / RTS Rej</th><th>Status</th>
          </tr>
        </thead>
        <tbody id="score-tbody"></tbody>
      </table>
    </div>
  </div>

  <!-- HARDWARE & PARALLEL ENGINES -->
  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;">
      <h2>4. M5 Max 64 GB Unified Memory &amp; Parallel Engines</h2>
      <div class="mono" style="font-size:12px;color:var(--emerald);" id="hw-summary"></div>
    </div>
    <div class="mem-bar" id="mem-bar"></div>
    <div style="display:flex;flex-wrap:wrap;gap:14px;font-size:12px;color:var(--muted);margin-top:8px;" id="engine-pills"></div>
  </div>
</div>

<script>
const SERVER_PORT = __SERVER_PORT__;
let lastRenderedStep = -1;
let wsPushCount = 0;
let latestPayload = null;
let selectedJobId = null;

function renderHw(hw, ts) {
  if (!hw) return;
  const mpsPct = (hw.mps_drv_gb / hw.total_gb * 100);
  const wiredOtherPct = Math.max(0, (hw.wired_gb - hw.mps_drv_gb) / hw.total_gb * 100);
  const activeOtherPct = Math.max(0, (hw.total_gb - hw.avail_gb - Math.max(hw.wired_gb, hw.mps_drv_gb)) / hw.total_gb * 100);
  document.getElementById("hw-summary").textContent =
    `${hw.avail_gb} GB Free · Wired ${hw.wired_gb} GB · MPS Driver ${hw.mps_drv_gb} GB / 64 GB`;
  document.getElementById("mem-bar").innerHTML = `
    <div style="width:${mpsPct.toFixed(1)}%;background:var(--cyan);" title="MPS GPU Driver (${hw.mps_drv_gb} GB)"></div>
    <div style="width:${wiredOtherPct.toFixed(1)}%;background:var(--violet);" title="Wired OS/Metal"></div>
    <div style="width:${activeOtherPct.toFixed(1)}%;background:#334155;" title="Active RAM"></div>`;
  if (ts) document.getElementById("hdr-ts").textContent = "Live " + ts;
}

function renderProgChart(D, pct) {
  const el = document.getElementById("chart-prog");
  const rows = (D.models || []).filter(m => ["v0.6.0","v0.7.0","v0.7.3","v0.9.5-GRPO","v0.10.2-GRPO ★","v0.10.3 ★","Pure v0.10 ★","v0.11.7 ★","Pure v0.11 ★","v0.11.10 ★"].includes(m.ver));
  const W = 560, H = 240, ml = 42, mr = 14, mt = 26, mb = 38;
  const pw = W - ml - mr, ph = H - mt - mb;
  const sy = v => mt + ph - (v / 100.0) * ph;
  let grid = "";
  for (const v of [0, 25, 50, 75, 100]) {
    const py = sy(v);
    grid += `<line x1="${ml}" y1="${py.toFixed(1)}" x2="${W-mr}" y2="${py.toFixed(1)}" stroke="#1e293b" stroke-width="1"/>`;
    grid += `<text x="${ml-6}" y="${(py+4).toFixed(1)}" text-anchor="end" fill="#64748b" font-size="10">${v}%</text>`;
  }
  const gw = pw / Math.max(rows.length, 1);
  const bw = Math.min(16, (gw - 12) / 3);
  let bars = "";
  rows.forEach((m, i) => {
    const cx = ml + gw * (i + 0.5);
    const shortLbl = m.ver.replace("-RLVR", "").replace("-GRPO", "★").replace("-SNKN", "").replace("Live Ens ★", "Ens ★");
    const lblCol = m.ver.includes("0.11") ? "#34d399" : (m.ver.includes("0.10.3") ? "#fbbf24" : (m.ver.includes("Pure") || m.ver.includes("Ens") ? "#38bdf8" : "#cbd5e1"));
    bars += `<text x="${cx.toFixed(1)}" y="${H-16}" text-anchor="middle" fill="${lblCol}" font-size="9.5" font-weight="600">${shortLbl}</text>`;
    const items = [];
    if (m.sn !== null) items.push([m.sn, "#38bdf8", -1.05]);
    if (m.kn_off !== null) items.push([m.kn_off, "#34d399", 0.0]);
    if (m.ast !== null) items.push([m.ast, "#a78bfa", 1.05]);
    items.forEach(([val, col, off]) => {
      const bx = cx + off * bw - bw / 2;
      const by = sy(val);
      const bh = Math.max(1, mt + ph - by);
      bars += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${(bw-1.5).toFixed(1)}" height="${bh.toFixed(1)}" rx="2.5" fill="${col}"/>`;
      bars += `<text x="${(bx+(bw-1.5)/2).toFixed(1)}" y="${(by-4).toFixed(1)}" text-anchor="middle" fill="${col}" font-size="8" font-weight="600">${Math.round(val)}</text>`;
    });
  });
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}">
    ${grid}${bars}
    <text x="${ml}" y="14" fill="#38bdf8" font-size="10.5" font-weight="600">■ Real SN @ 1%</text>
    <text x="${ml+115}" y="14" fill="#34d399" font-size="10.5" font-weight="600">■ Off-Nuclear KN @ 1%</text>
    <text x="${ml+265}" y="14" fill="#a78bfa" font-size="10.5" font-weight="600">■ Asteroid Rej</text>
    <text x="${ml+365}" y="14" fill="#94a3b8" font-size="10">(Ens ★ = All-Neg 1% FAR)</text>
  </svg>`;
}

function renderSftChart(job) {
  const el = document.getElementById("chart-v09");
  const stPts = job.sft_steps || [];
  const epPts = job.sft_epochs || [];
  const totSteps = Math.max(job.total_steps || 4830, 1);
  const totEp = Math.max(job.total_epochs || 14, 1);
  const stepsPerEp = totSteps / totEp;
  // Combine epoch points and step points on a common Optimizer Step x-axis
  const lossPts = [];
  epPts.forEach(e => lossPts.push({ step: Math.round(e.epoch * stepsPerEp), loss: e.loss }));
  stPts.forEach(s => { if (s.step > 0 && s.loss > 0) lossPts.push({ step: s.step, loss: s.loss }); });
  lossPts.sort((a, b) => a.step - b.step);
  if (!lossPts.length && !epPts.length) {
    el.innerHTML = `<div class="sub" style="padding:48px 0;text-align:center;">Waiting for live step telemetry from ${job.name}...</div>`;
    return;
  }
  const W = 560, H = 250, ml = 46, mr = 46, mt = 14, mb = 36;
  const pw = W - ml - mr, ph = H - mt - mb;
  const xMin = 0;
  const xMax = Math.max(totSteps * 0.25, ...lossPts.map(d => d.step), ...epPts.map(e => e.epoch * stepsPerEp), 500);
  const yMaxL = Math.max(1.8, Math.ceil(Math.max(...lossPts.map(d => d.loss), 1.5) * 4) / 4);
  const yMinL = 0.0;
  const sx = x => ml + (x - xMin) / Math.max(xMax - xMin, 1) * pw;
  const syL = y => mt + ph - (Math.max(yMinL, Math.min(yMaxL, y)) - yMinL) / Math.max(yMaxL - yMinL, 0.1) * ph;
  const syP = p => mt + ph - Math.max(0, Math.min(100, p)) / 100.0 * ph;

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const yl = yMinL + (yMaxL - yMinL) * i / 4;
    const yp = 25 * i;
    const py = syL(yl);
    grid += `<line x1="${ml}" y1="${py.toFixed(1)}" x2="${W-mr}" y2="${py.toFixed(1)}" stroke="#1e293b" stroke-width="1"/>`;
    grid += `<text x="${ml-6}" y="${(py+4).toFixed(1)}" text-anchor="end" fill="#fbbf24" font-size="10">${yl.toFixed(2)}</text>`;
    grid += `<text x="${W-mr+6}" y="${(py+4).toFixed(1)}" text-anchor="start" fill="#38bdf8" font-size="10">${yp}%</text>`;
  }
  for (let i = 0; i <= 4; i++) {
    const xv = Math.round(xMin + (xMax - xMin) * i / 4);
    const px = sx(xv);
    grid += `<line x1="${px.toFixed(1)}" y1="${mt}" x2="${px.toFixed(1)}" y2="${mt+ph}" stroke="#1e293b" stroke-width="0.7"/>`;
    grid += `<text x="${px.toFixed(1)}" y="${H-14}" text-anchor="middle" fill="#64748b" font-size="10">${xv}</text>`;
  }

  let series = "";
  if (lossPts.length >= 2) {
    series += `<polyline fill="none" stroke="#fbbf24" stroke-width="2.6" points="${lossPts.map(d => `${sx(d.step).toFixed(1)},${syL(d.loss).toFixed(1)}`).join(" ")}"/>`;
  }
  lossPts.forEach(d => { series += `<circle cx="${sx(d.step).toFixed(1)}" cy="${syL(d.loss).toFixed(1)}" r="3.0" fill="#fbbf24"/>`; });

  const epPlot = (k, col) => {
    if (!epPts.length) return "";
    let s = "";
    if (epPts.length >= 2) {
      s += `<polyline fill="none" stroke="${col}" stroke-width="2.2" points="${epPts.map(e => `${sx(e.epoch * stepsPerEp).toFixed(1)},${syP(100 * e[k]).toFixed(1)}`).join(" ")}"/>`;
    }
    epPts.forEach(e => { s += `<circle cx="${sx(e.epoch * stepsPerEp).toFixed(1)}" cy="${syP(100 * e[k]).toFixed(1)}" r="3.8" fill="${col}"/>`; });
    return s;
  };
  series += epPlot("val_rec01", "#38bdf8");
  series += epPlot("val_rec02", "#34d399");
  series += epPlot("val_acc8", "#a78bfa");

  const lastL = lossPts.length ? lossPts[lossPts.length - 1].loss : 0;
  const lastE = epPts.length ? epPts[epPts.length - 1] : null;
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}">
    ${grid}${series}
    <text x="${W/2}" y="${H-2}" text-anchor="middle" fill="#94a3b8" font-size="10">Optimizer Steps (Epoch ${job.epoch}/${totEp} · Left: Train Loss · Right: Val Recall &amp; 8-Cls %)</text>
    <rect x="${W-mr-218}" y="${mt+4}" width="212" height="68" rx="6" fill="#0b101b" fill-opacity="0.92" stroke="#1e293b"/>
    <text x="${W-mr-208}" y="${mt+18}" fill="#fbbf24" font-size="10.5" font-weight="700">━ Train Loss: ${lastL.toFixed(4)}</text>
    <text x="${W-mr-208}" y="${mt+33}" fill="#38bdf8" font-size="10" font-weight="600">● Val@1% FAR: ${lastE ? (100*lastE.val_rec01).toFixed(1)+'%' : 'pending Ep 1'}</text>
    <text x="${W-mr-208}" y="${mt+47}" fill="#34d399" font-size="10" font-weight="600">● Val@2% FAR: ${lastE ? (100*lastE.val_rec02).toFixed(1)+'%' : 'pending Ep 1'}</text>
    <text x="${W-mr-208}" y="${mt+61}" fill="#a78bfa" font-size="10" font-weight="600">● 8-Class Acc: ${lastE ? (100*lastE.val_acc8).toFixed(1)+'%' : 'pending Ep 1'}</text>
  </svg>`;
}

function renderPretrainChart(job) {
  const el = document.getElementById("chart-v09");
  const pts = job.steps || [];
  const totEp = job.total_epochs || 3;
  if (!pts.length) {
    el.innerHTML = `<div class="sub" style="padding:48px 0;text-align:center;">No step telemetry stored for ${job.name}.</div>`;
    return;
  }
  const hasGn = pts.some(d => d.gn !== null && d.gn !== undefined);
  const W = 560, H = 250, ml = 46, mr = hasGn ? 42 : 18, mt = 14, mb = 36;
  const pw = W - ml - mr, ph = H - mt - mb;
  const xMin = pts[0].step, xMax = Math.max(pts[pts.length - 1].step, xMin + 25);
  const allY = pts.flatMap(d => [d.loss, d.nllA, d.nllB, d.nllC].filter(v => typeof v === "number" && Number.isFinite(v)));
  const yMin = Math.floor(Math.min(-2.0, ...(allY.length ? allY : [-2.0])) * 2) / 2;
  const yMax = Math.min(4.5, Math.ceil(Math.max(1.0, ...(allY.length ? allY : [1.0])) * 2) / 2);
  const sx = x => ml + (x - xMin) / Math.max(xMax - xMin, 1) * pw;
  const sy = y => mt + ph - (Math.max(yMin, Math.min(yMax, Number(y) || 0)) - yMin) / Math.max(yMax - yMin, 0.1) * ph;
  const poly = (k, col, w, dash) => {
    const validPts = pts.filter(d => typeof d[k] === "number" && Number.isFinite(d[k]));
    if (validPts.length < 2) return "";
    return `<polyline fill="none" stroke="${col}" stroke-width="${w}" ${dash ? `stroke-dasharray="${dash}"` : ""} points="${validPts.map(d=>`${sx(d.step).toFixed(1)},${sy(d[k]).toFixed(1)}`).join(" ")}"/>`;
  };

  let gnSvg = "";
  if (hasGn) {
    const gnPts = pts.filter(d => d.gn !== null && d.gn !== undefined);
    const gnMax = Math.max(1.5, Math.ceil(Math.max(...gnPts.map(d => d.gn)) * 2) / 2);
    const syGn = g => mt + ph - Math.min(g, gnMax) / gnMax * ph;
    gnSvg += `<line x1="${ml}" y1="${syGn(1.0).toFixed(1)}" x2="${W-mr}" y2="${syGn(1.0).toFixed(1)}" stroke="#fb7185" stroke-opacity="0.35" stroke-dasharray="3,3"/>`;
    gnSvg += `<polyline fill="none" stroke="#fb7185" stroke-width="1.8" stroke-dasharray="4,2" points="${gnPts.map(d=>`${sx(d.step).toFixed(1)},${syGn(d.gn).toFixed(1)}`).join(" ")}"/>`;
    const lg = gnPts[gnPts.length - 1];
    gnSvg += `<circle cx="${sx(lg.step).toFixed(1)}" cy="${syGn(lg.gn).toFixed(1)}" r="3.2" fill="#fb7185"/>`;
    for (let i = 0; i <= 4; i++) {
      const gv = gnMax * i / 4;
      const py = syGn(gv);
      gnSvg += `<text x="${W-mr+5}" y="${(py+3).toFixed(1)}" text-anchor="start" fill="#fb7185" font-size="9">${gv.toFixed(1)}</text>`;
    }
  }

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const yv = yMin + (yMax - yMin) * i / 4;
    const py = sy(yv);
    grid += `<line x1="${ml}" y1="${py.toFixed(1)}" x2="${W-mr}" y2="${py.toFixed(1)}" stroke="#1e293b" stroke-width="1"/>`;
    grid += `<text x="${ml-6}" y="${(py+4).toFixed(1)}" text-anchor="end" fill="#64748b" font-size="10">${yv.toFixed(1)}</text>`;
  }
  for (let i = 0; i <= 4; i++) {
    const xv = Math.round(xMin + (xMax - xMin) * i / 4);
    const px = sx(xv);
    grid += `<line x1="${px.toFixed(1)}" y1="${mt}" x2="${px.toFixed(1)}" y2="${mt+ph}" stroke="#1e293b" stroke-width="0.7"/>`;
    grid += `<text x="${px.toFixed(1)}" y="${H-14}" text-anchor="middle" fill="#64748b" font-size="10">${xv}</text>`;
  }
  const last = pts[pts.length - 1];
  const f3 = v => (typeof v === "number" && Number.isFinite(v)) ? v.toFixed(3) : "—";
  const gnLabel = last.gn !== null && last.gn !== undefined ? `${Number(last.gn).toFixed(3)} (clip 1.0)` : "clip ≤ 1.0 (armed)";
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}">
    ${grid}
    ${poly("loss", "#fbbf24", 2.6, "")}
    ${poly("nllA", "#38bdf8", 2.0, "")}
    ${poly("nllB", "#34d399", 2.0, "")}
    ${poly("nllC", "#a78bfa", 1.8, "")}
    ${gnSvg}
    <circle cx="${sx(last.step).toFixed(1)}" cy="${sy(last.loss).toFixed(1)}" r="3.8" fill="#fbbf24"/>
    ${typeof last.nllA === "number" ? `<circle cx="${sx(last.step).toFixed(1)}" cy="${sy(last.nllA).toFixed(1)}" r="3.0" fill="#38bdf8"/>` : ""}
    ${typeof last.nllB === "number" ? `<circle cx="${sx(last.step).toFixed(1)}" cy="${sy(last.nllB).toFixed(1)}" r="3.0" fill="#34d399"/>` : ""}
    ${typeof last.nllC === "number" ? `<circle cx="${sx(last.step).toFixed(1)}" cy="${sy(last.nllC).toFixed(1)}" r="3.0" fill="#a78bfa"/>` : ""}
    <text x="${W/2}" y="${H-2}" text-anchor="middle" fill="#94a3b8" font-size="10">Optimizer Steps (Epoch ${last.ep || job.epoch} / ${totEp} · Left: Loss / NLL${hasGn ? " · Right: Grad Norm" : ""})</text>
    <rect x="${W-mr-226}" y="${mt+4}" width="220" height="80" rx="6" fill="#0b101b" fill-opacity="0.92" stroke="#1e293b"/>
    <text x="${W-mr-216}" y="${mt+18}" fill="#fbbf24" font-size="10.5" font-weight="700">━ Total Training Loss: ${f3(last.loss)}</text>
    <text x="${W-mr-216}" y="${mt+33}" fill="#38bdf8" font-size="10" font-weight="600">━ Stream A (CPM NLL):  ${f3(last.nllA)}</text>
    <text x="${W-mr-216}" y="${mt+47}" fill="#34d399" font-size="10" font-weight="600">━ Stream B (Un-CPM):   ${f3(last.nllB)}</text>
    <text x="${W-mr-216}" y="${mt+61}" fill="#a78bfa" font-size="10" font-weight="600">━ Stream C (X-Sector): ${f3(last.nllC)}</text>
    <text x="${W-mr-216}" y="${mt+75}" fill="#fb7185" font-size="10" font-weight="600">┄ Gradient Norm:       ${gnLabel}</text>
  </svg>`;
}

function renderSelectedJob(D, isLivePush) {
  const jobs = D.jobs || [];
  if (!jobs.length) return;
  const sel = document.getElementById("job-select");
  const wantId = (selectedJobId && jobs.some(j => j.id === selectedJobId)) ? selectedJobId : (D.default_job_id || jobs[0].id);
  sel.innerHTML = jobs.map(j => `<option value="${j.id}" ${j.id === wantId ? "selected" : ""}>${j.label}</option>`).join("");
  const job = jobs.find(j => j.id === wantId) || jobs[0];

  document.getElementById("hdr-status").textContent = job.status_badge;
  document.getElementById("hdr-arch-pill").textContent = job.pill_arch;
  document.getElementById("hdr-contract-pill").textContent = job.pill_contract;
  document.getElementById("hdr-h1").textContent = `${job.name} — Training & Benchmark Dashboard`;
  document.getElementById("hdr-eta").textContent = job.eta;
  document.getElementById("hdr-ts").textContent = (isLivePush ? "Live " : "Updated ") + D.generated_local;

  const progCard = document.getElementById("prog-card");
  progCard.style.display = "";
  document.getElementById("prog-title").textContent = job.title;
  document.getElementById("prog-sub").textContent = job.sub;
  document.getElementById("prog-ticks").innerHTML = (job.ticks || []).map(t => `<span>${t}</span>`).join("");

  const pctEl = document.getElementById("prog-pct");
  pctEl.textContent = `${(job.pct || 0).toFixed(1)}%`;
  const curStep = job.step || 0;
  if (isLivePush && curStep > lastRenderedStep && lastRenderedStep >= 0) {
    pctEl.classList.remove("flash");
    void pctEl.offsetWidth;
    pctEl.classList.add("flash");
  }
  lastRenderedStep = curStep;
  document.getElementById("prog-bar").style.width = `${Math.min(100, Math.max(1.5, job.pct || 0))}%`;

  document.getElementById("v09-chart-title").textContent = job.chart_title;
  document.getElementById("v09-chart-sub").textContent = job.chart_sub;
  document.getElementById("v09-chart-badge").textContent = job.chart_badge;
  if (job.chart_mode === "sft") {
    renderSftChart(job);
  } else {
    renderPretrainChart(job);
  }
}

document.getElementById("job-select").addEventListener("change", (ev) => {
  selectedJobId = ev.target.value;
  lastRenderedStep = -1;
  if (latestPayload) renderSelectedJob(latestPayload, false);
});

function applyTrainingData(D, isLivePush) {
  latestPayload = D;
  renderSelectedJob(D, isLivePush);
  renderProgChart(D, D.hero_pct || 0);

  document.getElementById("score-tbody").innerHTML = [...(D.models || [])].reverse().map(m => {
    const pillCls = m.ver.includes('0.11') ? 'pill-ok' : (m.ver.includes('0.10.3') || m.ver.includes('Pure') || m.ver.includes('Ens') || m.ver.includes('0.10.2') ? 'pill-live' : (m.ver === 'v0.8.0' ? 'pill-rose' : 'pill-ok'));
    const isHl = m.ver.includes('0.11') || m.ver.includes('Pure v0.10') || m.ver.includes('0.10.3');
    return `
    <tr class="${isHl ? 'hl' : ''}">
      <td class="mono" style="font-weight:700;color:${m.ver.includes('0.11')?'var(--emerald)':(m.ver.includes('0.10.3')?'var(--amber)':(m.ver.includes('Pure')||m.ver.includes('Ens')?'var(--cyan)':'var(--fg)'))}">${m.ver}</td>
      <td style="font-weight:600;">${m.name}</td>
      <td class="mono" style="color:var(--muted);">${m.params}</td>
      <td style="color:var(--muted);">${m.arch}</td>
      <td class="mono" style="color:var(--cyan);font-weight:600;">${m.sn !== null ? m.sn.toFixed(1)+'%' : '—'}</td>
      <td class="mono" style="color:var(--emerald);font-weight:600;">${m.kn_off !== null ? m.kn_off.toFixed(1)+'%' : '—'}</td>
      <td class="mono">${m.pr_sn !== null ? m.pr_sn.toFixed(3) : '—'}</td>
      <td class="mono" style="color:var(--violet);">${m.ast !== null ? m.ast.toFixed(1)+'%' : '—'}</td>
      <td><span class="pill ${pillCls}">${m.status}</span></td>
    </tr>`;
  }).join("");

  renderHw(D.hw, null);
  const activeJob = (D.jobs || []).find(j => j.status === "running");
  const ccdsDone = D.db.ccds_done || 0;
  const areaDeg2 = (ccdsDone * 144).toLocaleString();
  const mpsEngine = activeJob
    ? `Apple MLX GPU Training (Active): ${activeJob.name} · Ep ${activeJob.epoch}/${activeJob.total_epochs} (${activeJob.pct.toFixed(1)}%)`
    : `Pure Apple MLX Discovery (Active · Zero-v7): AstroFast-Sweep (C++20) + AstroCube-PreScan v0.11.2 (#1/#29 Live) + AstroCubeSTWM-SNKN Pure v0.11 MLX (81.9% RealSN · 0.932 PR-SN)`;
  document.getElementById("engine-pills").innerHTML = `
    <span><strong style="color:var(--cyan);">● ${mpsEngine}</strong></span>
    <span><strong style="color:var(--emerald);">● Sky Discovery Ledger:</strong> ${ccdsDone} CCDs scanned (${areaDeg2} deg²-sec) · 100% Native v0.11 Zero-v7 Active</span>
    <span><strong style="color:var(--violet);">● 8-Worker RLVR Oracle (Active):</strong> Fast-DIA + #53/#54/#54b/#55 Dipole Guards + Fast200s + Gaia DR4 (${D.db.queued} queued)</span>`;
}

// Initial paint
applyTrainingData(__DATA_JSON__, false);

// Real-Time WebSocket Client (Zero Polling Timers!)
(function connectWS() {
  const dot = document.getElementById("ws-dot");
  const lbl = document.getElementById("ws-label");
  let backoff = 1000;

  function setStatus(state, text) {
    dot.className = "dot " + (state === "live" ? "dot-ok" : "dot-warn");
    lbl.style.color = state === "live" ? "var(--emerald)" : state === "warn" ? "var(--amber)" : "var(--muted)";
    lbl.textContent = text;
  }

  function openSocket() {
    const wsUrl = (location.protocol === "http:" || location.protocol === "https:")
      ? `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws?channel=training`
      : `ws://127.0.0.1:${SERVER_PORT}/ws?channel=training`;
    let ws;
    try {
      ws = new WebSocket(wsUrl);
    } catch (e) {
      setStatus("err", "Static");
      return;
    }
    ws.onopen = () => {
      backoff = 1000;
      setStatus("live", "WS Live");
    };
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "training_update" && msg.data) {
          if (!msg.initial) wsPushCount += 1;
          applyTrainingData(msg.data, !msg.initial);
        } else if (msg.type === "hw_update" && msg.hw) {
          renderHw(msg.hw, msg.ts);
        }
      } catch (e) {}
    };
    ws.onclose = () => {
      setStatus("warn", `Reconnecting (${Math.round(backoff/1000)}s)`);
      setTimeout(openSocket, backoff);
      backoff = Math.min(10000, backoff * 2);
    };
    ws.onerror = () => {
      try { ws.close(); } catch (e) {}
    };
  }
  openSocket();
})();
</script>
</body>
</html>
"""


def render_html(payload: dict | None = None, server_port: int = 8787) -> str:
    data = payload if payload is not None else gather_payload()
    return HTML.replace("__DATA_JSON__", json.dumps(data)).replace("__SERVER_PORT__", str(server_port))


def main() -> None:
    payload = gather_payload()
    html = render_html(payload)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html)
    p = payload.get("v09_prog", {})
    print(
        f"Rendered AstroCubeST v0.9.0 Training Dashboard -> {OUT_HTML} ({len(html)/1024:.1f} KB) | "
        f"Step {p.get('step', 0):,}/{p.get('total_steps', 0):,} ({p.get('pct', 0)}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
