#!/usr/bin/env python3
"""Generate publication-grade benchmark charts for the AstroCubeSTWM engineering article & README.

All numbers are empirically measured on Apple M5 Max (18 CPU cores, 64 GB unified RAM, applegpu_g17s)
from tests/test_astro_fast_parity.py, scripts/bench_mlx_vs_mps.py, runs/v011_nano_eval.json,
and live TESS Full-FFI discovery runs.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Editorial dark-slate palette (crisp on GitHub Dark & engineering blog articles)
BG = "#0d1117"
PANEL = "#161b22"
GRID = "#262c36"
TEXT = "#e6edf3"
MUTED = "#8b949e"
RED = "#f85149"
AMBER = "#d29922"
CYAN = "#58a6ff"
GREEN = "#3fb950"
PURPLE = "#bc8cff"
TEAL = "#39d353"


def _style_ax(ax) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=TEXT, labelsize=10)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color("#30363d")
    ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def make_chart1_pipeline_speedups() -> Path:
    """Chart 1: Python/NumPy/MPS vs Native C++20 (libastro_fast) + Apple MLX Pipeline Speedups."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor(BG)

    # Panel A: Per-CCD Wall-Clock Breakdown (log scale for 79x span clarity)
    stages = [
        "Stage-2 Dual-Sign Prep\n(2,500 cubes · DIA + CPM)",
        "Corpus Shard Packing\n(17,408 cubes -> mmap)",
        "Tier-1 Full-CCD Sweep\n(4.19M px × 120 ep)",
        "Tier-2 Neural GPU\n(Full CCD Scoring)",
        "Tier-1b 3D Pre-Ranker\n(8,000 -> 1,500 cands)",
    ]
    py_sec = [324.1, 2700.0, 25.0, 519.6, 24.3]
    nat_sec = [4.1, 24.5, 5.9, 29.5, 3.8]
    speedups = ["79.0×", "110×", "4.2×", "17.6×", "6.4×"]

    y = np.arange(len(stages))
    h = 0.34
    _style_ax(ax1)
    b1 = ax1.barh(y + h / 2, py_sec, height=h, color=RED, alpha=0.88, label="Python / NumPy / PyTorch MPS")
    b2 = ax1.barh(y - h / 2, nat_sec, height=h, color=GREEN, alpha=0.95, label="C++20 (NEON + Accelerate AMX) + Apple MLX")
    ax1.set_xscale("log")
    ax1.set_xlim(1.0, 12000.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(stages, color=TEXT, fontsize=9.8, fontweight="medium")
    ax1.invert_yaxis()
    ax1.set_xlabel("Wall-Clock Time (seconds, log scale — lower is better)", color=MUTED, fontsize=10)
    ax1.set_title("A. Per-Stage Wall-Clock Time (Apple M5 Max)", color=TEXT, fontsize=12, fontweight="bold", pad=12)

    for i, (ps, ns, sp) in enumerate(zip(py_sec, nat_sec, speedups)):
        ax1.text(ps * 1.14, y[i] + h / 2, f"{ps:,.1f}s", va="center", ha="left", color="#ffa198", fontsize=9.2, fontweight="bold")
        ax1.text(ns * 1.14, y[i] - h / 2, f"{ns:,.1f}s  ({sp} faster)", va="center", ha="left", color="#7ee787", fontsize=9.3, fontweight="bold")
    ax1.legend(loc="lower right", facecolor=BG, edgecolor="#30363d", labelcolor=TEXT, fontsize=9)

    # Panel B: End-to-End CCD GPU + Tier-1 Stack Evolution (linear scale, concrete production runs)
    _style_ax(ax2)
    ax2.grid(axis="x", visible=False)
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.7, alpha=0.8)
    configs = [
        "Baseline\nPython + MPS\n(B=1)",
        "+ C++20 18-Core\n+ Lazy Sign-SC\n(PyTorch MPS)",
        "+ Compiled MLX\nDual v0.10\n+ PreScan v0.11",
        "v0.11.2 Full\nNAX Pure MLX\n(Measured ★)",
    ]
    t1_s = [24.3, 15.9, 15.9, 15.9]
    t2_s = [519.6, 207.8, 83.0, 29.5]
    x = np.arange(len(configs))
    ax2.bar(x, t1_s, width=0.54, color=CYAN, label="Tier-1 Full-CCD Scan")
    ax2.bar(x, t2_s, width=0.54, bottom=t1_s, color=PURPLE, label="Tier-2 Neural GPU Scoring")
    ax2.set_xticks(x)
    ax2.set_xticklabels(configs, color=TEXT, fontsize=8.8)
    ax2.set_ylabel("Total Compute Time per 144 deg² CCD (s)", color=MUTED, fontsize=10)
    ax2.set_ylim(0, 620)
    ax2.set_title("B. Full-CCD Compute Budget Evolution", color=TEXT, fontsize=12, fontweight="bold", pad=12)

    totals = [a + b for a, b in zip(t1_s, t2_s)]
    tags = ["544s\n(1.0×)", "224s\n(2.4×)", "99s\n(5.5×)", "45.4s ★\n(12.0×!)"]
    for xi, tot, tg in zip(x, totals, tags):
        ax2.text(xi, tot + 12, tg, ha="center", va="bottom", color=TEXT, fontsize=9.5, fontweight="bold")
    ax2.legend(loc="upper right", facecolor=BG, edgecolor="#30363d", labelcolor=TEXT, fontsize=9)

    fig.suptitle(
        "AstroCubeSTWM Systems Stack: Python/NumPy/MPS vs. Native C++20 + Apple MLX on M5 Max",
        color=TEXT, fontsize=14, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.985, 0.93])
    out = OUT_DIR / "bench_cpp20_vs_python_pipeline.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    return out


def make_chart2_mlx_nax_m5max() -> Path:
    """Chart 2: Apple M5 Max (applegpu_g17s) Neural Accelerator Attention Geometry & Disproved Myths."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=220)
    fig.patch.set_facecolor(BG)

    # Panel A: Attention Kernel Latency on M5 Max NAX (L=128, S=89, B=8, bf16)
    _style_ax(ax1)
    attn_names = [
        "v0.10 Diff-Attn H=8\n(sub_dim=16, Dv=32 · 2× SDPA)",
        "Diff-Attn H=4\n(sub_dim=32, Dv=64 · 2× SDPA)",
        "Std SDPA H=8\n(D_qk=32, Dv=32 · 1× SDPA)",
        "v0.11 NAX Gated Attn H=4\n(D_qk=64, Dv=64 · 1× STEEL/NAX)",
    ]
    ms_vals = [7.64, 3.16, 2.81, 0.93]
    colors_a = [RED, AMBER, CYAN, GREEN]
    y = np.arange(len(attn_names))
    ax1.barh(y, ms_vals, height=0.52, color=colors_a, alpha=0.92)
    ax1.set_yticks(y)
    ax1.set_yticklabels(attn_names, color=TEXT, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 10.6)
    ax1.set_xlabel("Temporal Attention Latency per Layer (ms — lower is better)", color=MUTED, fontsize=10)
    ax1.set_title("A. M5 Max Neural Accelerator (NAX) Head-Dim Cliff", color=TEXT, fontsize=11.8, fontweight="bold", pad=12)
    notes = ["7.64 ms (baseline)", "3.16 ms (2.4×)", "2.81 ms (2.7×)", "0.93 ms (8.2× FASTER!)"]
    for i, (v, nt) in enumerate(zip(ms_vals, notes)):
        ax1.text(v + 0.16, i, nt, va="center", color=TEXT if i < 3 else "#7ee787", fontsize=9.5, fontweight="bold")

    # Panel B: Empirical M5 Max L=128 Training Throughput (cubes/sec) — Real Wins vs Disproved Myths
    _style_ax(ax2)
    tr_names = [
        "MLX bf16 · H=4 (D=32/64)\nS=89 · B=4 · No Ckpt ★",
        "MLX bf16 · Pad S=89->96\n(Myth: mult-of-32 padding)",
        "MLX bf16 · B=8 + mx.checkpoint\n(Myth: grad checkpointing)",
        "PyTorch MPS 2.16 · bf16\nL=128 · B=4 (Baseline)",
        "MLX bf16 · H=8 (sub_dim=16)\n(Misses NAX fast path)",
        "MLX fp16 · H=4 · B=4\n(Myth: fp16 faster than bf16)",
    ]
    cps = [10.4, 6.7, 5.5, 4.0, 3.5, 2.2]
    cols_b = [GREEN, AMBER, AMBER, CYAN, RED, RED]
    y2 = np.arange(len(tr_names))
    ax2.barh(y2, cps, height=0.54, color=cols_b, alpha=0.92)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(tr_names, color=TEXT, fontsize=9.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 18.5)
    ax2.set_xlabel("Native L=128 Throughput (cubes/sec — higher is better)", color=MUTED, fontsize=10)
    ax2.set_title("B. M5 Max Training Wins vs. Disproved Myths", color=TEXT, fontsize=11.6, fontweight="bold", pad=12)
    for i, v in enumerate(cps):
        lbl = f"{v:.1f} cubes/s" + ("  (4.7× vs fp16!)" if i == 0 else "")
        ax2.text(v + 0.2, i, lbl, va="center", color="#7ee787" if i == 0 else TEXT, fontsize=9.3, fontweight="bold")

    fig.suptitle(
        "Apple M5 Max (applegpu_g17s) MLX 0.33 Micro-Benchmarks: Native L=128 Transformer Optimization",
        color=TEXT, fontsize=14, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.985, 0.93])
    out = OUT_DIR / "bench_m5_max_mlx_nax_kernels.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    return out


def make_chart3_parity_and_recall() -> Path:
    """Chart 3: Numerical Parity (C++20 & MLX) + Zero-v7 PreScan Live SN Recall Breakthrough."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=220)
    fig.patch.set_facecolor(BG)

    # Panel A: Numerical Parity Correlation vs Reference Python/PyTorch (zoomed 0.990 - 1.0005)
    _style_ax(ax1)
    par_labels = [
        "Stage-1 24-ch Feature Maps\n(C++20 vs Python/NumPy)",
        "Stage-2 Stream B (Un-CPM)\n(C++20 vs Python/NumPy)",
        "C++20 mmap ShardLoader\n(fp16 -> fp32 · 123k cubes/s)",
        "Pure v0.10 Ensemble Score\n(Apple MLX vs PyTorch MPS)",
        "v0.10.3 Neural Logit\n(Apple MLX vs PyTorch MPS)",
        "Stage-2 Stream A (8-PC CPM)\n(C++20 vs Python/NumPy)",
    ]
    corrs = [1.000000, 1.000000, 1.000000, 0.999900, 0.999890, 0.999510]
    maes = ["MAE 0.00000", "MAE 0.00000", "MaxErr 0.00000", "MAE 0.0097", "MAE 0.0122", "MAE 0.00019"]
    y = np.arange(len(par_labels))
    ax1.barh(y, corrs, height=0.54, color=CYAN, alpha=0.92)
    ax1.set_yticks(y)
    ax1.set_yticklabels(par_labels, color=TEXT, fontsize=9.3)
    ax1.invert_yaxis()
    ax1.set_xlim(0.9985, 1.00055)
    ax1.set_xlabel("Pearson Correlation vs. Python/PyTorch Reference (1.000000 = exact)", color=MUTED, fontsize=9.8)
    ax1.set_title("A. Verified Numerical Parity Across C++20 & MLX", color=TEXT, fontsize=11.8, fontweight="bold", pad=12)
    for i, (c, m) in enumerate(zip(corrs, maes)):
        ax1.text(0.99855, i, f"r = {c:.6f}  |  {m}", va="center", ha="left", color="#0d1117", fontsize=9.2, fontweight="bold")

    # Panel B: Blind Live S0105/S0106 Supernovae Recall — Legacy v7.4 vs Zero-v7 Option A
    _style_ax(ax2)
    ax2.grid(axis="x", visible=False)
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.7, alpha=0.8)
    models = [
        "Legacy v7.4\n2D U-Net\n(Retired)",
        "AstroCube-PreScan\nTop-12.5%\n(8000->1000)",
        "AstroCube-PreScan\nTop-25.0%\n(8000->2000)",
        "AstroCubeSTWM\nSNKN v0.11.2 ★\n(1% Live FAR)",
    ]
    recalls = [11.1, 88.9, 100.0, 100.0]
    fracs = ["1/9\n(11.1%)", "8/9\n(88.9%)", "9/9\n(100.0%)", "9/9 ★\n(100.0%)"]
    cols = [RED, CYAN, GREEN, PURPLE]
    x = np.arange(len(models))
    ax2.bar(x, recalls, width=0.52, color=cols, alpha=0.92)
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, color=TEXT, fontsize=9.1)
    ax2.set_ylim(0, 138)
    ax2.set_ylabel("Blind Live S0105/S0106 Supernova Recall (%)", color=MUTED, fontsize=10)
    ax2.set_title("B. Retiring v7: Blind Live SN Completeness (n=9)", color=TEXT, fontsize=11.8, fontweight="bold", pad=12)
    for xi, r, f in zip(x, recalls, fracs):
        ax2.text(xi, r + 3, f, ha="center", va="bottom", color=TEXT, fontsize=10, fontweight="bold")
    ax2.text(
        0.5, 0.93, "SNKN v0.11.2: 0.9986 Live AUROC (8/9 @ 0.1% FAR!) · PreScan: 0.9728 AUROC (3.8s)",
        transform=ax2.transAxes, ha="center", va="center", color="#7ee787", fontsize=8.2, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG, edgecolor="#30363d"),
    )

    fig.suptitle(
        "Verification Gate: Zero-Drift Numerical Parity & Real-Sky Supernova Recall Breakthrough",
        color=TEXT, fontsize=14, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.985, 0.93])
    out = OUT_DIR / "bench_parity_and_tier1_recall.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    return out


def main() -> None:
    p1 = make_chart1_pipeline_speedups()
    p2 = make_chart2_mlx_nax_m5max()
    p3 = make_chart3_parity_and_recall()
    print(f"Generated charts:\n  {p1}\n  {p2}\n  {p3}")


if __name__ == "__main__":
    main()
