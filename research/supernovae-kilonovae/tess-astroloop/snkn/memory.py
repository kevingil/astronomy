"""Unified Memory & Apple Silicon MPS monitor + hard OOM safety guard.

Prevents macOS unified-memory OOM crashes by:
  1. Capping PyTorch MPS per-process wired memory via set_per_process_memory_fraction.
  2. Tracking live macOS vm_stat (free/inactive/wired/compressed), process RSS, and
     MPS allocated/driver memory.
  3. Triggering gc.collect() + torch.mps.empty_cache() when available RAM dips below
     a safety threshold, and raising a clean MemoryError before macOS can panic.
"""

from __future__ import annotations

import gc
import re
import resource
import subprocess
import sys
from typing import Any

import torch


def get_memory_stats() -> dict[str, float]:
    """Return live macOS system RAM + process RSS + PyTorch MPS memory in GB."""
    stats: dict[str, float] = {
        "free_gb": 0.0,
        "inactive_gb": 0.0,
        "avail_gb": 0.0,
        "wired_gb": 0.0,
        "compressed_gb": 0.0,
        "rss_gb": 0.0,
        "mps_alloc_gb": 0.0,
        "mps_driver_gb": 0.0,
    }

    # Process peak RSS (bytes on macOS, KiB on Linux)
    try:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        stats["rss_gb"] = round(ru / (1024.0**3) if sys.platform == "darwin" else ru / (1024.0**2), 2)
    except Exception:
        pass

    # macOS vm_stat
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["vm_stat"], timeout=2).decode("utf-8", errors="ignore")
            m_ps = re.search(r"page size of (\d+) bytes", out)
            ps = int(m_ps.group(1)) if m_ps else 16384
            pages = {
                m.group(1).strip(): int(m.group(2)) * ps / (1024.0**3)
                for m in re.finditer(r"Pages ([^:]+):\s+(\d+)", out)
            }
            free_g = pages.get("free", 0.0)
            inact_g = pages.get("inactive", 0.0)
            spec_g = pages.get("speculative", 0.0)
            wired_g = pages.get("wired down", 0.0)
            comp_g = pages.get("occupied by compressor", 0.0)
            stats["free_gb"] = round(free_g, 2)
            stats["inactive_gb"] = round(inact_g, 2)
            stats["avail_gb"] = round(free_g + inact_g + spec_g, 2)
            stats["wired_gb"] = round(wired_g, 2)
            stats["compressed_gb"] = round(comp_g, 2)
        except Exception:
            pass

    # PyTorch MPS allocator telemetry
    try:
        if torch.backends.mps.is_available():
            stats["mps_alloc_gb"] = round(torch.mps.current_allocated_memory() / (1024.0**3), 2)
            stats["mps_driver_gb"] = round(torch.mps.driver_allocated_memory() / (1024.0**3), 2)
    except Exception:
        pass

    return stats


def configure_mps_memory_cap(fraction: float = 0.40) -> None:
    """Hard-cap PyTorch MPS memory pool so Metal wired allocations cannot crash macOS."""
    try:
        if torch.backends.mps.is_available() and hasattr(torch.mps, "set_per_process_memory_fraction"):
            torch.mps.set_per_process_memory_fraction(float(fraction))
    except Exception:
        pass


def format_memory_status(stats: dict[str, float] | None = None) -> str:
    s = stats or get_memory_stats()
    base = f"RAM avail={s['avail_gb']:.1f}GB wired={s['wired_gb']:.1f}GB rss={s['rss_gb']:.1f}GB"
    if s["mps_driver_gb"] > 0.01 or s["mps_alloc_gb"] > 0.01:
        base += f" | MPS alloc={s['mps_alloc_gb']:.1f}GB drv={s['mps_driver_gb']:.1f}GB"
    return base


def check_memory_guard(
    min_avail_gb: float = 10.0,
    hard_abort_gb: float = 5.5,
    tag: str = "",
) -> dict[str, float]:
    """Monitor available unified RAM; flush GC/MPS caches if low, abort cleanly before OS OOM."""
    s = get_memory_stats()
    if s["avail_gb"] > 0.0 and s["avail_gb"] < min_avail_gb:
        gc.collect()
        try:
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass
        s = get_memory_stats()
        prefix = f"[MEM-GUARD {tag}]" if tag else "[MEM-GUARD]"
        print(f"  {prefix} Low available RAM after GC/cache flush: {format_memory_status(s)}", flush=True)
        if s["avail_gb"] < hard_abort_gb:
            raise MemoryError(
                f"Hard OOM safety abort ({tag}): avail_gb={s['avail_gb']:.2f} < {hard_abort_gb:.2f} GB "
                f"(wired={s['wired_gb']:.2f}GB, mps_drv={s['mps_driver_gb']:.2f}GB)"
            )
    return s
