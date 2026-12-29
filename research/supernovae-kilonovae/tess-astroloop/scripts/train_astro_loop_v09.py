#!/usr/bin/env python3
"""Backward-compatible wrapper for canonical AstroCube v0.9.0 pretraining (`scripts/train_astro_cube_v09.py`)."""
from scripts.train_astro_cube_v09 import (
    MultiStreamV09Dataset,
    evaluate_v09_val,
    inject_faint_psf_and_rts_batch,
    main,
)

__all__ = ["MultiStreamV09Dataset", "evaluate_v09_val", "inject_faint_psf_and_rts_batch", "main"]

if __name__ == "__main__":
    main()
