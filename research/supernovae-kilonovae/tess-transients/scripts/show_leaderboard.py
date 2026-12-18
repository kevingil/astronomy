#!/usr/bin/env python3
"""Pretty-print the hillclimbing leaderboard from experiments.tsv."""

from pathlib import Path
import pandas as pd

LEDGER = Path(__file__).resolve().parents[1] / "experiments.tsv"
df = pd.read_csv(LEDGER, sep="\t")
cols = [
    "split",
    "detector",
    "H_score",
    "rec_kn_faint_far01",
    "rec_sn_faint_far01",
    "m50_kn",
    "m50_sn",
    "real_sn_bright_rec",
    "ast_rej_far02",
    "flare_rej_far02",
    "thresh_far02",
]
print(df[cols].to_string(index=False))
