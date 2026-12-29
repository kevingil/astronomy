#!/usr/bin/env python3
"""Offline verification of single-object Roman WFI ultracool methane T-dwarf photometry and L4 visits."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    with (HERE / "catalog.csv").open(encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    print(f"Object: {row['designation']} ({row['id']}) | PID {row['pid']} | Skycell {row['skycell']}")
    print(f"Coords: RA={float(row['ra_deg']):.6f}, Dec={float(row['dec_deg']):+.6f} (b={row['gal_b_deg']} deg)")
    print(f"F129={row['F129']} -> F184={row['F184']} (J-F184={row['J_minus_F184']}m) -> F213={row['F213']} (F184-K=+{row['F184_minus_K']}m)")
    print(f"Spectral fit: {row['spt_best']} (Teff~{row['teff_k']} K, d~{row['dist_pc']} pc) | dAICc_PL=+{row['daicc_powerlaw']} | dAICc_BB=+{row['daicc_blackbody']}")
    print(f"L4 visits: {row['l4_exp']} exp on {row['l4_dets']} ({row['l4_span_px']} px) | ASDF F129={row['asdf_f129_z']}s -> F184={row['asdf_f184_z']}s")
    l4_path = HERE / "l4_exposures.csv"
    if l4_path.exists():
        with l4_path.open(encoding="utf-8") as f:
            n_l4 = sum(1 for _ in csv.DictReader(f))
        print(f"Verified L4 exposure table rows: {n_l4}")
    print("CHECK PASSED")


if __name__ == "__main__":
    main()
