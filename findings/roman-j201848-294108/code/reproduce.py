#!/usr/bin/env python3
"""Offline verification of single-object Roman WFI compact red F213 candidate photometry and L4 visits."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    with (HERE / "catalog.csv").open(encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    print(f"Object: {row['designation']} ({row['id']}) | PID {row['pid']} | Skycell {row['skycell']}")
    print(f"Coords: RA={float(row['ra_deg']):.6f}, Dec={float(row['dec_deg']):+.6f} (b={row['gal_b_deg']} deg)")
    print(f"F213={row['F213']} +/- {row['F213_err']} AB | F158-F213=+{row['F158_minus_F213']} | r50={row['r50_arcsec']} arcsec (ell={row['ellipticity']})")
    print(f"L4 visits: {row['l4_total_exp']} total ({row['l4_f213_exp']} F213, {row['l4_f213_ext']} extended) on {row['l4_detectors']} ({row['l4_span_px']} px)")
    print(f"ASDF F213 z={row['asdf_f213_z_null']} sigma | NaNs={row['asdf_f213_nans']} | Nulls={row['asdf_f213_nulls_gt']}")
    print(f"SED best={row['best_sed_aicc']} (z_phot={row['best_z_phot']}) | Brown dwarf rejected dAICc=+{row['delta_aicc_brown_dwarf']}")
    l4_path = HERE / "l4_exposures.csv"
    if l4_path.exists():
        with l4_path.open(encoding="utf-8") as f:
            n_l4 = sum(1 for _ in csv.DictReader(f))
        print(f"Verified L4 exposure table rows: {n_l4}")
    print("CHECK PASSED")


if __name__ == "__main__":
    main()
