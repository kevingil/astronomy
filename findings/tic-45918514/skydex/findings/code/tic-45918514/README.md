# CD-40 5673 (`Hen 3-349` / `TIC 45918514`) Reproducibility Package

Reproduces the 11.50-year joint Gaia DR4 (`2014–2020`, `gaia_dr4_epoch_phot.csv`) + MIT QLP TESS (`2021–2025`, `qlp_binned_lc.csv`) orbital period (`31.1089 d`), `2P` vs `P` unequal-minima `ΔBIC`, chromatic `A₂` scaling (`BP → G → RP → TESS`), 1,000-trial phase-shuffle null control, 2-PSF deblending (`tesscut_deblend.csv`), and 4-panel diagnostic SVG.

## Run

```bash
python3 findings/code/tic-45918514/analyze.py
python3 findings/code/tic-45918514/figure.py
```
