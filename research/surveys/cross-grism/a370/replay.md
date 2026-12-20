# Abell 370 reproduction

From the [parent survey](../) with its saved observations and pairs, use a scratch copy. Start with `python -c "from pairs import products; products('A370')"`, then `python inputs.py A370` and `python models.py A370`. From this directory run the following steps in the repository's astronomy environment.

```sh
sha256sum -c protocol.sha256
python area.py
python compare.py
python prep.py F300M F335M
python stage.py
sha256sum -c freeze.sha256
python camera.py
python catalogs.py
python match.py
python known.py
python retry.py
python offsets.py
python programs.py
python literature.py
python prep.py F410M F460M
python validate.py
python overview.py
python bright.py
python motion.py
sha256sum -c controls.sha256
python controls.py
python check.py
```

The [launcher](stage.py) runs the [oxygen search](scan.py) as its inputs arrive. It also writes a manifest. Save the original separately to compare before validation. Each [science range](F300M.csv) records archive bytes and a second digest after filtering. [Calibration](calibration.csv) uses pipeline wavelength arrays in reference slits. The [on-detector test](area.py) checks both direct and dispersed positions. Wavelength dispersion is based on the embedded first-order models. The code does not correct for local object-specific deviations from the model.

The [image catalogs](cameras.csv) and large filtered grids stay in the cache. A fresh query may return different service results. [Proposal and paper requests](program-queries.csv) include references to MAGNIF, a separate program, and two failed Zenodo searches. [Additional queries](literature-queries.csv) used the 3538 investigator and the cluster name. [SIMBAD](known-queries.csv) covers the nine offsets selected on the discovery sample. The [retry](retry.csv) still failed for trial 5. The nearest-neighbor and literature checks are incomplete tests of priority.

The [proper motion check](motion.py) uses [Gaia metadata](gaia-queries.csv). The separate SIMBAD request for trial 6 failed. For the exploratory [reversed selection](balmer.md), run `sha256sum -c balmer.sha256`, `python balmer.py > balmer.log` and `python balmer_match.py` before the final audit.
