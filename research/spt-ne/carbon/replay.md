# Reproducing the carbon search

Use the [SPT northeast environment and native cubes](../) and the [adjacent pointing](../../spt-core/). The current directories contain the frozen discovery manifests. Verify these before any recalculation. Run from this directory with the parent Python environment.

```sh
python check.py
sha256sum -c freeze.sha256
python find.py
python profiles.py
python full.py 70 95
python sky.py
python direct.py
python gas.py
python controls.py
python imagefit.py
python register.py
python position.py
python light.py
python extent.py
python tailcheck.py
python angle.py
python map95.py
python repeat95.py
cd ../../spt-core/carbon
sha256sum -c freeze.sha256
python ../../spt-ne/carbon/find.py
python ../../spt-ne/carbon/profiles.py
python ../../spt-ne/carbon/map95.py
python ../../spt-ne/carbon/repeat95.py
```

For a fresh discovery replay, work in a separate scratch copy without the generated CSVs and manifests. Keep the original files for comparison. Both grids must match the earlier UV study. The two carbon directories share code and use their own relative paths to the UV module and detector inputs. Trial 95, the greater-than-five residual diagnostic, the extent measurements, registration refinements and fixed-redshift maps are follow-ups to the original selection. They do not provide new exposures. The [spatial controls](control-scores.csv) and [off-center controls](tail-scores.csv) are correlated.

Use the following commands for public archive lookups. Responses and cache availability can change. The NED request in the original set returned a JSON error with HTTP 200. Use the subsequent small cone instead.

```sh
python prior95.py
python alternate.py
python papers.py
python overlap95.py
python deep.py
```

The [Euclid schema queries](metadata.csv) identify the key used by the spectral file list. Run the following after the preceding archive steps. The last program is offline and uses the original MUSE inputs.

```sh
python specs.py
python metadata.py
python assoc.py
python collect.py
python neighbor.py
```

The final position comparison and narrow-profile audit reuse the existing extracted spectra.

```sh
python compare.py
python summary_plot.py
python alternatives.py
cd ../../spt-core/carbon
python ../../spt-ne/carbon/alternatives.py
```

Reproduce the [published image comparison](priority.md) with Poppler installed. The original PDF stays out of the project. Display references are specific to the page rendering and can vary with rasterizer versions.

```sh
python lens.py
python lensrefs.py
python figure8.py
python figure_alignment.py
```
