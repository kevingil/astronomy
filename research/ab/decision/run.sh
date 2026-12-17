#!/bin/sh
# Run from an environment with the dependencies listed in the candidate package.
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1
export INNER="$PWD/../../../xrayhunt_runs/ab/inner"
unset MUSE_CACHE
code=../../../research/spt0411-inner/skydex/findings/code/muse-spt0411-inner
python3 "$code/archive.py" "$INNER"
(cd ../muse && python3 -c 'import get; get.cache.mkdir(parents=True, exist_ok=True); assert all(not get.item(("core", j, 7050))["error"] for j in range(4))')
(cd ../inversion && python3 field.py)
for script in acquire stars arc maps strength simultaneous magnesium predictions cases verify
do
  python3 "$script.py"
done
python3 "$code/lens_check.py" "$INNER"
