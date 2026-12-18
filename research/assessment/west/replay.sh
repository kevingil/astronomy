#!/usr/bin/env bash
# Run in a scratch checkout with repeat-ifu and j0224-grism caches populated.
set -euo pipefail
cd "$(dirname "$0")"
west="$PWD"
root="$(git rev-parse --show-toplevel)"
export WEST_CACHE="${WEST_CACHE:-$root/xrayhunt_runs/west-deep}"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
if [[ "${1:-}" == fetch ]]; then
    for job in fetch other papers single catalogs extras radiofetch archive stray controlfetch museget finalsearch retry longslit xshooter headers xsalt xslinks xsfiles; do
        python "$job.py"
    done
fi
if [[ -n "${U:-}" ]]; then python sky.py; fi
(cd ../../repeat-ifu && python verify.py && python slitless/check.py && python "$west/psftest.py" && cd slitless && python "$west/grism.py")
for job in spectra dithers blanks morphology flexible nearby millimeter lyman gmos trace robustness; do
    python "$job.py"
done
python verify.py
