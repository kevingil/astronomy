#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
for script in field fit invert diagnostics overlap kinematics controls graphics nights transfer verify
do
    "${PYTHON:-python3}" "$script.py"
done
