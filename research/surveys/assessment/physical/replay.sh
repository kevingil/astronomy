#!/usr/bin/env bash
# From an astronomy checkout, use bash research/assessment/physical/replay.sh [fetch].
set -euo pipefail
cd "$(dirname "$0")"
root="$(git rev-parse --show-toplevel)"
export ACT="${ACT:-$root/xrayhunt_runs/ab/act-physical}"
export INNER="${INNER:-$root/xrayhunt_runs/ab/inner}"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$root/xrayhunt_runs/mpl}"
if [[ "${1:-}" == fetch ]]; then
    python ../../spt0411-inner/skydex/findings/code/muse-spt0411-inner/archive.py "$INNER"
    python ../../act0414-200/skydex/findings/code/muse-act0414-200/archive.py "$ACT"
    for job in retrieve sky spt_imaging field_sample slits raw_slit template_data continuum; do
        python "$job.py"
    done
fi
for job in spt calibration mock frequency slit_range act act_spectra colors diagnostics recovery verify; do
    echo "Running $job"
    python "$job.py"
done
