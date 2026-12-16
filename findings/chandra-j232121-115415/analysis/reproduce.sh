#!/usr/bin/env bash
# Use a fresh scratch directory. Run this part with CIAO activated after chandra.py.
set -eu
out=$(cd "$(dirname "$0")" && pwd)
ciaover
for obs in 28066 28067 28068 28069 28070 30474 30584 28071; do
 bash "$out/reduce.sh" "$obs" > "$obs.log" 2>&1
done
bash "$out/check_vf.sh" > vf.log 2>&1
