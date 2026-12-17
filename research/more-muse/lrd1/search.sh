#!/usr/bin/env bash
set -eu
test -s webb-images.csv
python shared.py stream early
if ! test -e freeze.sha256; then python run.py early; fi
sha256sum -c freeze.sha256
python shared.py stream late
python run.py late
