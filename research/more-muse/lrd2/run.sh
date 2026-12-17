#!/usr/bin/env bash
set -eu
for i in {1..100}; do if test -s webb-images.csv; then break; fi; sleep 2; done
test -s webb-images.csv
python stream.py early
if ! test -e freeze.sha256; then python screen.py early; fi
sha256sum -c freeze.sha256
if ! test -e blue.sha256; then python blue.py early; fi
python stream.py late
python screen.py late
python blue.py late
python check.py
