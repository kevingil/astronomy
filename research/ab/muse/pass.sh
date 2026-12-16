#!/bin/bash
# Run from research/ab/muse with the project environment active.
set -eu
field=${1:?choose ne, core or act}
python get.py "$field"
python - "$field" <<'PY'
from get import *
f=sys.argv[1]
a=read(f+'-inputs.csv')
if len(a)!=len(bands)*len(inventory(f)) or any(r['error'] for r in a):
    sys.exit('Incomplete archive download. Review the error column and retry the same field.')
PY
for stage in shared search extract vet doublet;do
    python "$stage.py" "$field"
done
