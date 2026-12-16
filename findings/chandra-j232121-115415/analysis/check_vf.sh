#!/usr/bin/env bash
set -eu
for n in 28070 30584 28071;do
 mkdir -p "$n/nopar"
 export PFILES="$PWD/$n/nopar;${PFILES#*;}"
 chandra_repro indir="$n" outdir="$PWD/$n/unfiltered" check_vf_pha=no pix_adj=edser badpixel=yes asol_update=yes clobber=yes verbose=1
done
