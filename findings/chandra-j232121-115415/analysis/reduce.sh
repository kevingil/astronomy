#!/usr/bin/env bash
# Run from the parent of observation directories with CIAO activated.
set -euo pipefail
n=$1
cd "$n"
mkdir -p params
export PFILES="$PWD/params;${PFILES#*;}"
if [[ ! -s repro/acisf${n}_repro_evt2.fits ]]; then
 chandra_repro indir=. outdir=repro check_vf_pha=yes pix_adj=edser badpixel=yes asol_update=yes clobber=yes verbose=2
fi
cd repro
e=acisf${n}_repro_evt2.fits
b=acisf${n}_repro_bpix1.fits
a=( *asol1.fits* )
m=( *msk1.fits* )
[[ ${#a[@]} == 1 && ${#m[@]} == 1 && -s $a && -s $m && -s $e && -s $b ]]
punlearn ardlib
acis_set_ardlib "$b" verbose=0
skypos(){
 punlearn dmcoords
 dmcoords "$e" asolfile="$a" option=cel celfmt=deg ra="$1" dec="$2" verbose=0
}
skypos 350.3388696281124 11.904224313627221
x=$(pget dmcoords x)
y=$(pget dmcoords y)
skypos 350.33897288 11.90414128
u=$(pget dmcoords x)
v=$(pget dmcoords y)
chip=$(pget dmcoords chip_id)
echo "$x $y $u $v $chip" > coords.txt
src="circle($x,$y,4.06504065)"
bg="annulus($x,$y,12.19512195,30.48780488)"
specextract infile="$e[sky=$src]" outroot=src bkgfile="$e[sky=$bg]" asp="$a" mskfile="$m" badpixfile="$b" dafile=CALDB weight=no refcoord="350.33897288,11.90414128" correctpsf=no bkgresp=no grouptype=NONE parallel=no clobber=yes verbose=2
# Evaluate the offset of the discovery aperture with respect to a common source position.
grid=$(awk -v x="$x" -v y="$y" 'BEGIN {printf "%d:%d:#320,%d:%d:#320",int(x)-40,int(x)+40,int(y)-40,int(y)+40}')
stamp=$(awk -v x="$x" -v y="$y" 'BEGIN {printf "%d:%d:#32,%d:%d:#32",int(x)-8,int(x)+8,int(y)-8,int(y)+8}')
dmcopy "$e[bin x=${stamp%,*},y=${stamp#*,}]" sky.fits clobber=yes
for choice in fixed wide centered;do
 region=$src
 if [[ $choice == wide ]];then region="circle($x,$y,6.09756098)";fi
 if [[ $choice == centered ]];then region="circle($u,$v,4.06504065)";fi
 arfcorr infile=sky.fits arf=src.arf outfile="$choice.arf" region="$region" x="$u" y="$v" energy=0 e_step=25 nfracpix=4 clobber=yes
done
asphist infile="$a" outfile=asp.fits evtfile="$e[ccd_id=$chip]" dtffile=NONE clobber=yes
for en in 1.5 4.0;do
 mkinstmap outfile="inst$en.fits" spectrumfile=NONE monoenergy="$en" pixelgrid="1:1024:#1024,1:1024:#1024" obsfile="$e" detsubsys="ACIS-$chip" grating=NONE maskfile="$m" pbkfile=NONE dafile=CALDB clobber=yes
 mkexpmap asphistfile=asp.fits outfile="exp$en.fits" instmapfile="inst$en.fits" xygrid="$grid" normalize=no useavgaspect=no clobber=yes
done
echo "Completed $n"
