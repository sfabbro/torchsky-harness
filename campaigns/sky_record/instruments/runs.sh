#!/bin/bash
# The runs behind ../results/instruments.json, as they were made: runs.sh NAME...
# $CAMERA_DATA holds the exposures (files/), the tables of the blurs, which blur_files of torchsky names (blurs/), and the
# lists of sources (lists/). The README says which. Each run writes $CAMERA_DATA/NAME.json and prints its table.
set -u
here=$(cd "$(dirname "$0")" && pwd)
cd "$CAMERA_DATA" || exit 1
one() {
  local name=$1
  shift
  python "$here/check.py" "$name.json" "$@"
}
for name in "$@"; do
  case $name in
    nircam) one $name files/jw01345002001_14201_0000[123]_nrcblong_cal.fits --blurs blurs --list lists/egs.csv --side 2000 ;;
    nircam_sw) one $name files/jw*_nrcb1_cal.fits --blurs blurs --list lists/egs.csv --side 2000 ;;
    acs) one $name files/jbeu7eh[37]q_flc.fits --blurs blurs --list lists/goods.csv --at 53.0374 -27.9003 --side 2500 ;;
    uvis) one $name files/iepl1ua[bd]q_flc.fits --blurs blurs --list lists/rxc.csv --at 342.1788 -44.5194 --side 2500 ;;
    ir) one $name files/ibeof*_flt.fits --blurs blurs --list lists/egs.csv --side 1500 ;;
    vis) one $name files/EUC_VIS*.fits --blurs blurs --list lists/goods.csv --at 53.1012 -27.7833 --side 2500 ;;
    y | j | h) one $name files/EUC_NIR_W-CAL-IMAGE_${name^^}*.fits --blurs blurs --list lists/goods.csv --at 53.1012 -27.7833 --side 2000 ;;
    wise) one $name files/*-w1-int-1b.fits --blurs blurs --list lists/goods.csv --at 53.10 -27.78 --side 1000 ;;
    wise_s) one $name files/*-w1-int-1b.fits --measure-blur 12 --list lists/goods.csv --at 53.10 -27.78 --side 1000 --cell 2 ;;
    nuv | fuv) one $name files/*-${name:0:1}d-cnt.fits.gz --blurs blurs --list lists/galex_$name.csv --side 1000 ;;
    xmm[123]) one $name files/P0604960401*IMAGE_$((${name:3} + 1))000.FTZ --list lists/xmm.csv --side 648 ;;
    ztf) one $name files/ztf_*_sciimg.fits --measure-blur 12 --list lists/cosmos.csv ;;
    *) echo "no run is called $name" >&2 ;;
  esac
done
