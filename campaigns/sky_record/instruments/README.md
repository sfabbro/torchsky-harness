# One test for every camera

torchsky opens the files of a camera by its entry in a table of instruments (`src/torchsky/_data/instruments.toml`). An entry
says how values become light and noise, and how far off the place, the scale and the blur of an exposure may be. `check.py`
holds each of these statements against real exposures. It needs no code for a camera, so a new entry can be tried as soon as a
few of its files are at hand:

```bash
python check.py OUT.json exposure1.fits exposure2.fits exposure3.fits --blurs BLURS --list gaia.csv --instruments mine.toml
```

- Two or more exposures of one filter that overlap tell most. The entry then has to hold for light that both saw.
- `BLURS` is the folder with the tables that `torchsky.experimental.telescopes.blur_files` names. `--measure-blur 12` measures
  the blur of every exposure from the stars of the list instead.
- `gaia.py RA DEC RADIUS gaia.csv` writes the stars of Gaia DR4 around a place.
- A run takes one to thirteen minutes on two processor cores.

`test_check.py` gives the script made-up exposures with a wrong place, scale, noise and blur, and it has to find each.

## The cameras of the table

`runs.sh` has the commands, and `../results/instruments.json` the numbers of every exposure. They were made on 27 December 2026
with torchsky's pull request 42 at b690883. The runs of NIRCam F444W, ACS, Euclid VIS, GALEX, XMM and ZTF were made a few commits
before. The values and noises that they read are the same. "of" stands before what the entry states. The number in brackets
counts sources or stars.

| Band | Exposures | Scatter of values | of points | Off the list, arcsec | Off each other, arcsec | Scale off by | Over the list | Faint light | Bright light off by | Blur leaves |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F444W | 3 | 0.97, 0.98 | 1.06 |  | 0.002 ± 0.000 of 0.3 | 0.1% ± 0.1% of 1.0% |  | 0.97 (389) | 0.3% of 2.1% (270) |  |
| F115W | 3 | 0.97, 0.98 | 1.15 |  | 0.002 ± 0.000 of 0.3 | 0.4% ± 0.6% of 1.0% |  | 1.12 (49) | 0.0% of 3.1% (5) |  |
| ACS F814W | 2 | 1.07, 1.09 | 1.06 | 0.582 of 0.5 (4) | 0.005 ± 0.000 of 0.5 | 1.3% ± 0.7% of 1.0% |  | 0.95 (56) | 1.6% of 4.1% (11) |  |
| UVIS F606W | 4 | 1.09, 1.10 | 1.02 | 0.012 of 0.02 (10) | 0.001 ± 0.000 of 0.02 | 0.6% ± 1.1% of 1.0% |  | 1.90 (29) | 2.8% of 3.1% (21) |  |
| IR F160W | 3 | 0.86, 0.87 | 0.91 |  | 0.045 ± 0.000 of 0.5 | 0.3% ± 0.2% of 1.0% |  | 1.14 (182) | 0.5% of 2.1% (70) |  |
| Euclid VIS | 3 | 1.01, 1.01 | 0.98 | 0.005 ± 0.027 of 0.01 (10) | 0.006 ± 0.000 of 0.01 | 0.2% ± 0.6% of 1.0% |  | 1.23 (156) | 1.7% of 1.1% (37) | 9.0% (3) |
| Euclid Y | 3 | 1.09, 1.12 | 1.15 | 0.035 ± 0.029 of 0.01 (21) | 0.006 ± 0.001 of 0.01 | 1.1% ± 0.7% of 1.0% |  | 1.41 (126) | 2.3% of 0.8% (32) | 3.0% (8) |
| Euclid J | 3 | 1.08, 1.11 | 1.08 | 0.033 ± 0.048 of 0.01 (23) | 0.007 ± 0.001 of 0.01 | 0.8% ± 0.5% of 1.0% |  | 1.19 (179) | 3.0% of 0.8% (59) | 1.9% (7) |
| Euclid H | 3 | 1.09, 1.13 | 1.14 | 0.016 ± 0.030 of 0.01 (27) | 0.003 ± 0.000 of 0.01 | 0.1% ± 0.4% of 1.0% |  | 1.26 (245) | 2.0% of 0.8% (90) | 2.2% (11) |
| WISE W1 | 3 | 0.86, 0.88 | 0.99 | 0.148 ± 0.012 of 0.15 (718) | 0.121 ± 0.004 of 0.15 | 0.4% ± 0.2% of 1.0% |  | 0.98 (262) | 1.3% of 1.7% (117) | 11.4% (27) |
| WISE W1, blur of its stars | 3 | 0.86, 0.88 | 0.96 | 0.117 ± 0.014 of 0.15 (548) | 0.076 ± 0.006 of 0.15 | 0.5% ± 0.3% of 1.0% |  | 0.86 (224) | 1.6% of 3.3% (94) | 5.0% (23) |
| GALEX NUV | 2 | 0.85, 1.01 | 1.11 | 0.114 ± 0.038 of 0.5 (211) | 0.101 ± 0.006 of 0.5 | 0.2% ± 0.2% of 5.0% | 1.058 (17) | 1.08 (156) | 0.0% of 2.0% (25) | 5.9% (12) |
| GALEX FUV | 2 | 1.23, 1.00 | 0.92 | 0.377 ± 0.087 of 0.5 (45) | 0.354 ± 0.022 of 0.5 | 0.9% ± 2.0% of 5.0% | 1.057 (1) | 0.66 (26) |  | 12.8% (2) |
| XMM MOS 0.5-1 keV | 2 | 0.01, 1.02 | 0.91 | 1.608 of 1 (3) | 0.115 ± 0.227 of 1 |  |  |  |  |  |
| XMM pn 0.5-1 keV | 1 | 1.05, 1.02 | 0.92 | 1.159 ± 0.624 of 1 (8) |  |  |  |  |  |  |
| XMM MOS 1-2 keV | 2 | 1.03, 1.01 | 0.88 | 1.019 of 1 (4) | 0.079 ± 0.206 of 1 |  |  |  |  |  |
| XMM pn 1-2 keV | 1 | 0.87, 1.01 | 0.97 | 0.847 of 1 (3) |  |  |  |  |  |  |
| XMM MOS 2-4.5 keV | 2 | 1.24, 1.01 | 0.94 | 0.416 of 1 (1) | 0.201 ± 0.310 of 1 |  |  |  |  |  |
| XMM pn 2-4.5 keV | 1 | 0.81, 1.00 | 0.95 | 0.870 of 1 (2) |  |  |  |  |  |  |
| ZTF_r | 4 | 1.01, 1.01 | 1.01 | 0.054 ± 0.008 of 0.1 (366) | 0.007 ± 0.001 of 0.1 | 1.8% ± 0.2% of 3.0% |  | 0.94 (65) | 1.0% of 1.3% (73) | 1.6% (119) |

How to read it:

- **Noise.** The scatter of values is that of the difference between two values that are close, over the stated noise: first of
  the middle 68%, then the root mean square. The scatter of points is that of the light of a point at a thousand empty places.
  One is right. The two can differ. In WISE and in Hubble's infrared camera, neighbouring values are more alike than their noise
  allows, most likely because pixels share charge, and the light of points is right.
- **Place.** An entry with 0.3 or 0.5 arcsec stands for exposures that nobody has lined up with Gaia.
- **Faint light** is how much the light of a source at signal-to-noise 10 to 30 differs between exposures, over its error. It is
  above one for two reasons that are no fault of an entry. Where the blur is hardly wider than a pixel (Euclid), the light of a
  source in a single exposure depends on its place in a pixel, by about 3%. And a galaxy that lost some of its values to cosmic
  rays has another light as a point: in Hubble's UVIS camera, sources that lost at most two of their 25 middle values differ by
  1.1 times their error, and the others by 2 to 3 times.
- **Bright light** has no noise left, so it shows the error of the blur. Exposures with small offsets show less of it than there
  is, because a source falls on nearly the same part of the detector every time. In single exposures of Euclid's infrared camera
  it is 2 to 3%, more than the 0.8% that the entry states. That number holds for the sum of a date, over which most of it averages
  out.
- **Blur leaves** is what a fit of level, light and place leaves of lone bright stars, as a share of each star.

## What the test has found

Each of these is now in an entry, in the reader, or in a function of the library.

| Camera | What its documents do not say |
| --- | --- |
| JWST NIRCam | The calibrated files hold bright cosmic rays without a flag. So the test counts only sources that two exposures show |
| Hubble | `WCSNAME` tells how an exposure was placed: to 0.01 arcsec if it names Gaia. The two of ACS here, placed with an old catalogue of guide stars, are 0.8 arcsec off |
| Hubble WFC3, Euclid's infrared camera | Some values that are flagged as bad have next to no stated noise. A mean of the noise that counts them is wrong by up to 190 times |
| WISE | One value in 25,000 has such a noise without a flag. Places are off by 0.15 arcsec, where the header says 0.014. The public tables of the blur are 4% wider than the stars |
| Euclid's infrared camera | The noise images count 0.83 to 0.97 of the light as variance, another number for each detector |
| GALEX | The start of an exposure counts seconds from 1970. The exposure is -1.1e30 outside of the field. The flag for hot spots covers most of a sum of visits and spoils nothing there |
| ZTF | The noise that gain and read noise in the header give is 4 to 13% too small. The archive's picture of the blur leaves 9 to 12% of a star, one from the stars themselves 1.6% |
| XMM | The background is 1e-5 where it has no value. The blur is 5 to 15% wider than the profile of the calibration files |

It also found that `calibrate` of torchsky 0.7.0 shifted the scales of exposures by 2 to 7% if the sky beside them was a plain one
made from the same exposures. Pull request 42 repairs this.

## The exposures

All are public. `lists/` holds stars of Gaia DR4 around each field (`gaia.py`), but for GALEX and XMM.

| Run | Files | Where |
| --- | --- | --- |
| `nircam`, `nircam_sw` | JWST `jw01345002001`: `14201_0000[123]_nrcblong`; `02201_00002`, `04201_00001` and `04201_00003` of `nrcb1` | MAST |
| `acs` | `jbeu7eh3q`, `jbeu7eh7q` (`_flc`) | MAST |
| `uvis` | `iepl1uabq`, `iepl1uadq` (`_flc`), of a cluster of galaxies | MAST |
| `ir` | `ibeof1jrq`, `ibeof1jvq`, `ibeofrmhq` (`_flt`), the last one turned by 22 degrees | MAST |
| `vis` | Euclid DR1, observation 2964 of 3 August 2024, dithers 0 to 2, quadrant `3-3.G` | IRSA |
| `y`, `j`, `h` | The same observation, detector `DET32` | IRSA |
| `wise`, `wise_s` | `01213a053`, `01314a081`, `01318b081` of W1, with the blur of the archive and with that of their stars | IRSA |
| `nuv`, `fuv` | GALEX visits 41 and 60 of `CDFS_00`. The list is the catalogue of the sum of its visits | MAST |
| `xmm1`, `xmm2`, `xmm3` | Observation 0604960401 at 0.5-1, 1-2 and 2-4.5 keV. The list is ESA's catalogue of XMM's sources | XSA |
| `ztf` | Field 468, detector 3, quadrant 2 in r: 4 and 16 January, 14 February and 7 March 2020 | IRSA |
