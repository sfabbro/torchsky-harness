# Defect finders on public frames

652 public frames, thirteen public tools and two versions of torchsky. New since
[27 December](../20261227_defect_finders/README.md): Hubble (ACS and WFC3), satellites known from their
orbits, weightmask 0.4.1 for cosmic rays as well, odle, and all trail finders on MeerLICHT.

For cosmic rays from the ground torchsky is the best tool, or within 2.1 points of the best, on every
group of frames, and it finds the most hits of dark frames on all four kinds of detectors. **On Hubble
deepCR is better**, with the model that it learned from ACS: 99.2% of its flags are right on ACS where
it finds 95% of the pixels, and 95.2% of torchsky's. On WFC3 it is 99.8% against 98.9%.

For trails torchsky finds 431 of 450 labelled pieces and draws 30 lines that have no label. odle is
next, with 351 pieces and 6 such lines. pyradon finds 431 pieces as well, but draws 15,426 lines beside
them.

Two versions of torchsky are in the tables: the one of this commit, and the one that is in main since
28 December 2026 (*before*). The new one was asked once, when it was final. What each had seen of the
frames is written in the guide, under "What torchsky had seen". Its answers were made just before its
commits were moved onto the present main. 41 of the 652 frames were asked again after that, and all 41
answers are the same bit by bit.

Every tool got the same pixels and was judged on the same labels, with its defaults, on one CPU
thread. The frames, the labels, the scores and what torchsky had seen of the frames are described
in [Finders of cosmic rays and of trails](../../../docs/defect-benchmarks.md).

## Cosmic rays

How pure the flags of a tool are where it finds 95% of the pixels of hits. The two versions of
L.A.Cosmic and weightmask have no threshold to follow, so they are in the second table only.

| tool | MegaCam | OmegaCAM | LCO 0.4 m | LCO 1 m | LCO 2 m | Hubble ACS | Hubble WFC3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `torchsky` | 99.8% | 79.5% | 97.3% | 99.8% | 99.7% | 95.2% | 98.9% |
| `torchsky`, before | 99.7% | 83.3% | 97.4% | 99.9% | 99.6% | 87.3% | 75.8% |
| `cosmic-conn` | 98.9% | 36.7% | 99.4% | 99.9% | 99.8% | 68.1% | 98.5% |
| `cosmic-conn-acs` | 98.7% | 0.0% | 99.1% | 99.9% | 99.8% | 53.3% | 97.3% |
| `deepcr-acs` | 99.8% | 57.1% | 0.6% | 99.9% | 71.3% | 99.2% | 99.8% |
| `deepcr-uvis` | 29.5% | 0.8% | 0.1% | 72.2% | 97.0% | 81.2% | 99.2% |
| `deepcr-decam` | 96.0% | 51.0% | 25.9% | 92.2% | 9.4% | 34.4% | 83.1% |
| `maximask` | 61.5% | 0.4% | 6.9% | 99.0% | 89.5% | 90.8% | 98.2% |

Pixels of hits found / flagged pixels that are hits, at the default of each tool:

| tool | MegaCam | OmegaCAM | LCO 0.4 m | LCO 1 m | LCO 2 m | Hubble ACS | Hubble WFC3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `torchsky` | 97.0% / 99.6% | 93.7% / 98.7% | 95.6% / 97.3% | 99.8% / 99.2% | 99.2% / 99.4% | 92.8% / 98.5% | 93.2% / 99.7% |
| `torchsky`, before | 97.0% / 99.5% | 93.3% / 99.8% | 95.7% / 97.4% | 99.8% / 99.2% | 99.2% / 99.3% | 92.4% / 97.9% | 91.0% / 99.6% |
| `cosmic-conn` | 73.7% / 100.0% | 68.2% / 99.7% | 89.7% / 99.8% | 96.1% / 99.9% | 95.1% / 99.8% | 65.1% / 82.8% | 60.7% / 100.0% |
| `cosmic-conn-acs` | 72.0% / 100.0% | 66.7% / 99.8% | 85.3% / 99.7% | 94.5% / 99.9% | 93.1% / 99.9% | 71.8% / 72.2% | 68.7% / 99.8% |
| `deepcr-acs` | 94.1% / 99.8% | 91.2% / 97.9% | 60.9% / 35.6% | 99.2% / 99.4% | 99.2% / 20.1% | 95.6% / 99.0% | 92.6% / 99.9% |
| `deepcr-uvis` | 94.0% / 62.6% | 91.0% / 26.0% | 64.7% / 3.1% | 96.6% / 56.3% | 98.8% / 59.0% | 94.4% / 83.5% | 94.7% / 99.4% |
| `deepcr-decam` | 95.7% / 94.8% | 91.8% / 62.7% | 98.8% / 7.0% | 97.6% / 82.2% | 96.5% / 8.6% | 89.8% / 44.1% | 83.2% / 91.0% |
| `maximask` | 85.3% / 98.2% | 76.8% / 97.7% | 65.8% / 91.5% | 95.4% / 98.8% | 89.2% / 98.2% | 88.9% / 97.6% | 93.4% / 98.9% |
| `astroscrappy` | 81.0% / 68.8% | 80.0% / 29.0% | 64.3% / 8.2% | 89.5% / 66.0% | 96.5% / 79.6% | 82.2% / 58.5% | 79.9% / 96.9% |
| `lacosmic` | 85.5% / 57.8% | 88.5% / 27.1% | 47.2% / 3.7% | 84.5% / 48.4% | 99.0% / 67.1% | 88.7% / 64.7% | 89.0% / 95.1% |
| `weightmask` | 88.2% / 99.9% | 86.6% / 99.1% | 58.9% / 89.8% | 93.8% / 99.1% | 98.3% / 99.8% | 84.5% / 98.6% | 86.1% / 99.7% |

False hits per million pixels / pixels of stars that are flagged:

| tool | MegaCam | OmegaCAM | LCO 0.4 m | LCO 1 m | LCO 2 m | Hubble ACS | Hubble WFC3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `torchsky` | 0.062 / 0 | 0.036 / 4 | 1.1 / 94 | 0.13 / 35 | 0.22 / 43 | 50 / 263 | 18 / 163 |
| `torchsky`, before | 0.027 / 0 | 0 / 0 | 1.0 / 51 | 0.098 / 24 | 0.19 / 34 | 67 / 146 | 22 / 162 |
| `cosmic-conn` | 0 / 0 | 0.024 / 19 | 0.13 / 2 | 0.022 / 2 | 0.048 / 0 | 5.3 / 74269 | 0.045 / 860 |
| `cosmic-conn-acs` | 0 / 0 | 0.072 / 3 | 0.17 / 0 | 0.027 / 2 | 0.048 / 0 | 13 / 99612 | 0.23 / 3442 |
| `deepcr-acs` | 0.041 / 1 | 1.2 / 1 | 91 / 343 | 0.36 / 1884 | 47 / 1097 | 8.7 / 706 | 0.045 / 417 |
| `deepcr-uvis` | 182 / 1145 | 105 / 165 | 2444 / 1844 | 67 / 6868 | 85 / 2066 | 260 / 46062 | 58 / 452 |
| `deepcr-decam` | 1.3 / 220 | 2.3 / 2491 | 741 / 553 | 4.0 / 2955 | 26 / 1626 | 156 / 135329 | 49 / 10177 |
| `maximask` | 0.082 / 0 | 0.3 / 2 | 4.3 / 4 | 0.26 / 11 | 0.43 / 16 | 11 / 910 | 10 / 552 |
| `astroscrappy` | 11 / 98 | 9.0 / 159 | 553 / 2612 | 25 / 17197 | 19 / 2941 | 304 / 147945 | 41 / 3457 |
| `lacosmic` | 11 / 3888 | 13 / 1278 | 546 / 1172 | 26 / 11533 | 19 / 2310 | 199 / 15383 | 29 / 642 |
| `weightmask` | 0 / 8 | 0.018 / 104 | 3.9 / 284 | 0.25 / 83 | 0.048 / 177 | 1.2 / 4478 | 0.045 / 1592 |

- Cosmic-CoNN is best on the telescopes that it learned from. deepCR with its model for Hubble ACS is as
  good as any on MegaCam and on the 1 m telescopes, and the best on both cameras of Hubble. Its model
  for WFC3 comes second on that camera, and is far behind on most frames from the ground. Cosmic-CoNN's
  model for ACS is level with the best on the 1 m and 2 m telescopes, but not on ACS itself.
- OmegaCAM is hard for all: where they find 95% of the pixels of hits there, 20% of the flags of
  torchsky are wrong, 43% of those of deepCR and 63% of those of Cosmic-CoNN. The new version of
  torchsky is worse there than the one before (79.5% against 83.3%).
- weightmask rarely flags what is no hit. It misses more than most: 12% of the pixels on MegaCam and
  41% on the 0.4 m telescopes.
- Stars of Hubble are as sharp as hits. On the 24 windows torchsky flags 426 pixels of stars, deepCR
  with its model for ACS 1,123, MaxiMask 1,462, weightmask 6,070 and astroscrappy 151,402.
- With their defaults, the two versions of L.A.Cosmic flag thousands of star pixels where stars are
  sharp.

### Hits of dark frames

What nobody but the detector made: hits of dark frames of half an hour, added to exposures of the sky
with the same detector. No tool learned from these cameras but the present version of torchsky. Share of
the pixels of hits that a tool finds where 95% of its flags are right (– if it has no threshold at which
they are):

| tool | FORS2, thin | FORS2, thick | VIMOS | WFI |
| --- | ---: | ---: | ---: | ---: |
| `torchsky` | 96.5% | 99.7% | 98.9% | 98.4% |
| `torchsky`, before | 86.6% | 96.6% | 97.7% | 99.0% |
| `cosmic-conn` | – | 99.5% | 93.0% | 97.4% |
| `cosmic-conn-acs` | 4.3% | 96.6% | 81.0% | 97.2% |
| `deepcr-acs` | 90.9% | 98.6% | 79.0% | 48.7% |
| `deepcr-uvis` | 88.9% | 92.4% | 88.0% | 97.6% |
| `deepcr-decam` | – | 98.3% | – | – |
| `maximask` | 1.4% | 6.5% | 93.8% | 90.1% |

Pixels of hits found / flagged pixels that are hits, at the default of each tool:

| tool | FORS2, thin | FORS2, thick | VIMOS | WFI |
| --- | ---: | ---: | ---: | ---: |
| `torchsky` | 93.8% / 99.2% | 98.1% / 99.7% | 97.1% / 99.7% | 98.4% / 96.8% |
| `torchsky`, before | 83.0% / 99.3% | 94.9% / 99.7% | 95.0% / 99.7% | 98.4% / 98.9% |
| `cosmic-conn` | 21.3% / 45.5% | 84.0% / 100.0% | 78.5% / 99.5% | 72.8% / 99.9% |
| `cosmic-conn-acs` | 46.9% / 73.8% | 82.9% / 100.0% | 72.2% / 98.3% | 71.9% / 99.9% |
| `deepcr-acs` | 93.4% / 92.4% | 97.8% / 98.3% | 82.5% / 90.5% | 93.3% / 65.0% |
| `deepcr-uvis` | 93.9% / 85.2% | 87.7% / 97.3% | 91.8% / 83.7% | 98.1% / 93.2% |
| `deepcr-decam` | 91.3% / 17.2% | 97.8% / 96.4% | 98.1% / 39.4% | 92.7% / 23.9% |
| `maximask` | 11.4% / 29.5% | 24.9% / 64.2% | 82.1% / 99.7% | 81.6% / 99.7% |
| `astroscrappy` | 87.4% / 70.8% | 93.0% / 98.4% | 84.0% / 87.4% | 83.1% / 69.4% |
| `lacosmic` | 93.8% / 63.5% | 98.1% / 95.8% | 87.5% / 57.0% | 93.4% / 42.0% |
| `weightmask` | 35.4% / 99.0% | 83.7% / 99.5% | 78.6% / 99.4% | 90.2% / 99.4% |

False hits per million pixels / pixels of stars that are flagged:

| tool | FORS2, thin | FORS2, thick | VIMOS | WFI |
| --- | ---: | ---: | ---: | ---: |
| `torchsky` | 2.1 / 106 | 1.1 / 38 | 0.6 / 85 | 6.2 / 1 |
| `torchsky`, before | 1.5 / 54 | 0.46 / 38 | 0.58 / 55 | 1.8 / 2 |
| `cosmic-conn` | 25 / 2370 | 0 / 0 | 0.32 / 138 | 0 / 0 |
| `cosmic-conn-acs` | 28 / 1161 | 0.11 / 1 | 3.6 / 232 | 0 / 0 |
| `deepcr-acs` | 18 / 428 | 11 / 95 | 0.82 / 2411 | 0.075 / 178 |
| `deepcr-uvis` | 17 / 1426 | 2.3 / 309 | 51 / 2866 | 18 / 166 |
| `deepcr-decam` | 151 / 9451 | 4.5 / 226 | 48 / 23164 | 1.3 / 77 |
| `maximask` | 55 / 86 | 47 / 23 | 0.5 / 62 | 0.056 / 3 |
| `astroscrappy` | 12 / 3098 | 4.8 / 6 | 9.4 / 271 | 9.2 / 124 |
| `lacosmic` | 2.4 / 3280 | 4.2 / 348 | 8.9 / 22468 | 8.9 / 617 |
| `weightmask` | 0.086 / 13 | 0 / 87 | 0.47 / 168 | 0.67 / 6 |

- FORS2 sees more than its field of view, so the light ends on its detectors. The version of torchsky
  before took off a wrong sky next to that sharp edge, and hits drowned there. The new one has a sky of
  its own for the shaded part. It was written on other frames of the same two detectors, so on FORS2 and
  VIMOS these are not the first answers. torchsky learned from hits of dark frames of FORS2 and VIMOS
  too, on those other frames. It has seen nothing of WFI.
- Cosmic-CoNN flags no pixel of a star on the thick detectors and on WFI, but 2,370 on the thin ones.
  deepCR with its model for Hubble ACS flags 2,411 on VIMOS, and the two versions of L.A.Cosmic
  thousands on the thin detectors, on VIMOS or on both.
- MaxiMask finds one hit pixel in four or fewer on FORS2, and four in five on VIMOS and WFI.
- weightmask finds 35% of the pixels on the thin detectors, and 79 to 90% on the others.

## Trails

Labelled pieces found, and after the plus sign the lines that match no label:

| tool | MegaCam, known (61) | MegaCam, random (16) | OmegaCAM (55) | OmegaCAM, unseen (48) | MegaCam, orbits (127) | MeerLICHT (68) | Hubble ACS (47) | Hubble WFC3 (28) | all (450) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `torchsky` | 60 + 2 | 15 | 50 + 5 | 44 + 1 | 123 + 4 | 64 + 8 | 47 + 6 | 28 + 4 | 431 + 30 |
| `torchsky`, before | 60 + 2 | 15 | 50 + 2 | 42 + 1 | 116 + 4 | 64 + 7 | 47 + 4 | 28 + 3 | 422 + 23 |
| `odle` | 50 + 2 | 8 | 39 | 36 | 105 + 1 | 61 + 3 | 29 | 23 | 351 + 6 |
| `findsat-mrt` | 50 + 12 | 5 + 8 | 34 + 3 | 32 + 6 | 105 + 26 | 43 + 15 | 43 + 13 | 25 + 2 | 337 + 85 |
| `weightmask` | 48 | 4 | 31 | 32 + 10 | 84 + 6 | 55 + 5 | 39 + 2 | 26 + 4 | 319 + 27 |
| `asta` | 42 + 9 | 4 + 9 | 24 + 79 | 31 + 1 | 88 + 42 | 31 + 82 | 38 + 3 | 24 + 4 | 282 + 229 |
| `asta-network` | 52 + 21 | 5 + 16 | 34 + 51 | 32 + 3 | 95 + 43 | 54 + 19 | 42 + 5 | 27 + 4 | 341 + 162 |
| `maximask` | 36 | 1 | 19 | 12 | 67 + 1 | 31 | 26 + 1 | 21 | 213 + 2 |
| `astride` | 25 + 138 | 2 + 250 | 27 + 51 | 21 + 33 | 74 + 646 | 43 + 77 | 35 + 1059 | 23 + 2508 | 250 + 4762 |
| `rubin-kht` | 19 | 1 + 1 | 22 | 19 | 42 + 2 | 47 + 23 | 8 + 4 | 2 + 2 | 160 + 32 |
| `satdet` | 28 | 2 + 37 | 6 | 14 | 51 | 30 | 28 | 21 + 36 | 180 + 73 |
| `pyradon` | 60 + 2268 | 13 + 2512 | 52 + 1895 | 44 + 1293 | 122 + 5650 | 67 + 373 | 46 + 663 | 27 + 772 | 431 + 15426 |

- **Lines of torchsky without a label.** On MeerLICHT all eight are spikes of very bright stars. On
  Hubble all lines without a label of nine tools were looked at without knowing whose they are. Of the
  ten of torchsky, four are faint light that crosses a chip straight (two of them one trail on both
  chips), four are spikes, one is a ghost, and one may be either. Of the twelve on MegaCam and OmegaCAM
  some are faint even ridges, at a tenth of the noise, which no label tells apart from the sky.
- **Orbits.** No finder had a part in these labels. An earlier version of torchsky was asked about them
  before, and what it missed among the whole satellites led to two rules. The CCDs with debris were kept
  aside: there this version finds 37 of 39 pieces, the one before 35, odle 27, and pyradon 36 with 1,749
  lines beside them.
- pyradon runs at the threshold of its own demonstration. With no more than one line without a label on
  ten frames it finds 31 of the 127 pieces from orbits and 25 of the 75 on Hubble.
- odle draws the fewest lines without a label of all that find more than half of the pieces. It learned
  from OmegaCAM.
- ASTA learned from the images of `trails-meerlicht`. Its network marks 54 of their 68 pieces, but its
  search for lines then drops what has fewer than 3,000 pixels, and 31 are left.
- findsat-mrt and satdet were made for ACS. There they find 43 and 28 of the 47 pieces.

## Time

Seconds for one frame, with one process and nothing else on the machine (a CANFAR session):

Cosmic rays:

| tool | MegaCam | OmegaCAM | LCO 0.4 m | LCO 1 m | LCO 2 m |
| --- | ---: | ---: | ---: | ---: | ---: |
| `torchsky`, 26 December | 3.5 | 3.6 | 2.3 | 5.6 | 1.4 |
| `cosmic-conn` | 25.3 | 22.1 | 15.9 | 43.1 | 10.4 |
| `deepcr-acs` | 16.8 | 14.3 | 10.5 | 28.2 | 6.9 |
| `deepcr-decam` | 16.1 | 13.9 | 10.4 | 27.7 | 6.8 |
| `maximask` | 243.2 | 121.0 | 155.3 | 240.6 | 89.2 |
| `astroscrappy` | 15.1 | 12.8 | 9.3 | 25.7 | 6.2 |
| `lacosmic` | 67.1 | 52.8 | 40.3 | 107.2 | 26.9 |

Trails:

| tool | MegaCam, random | OmegaCAM |
| --- | ---: | ---: |
| `torchsky`, 26 December | 5.0 | 4.3 |
| `findsat-mrt` | 124.1 | 92.7 |
| `weightmask` | 14.7 | 9.0 |
| `asta` | 4.0 | 3.3 |
| `maximask` | 239.5 | 121.6 |
| `astride` | 10.0 | 1.5 |
| `rubin-kht` | 2.7 | 2.0 |
| `satdet` | 1.6 | 1.2 |
| `pyradon` | 186.8 | 191.7 |

torchsky was timed there as it was on 26 December. Side by side on four cores of another machine, the
present version takes 1.4 times as long for whole exposures of MegaCam, and 1.06 times as long as the
one before. Hubble was not timed. odle was not either: in the runs side by side it took 157 to 201
seconds for a chip of Hubble, where findsat-mrt took 115 to 119.

## What this does not say

- The labels of `trails-known` and `trails-random` come from torchsky's makers, and `trails-known`
  was used to tune it.
- What earlier versions missed on `trails-random`, `trails-omegacam` and `trails-orbits` led to changes
  too, so these are not blind for the present one. The CCDs of `trails-orbits` with debris are.
- The labels of Hubble's trails were drawn by torchsky's makers, on exposures that others had flagged.
- The hits of `megacam` and `omegacam` come from repeated exposures, so a hit that is fainter than
  2.5 times the noise has no label.
- The tools ran without a GPU. Networks gain most from one.
- odle, asta, deepCR and Cosmic-CoNN were made for a few cameras each. On others they are outside of
  what their authors promise.

[Implementation](../../bench_defects.py) · [Scores and installed subject identity](scores.json)

To reproduce, on 16 cores in one CANFAR session, or in parts on any machine:

```sh
RUN=defects-001 CORES=16 bash scripts/canfar/run_defects.sh
```
