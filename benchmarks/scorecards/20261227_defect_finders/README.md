# Defect finders on public frames

For cosmic rays torchsky is the best tool, or within two points of the best, on all five groups of
frames. Cosmic-CoNN is that on four of them and deepCR on two. On hits of dark frames, added to
exposures of three cameras that no tool learned from, torchsky finds the most on VIMOS and WFI. On
FORS2 deepCR finds more, and on its thick detectors Cosmic-CoNN does too. For trails on MegaCam and
OmegaCAM torchsky finds 167 of the 180 labelled pieces and draws 5 lines that have no label. The
next tools that do not fill every frame with lines are the network of ASTA, with 123 pieces and 91
such lines, and findsat-mrt, with 121 and 29. On MeerLICHT torchsky finds 64 of 68 pieces and draws
7 such lines. There weightmask is next, with 55 pieces and 5 lines.

Two versions of torchsky are in the tables: the one of this commit, and the one that was in main on
26 December 2026 (*before*). `trails-omegacam-2` and `trails-meerlicht` were kept aside while
torchsky was changed, and each version was asked about them once. What the version before missed on
MeerLICHT, trails along the columns, led to a new search, which was written on other images of that
camera.

Every tool got the same pixels and was judged on the same labels, with its defaults, on one CPU
thread. The frames, the labels, the scores and what torchsky had seen of the frames are described
in [Finders of cosmic rays and of trails](../../../docs/defect-benchmarks.md).

## Cosmic rays

How pure the flags of a tool are where it finds 95% of the pixels of hits. The two versions of
L.A.Cosmic have no threshold to follow, so they are in the second table only.

| tool | MegaCam | OmegaCAM | LCO 0.4 m | LCO 1 m | LCO 2 m |
| --- | ---: | ---: | ---: | ---: | ---: |
| `torchsky` | 99.7% | 83.3% | 97.4% | 99.9% | 99.6% |
| `torchsky`, before | 99.3% | 82.1% | 8.5% | 99.5% | 99.3% |
| `cosmic-conn` | 98.9% | 36.7% | 99.4% | 99.9% | 99.8% |
| `deepcr-acs` | 99.8% | 57.1% | 0.6% | 99.9% | 71.3% |
| `deepcr-decam` | 96.0% | 51.0% | 25.9% | 92.2% | 9.4% |
| `maximask` | 61.5% | 0.4% | 6.9% | 99.0% | 89.5% |

Pixels of hits found / flagged pixels that are hits, at the default of each tool:

| tool | MegaCam | OmegaCAM | LCO 0.4 m | LCO 1 m | LCO 2 m |
| --- | ---: | ---: | ---: | ---: | ---: |
| `torchsky` | 97.0% / 99.5% | 93.3% / 99.8% | 95.7% / 97.4% | 99.8% / 99.2% | 99.2% / 99.3% |
| `torchsky`, before | 97.1% / 98.3% | 93.7% / 98.3% | 88.3% / 33.1% | 99.0% / 95.8% | 99.1% / 96.1% |
| `cosmic-conn` | 73.7% / 100.0% | 68.2% / 99.7% | 89.7% / 99.8% | 96.1% / 99.9% | 95.1% / 99.8% |
| `deepcr-acs` | 94.1% / 99.8% | 91.2% / 97.9% | 60.9% / 35.6% | 99.2% / 99.4% | 99.2% / 20.1% |
| `deepcr-decam` | 95.7% / 94.8% | 91.8% / 62.7% | 98.8% / 7.0% | 97.6% / 82.2% | 96.5% / 8.6% |
| `maximask` | 85.3% / 98.2% | 76.8% / 97.7% | 65.8% / 91.5% | 95.4% / 98.8% | 89.2% / 98.2% |
| `astroscrappy` | 81.0% / 68.8% | 80.0% / 29.0% | 64.3% / 8.2% | 89.5% / 66.0% | 96.5% / 79.6% |
| `lacosmic` | 85.5% / 57.8% | 88.5% / 27.1% | 47.2% / 3.7% | 84.5% / 48.4% | 99.0% / 67.1% |

False hits per million pixels / pixels of stars that are flagged:

| tool | MegaCam | OmegaCAM | LCO 0.4 m | LCO 1 m | LCO 2 m |
| --- | ---: | ---: | ---: | ---: | ---: |
| `torchsky` | 0.027 / 0 | 0 / 0 | 1.0 / 51 | 0.098 / 24 | 0.19 / 34 |
| `torchsky`, before | 0.72 / 1 | 0.57 / 5 | 227 / 91 | 1.9 / 112 | 3.4 / 70 |
| `cosmic-conn` | 0 / 0 | 0.024 / 19 | 0.13 / 2 | 0.022 / 2 | 0.048 / 0 |
| `deepcr-acs` | 0.041 / 1 | 1.2 / 1 | 91 / 343 | 0.36 / 1884 | 47 / 1097 |
| `deepcr-decam` | 1.3 / 220 | 2.3 / 2491 | 741 / 553 | 4.0 / 2955 | 26 / 1626 |
| `maximask` | 0.082 / 0 | 0.3 / 2 | 4.3 / 4 | 0.26 / 11 | 0.43 / 16 |
| `astroscrappy` | 11 / 98 | 9.0 / 159 | 553 / 2612 | 25 / 17197 | 19 / 2941 |
| `lacosmic` | 11 / 3888 | 13 / 1278 | 546 / 1172 | 26 / 11533 | 19 / 2310 |

- Cosmic-CoNN is best on the telescopes that it learned from, and deepCR with its model for Hubble ACS
  is as good as any on MegaCam and on the 1 m telescopes. OmegaCAM is hard for both: where they find
  95% of the pixels of hits there, 43 to 63% of their flags are wrong.
- The version of torchsky before took the lone bright pixels of the 0.4 m telescopes for hits. The new
  one reads from each image how often its noise throws such a value.
- With their defaults, the two versions of L.A.Cosmic flag thousands of star pixels where stars are
  sharp.

### Hits of dark frames

What nobody but the detector made: hits of dark frames of half an hour, added to exposures of the sky
with the same detector. No tool learned from these cameras. Share of the pixels of hits that a tool
finds where 95% of its flags are right (– if it has no threshold at which they are):

| tool | FORS2, thin | FORS2, thick | VIMOS | WFI |
| --- | ---: | ---: | ---: | ---: |
| `torchsky` | 86.6% | 96.6% | 97.7% | 99.0% |
| `torchsky`, before | 86.9% | 96.6% | 95.7% | 99.5% |
| `cosmic-conn` | – | 99.5% | 93.0% | 97.4% |
| `deepcr-acs` | 90.9% | 98.6% | 79.0% | 48.7% |
| `deepcr-decam` | – | 98.3% | – | – |
| `maximask` | 1.4% | 6.5% | 93.8% | 90.1% |

Pixels of hits found / flagged pixels that are hits, at the default of each tool:

| tool | FORS2, thin | FORS2, thick | VIMOS | WFI |
| --- | ---: | ---: | ---: | ---: |
| `torchsky` | 83.0% / 99.3% | 94.9% / 99.7% | 95.0% / 99.7% | 98.4% / 98.9% |
| `torchsky`, before | 85.7% / 98.5% | 95.7% / 99.9% | 91.9% / 99.2% | 99.2% / 99.2% |
| `cosmic-conn` | 21.3% / 45.5% | 84.0% / 100.0% | 78.5% / 99.5% | 72.8% / 99.9% |
| `deepcr-acs` | 93.4% / 92.4% | 97.8% / 98.3% | 82.5% / 90.5% | 93.3% / 65.0% |
| `deepcr-decam` | 91.3% / 17.2% | 97.8% / 96.4% | 98.1% / 39.4% | 92.7% / 23.9% |
| `maximask` | 11.4% / 29.5% | 24.9% / 64.2% | 82.1% / 99.7% | 81.6% / 99.7% |
| `astroscrappy` | 87.4% / 70.8% | 93.0% / 98.4% | 84.0% / 87.4% | 83.1% / 69.4% |
| `lacosmic` | 93.8% / 63.5% | 98.1% / 95.8% | 87.5% / 57.0% | 93.4% / 42.0% |

False hits per million pixels / pixels of stars that are flagged:

| tool | FORS2, thin | FORS2, thick | VIMOS | WFI |
| --- | ---: | ---: | ---: | ---: |
| `torchsky` | 1.5 / 54 | 0.46 / 38 | 0.58 / 55 | 1.8 / 2 |
| `torchsky`, before | 4.1 / 102 | 0.8 / 33 | 3.1 / 97 | 1.0 / 4 |
| `cosmic-conn` | 25 / 2370 | 0 / 0 | 0.32 / 138 | 0 / 0 |
| `deepcr-acs` | 18 / 428 | 11 / 95 | 0.82 / 2411 | 0.075 / 178 |
| `deepcr-decam` | 151 / 9451 | 4.5 / 226 | 48 / 23164 | 1.3 / 77 |
| `maximask` | 55 / 86 | 47 / 23 | 0.5 / 62 | 0.056 / 3 |
| `astroscrappy` | 12 / 3098 | 4.8 / 6 | 9.4 / 271 | 9.2 / 124 |
| `lacosmic` | 2.4 / 3280 | 4.2 / 348 | 8.9 / 22468 | 8.9 / 617 |

- FORS2 sees more than its field of view, so the light ends on its detectors. Near that sharp edge
  the sky that this version of torchsky takes off is wrong by up to a hundred times the noise, and
  hits drown there. The cure, a sky of its own for the shaded part, was written on seven other frames of
  FORS2 after the answers in these tables, and is not in this version. Asked again with it, torchsky
  finds 96.2% on the thin detectors, 99.7% on the thick ones, 98.5% on VIMOS and 99.0% on WFI where
  95% of its flags are right.
- Cosmic-CoNN flags no pixel of a star on the thick detectors and on WFI, but 2,370 on the thin ones.
  deepCR with its model for Hubble ACS flags 2,411 on VIMOS, and the two versions of L.A.Cosmic
  thousands on the thin detectors, on VIMOS or on both.
- MaxiMask finds one hit pixel in four or fewer on FORS2, and four in five on VIMOS and WFI.

## Trails

Labelled pieces found, and after the plus sign the lines that match no label:

| tool | MegaCam, known (61) | MegaCam, random (16) | OmegaCAM (55) | OmegaCAM, unseen (48) | MeerLICHT (68) | of 4 sets (180) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `torchsky` | 60 + 2 | 15 | 50 + 2 | 42 + 1 | 64 + 7 | 167 + 5 |
| `torchsky`, before | 58 | 15 | 45 + 1 | 39 + 1 | 56 + 6 | 157 + 2 |
| `findsat-mrt` | 50 + 12 | 5 + 8 | 34 + 3 | 32 + 6 | 43 + 15 | 121 + 29 |
| `weightmask` | 48 | 4 | 31 | 32 + 10 | 55 + 5 | 115 + 10 |
| `asta` | 42 + 9 | 4 + 9 | 24 + 79 | 31 + 1 | 31 + 82 | 101 + 98 |
| `asta-network` | 52 + 21 | 5 + 16 | 34 + 51 | 32 + 3 | 54 + 19 | 123 + 91 |
| `maximask` | 36 | 1 | 19 | 12 | 31 | 68 + 0 |
| `astride` | 25 + 138 | 2 + 250 | 27 + 51 | 21 + 33 | 43 + 77 | 75 + 472 |
| `rubin-kht` | 19 | 1 + 1 | 22 | 19 | 47 + 23 | 61 + 1 |
| `satdet` | 28 | 2 + 37 | 6 | 14 | 30 | 50 + 37 |
| `pyradon` | 60 + 2268 | 13 + 2512 | 52 + 1895 | 44 + 1293 |  | 169 + 7968 |

- Of the 12 lines of torchsky without a label, two are pieces of faint real trails that go on across
  the CCDs beside, seven are spikes of six very bright stars on MeerLICHT, one follows strong fringes,
  and two may be trails or not: an even ridge, and a streak at a tenth of the noise.
- pyradon covers 169 of the 180 pieces, but at the threshold of its own demonstration it draws some 40
  lines on every CCD.
- On MegaCam and OmegaCAM, MaxiMask and the Hough transform of Rubin draw next to no line without a
  label and weightmask ten, but they miss the faint trails. On MeerLICHT, too, MaxiMask draws none.
- ASTA learned from the images of `trails-meerlicht`. Its network marks 54 of their 68 pieces, but its
  search for lines then drops what has fewer than 3,000 pixels, and 31 are left.
- odle has no answers yet, because a package that it needs was missing, and pyradon has none on
  MeerLICHT. The bootstrap installs that package now.

## Time

Seconds for one frame, with one process and nothing else on the machine (a CANFAR session):

Cosmic rays:

| tool | MegaCam | OmegaCAM | LCO 0.4 m | LCO 1 m | LCO 2 m |
| --- | ---: | ---: | ---: | ---: | ---: |
| `torchsky`, before | 3.5 | 3.6 | 2.3 | 5.6 | 1.4 |
| `cosmic-conn` | 25.3 | 22.1 | 15.9 | 43.1 | 10.4 |
| `deepcr-acs` | 16.8 | 14.3 | 10.5 | 28.2 | 6.9 |
| `deepcr-decam` | 16.1 | 13.9 | 10.4 | 27.7 | 6.8 |
| `maximask` | 243.2 | 121.0 | 155.3 | 240.6 | 89.2 |
| `astroscrappy` | 15.1 | 12.8 | 9.3 | 25.7 | 6.2 |
| `lacosmic` | 67.1 | 52.8 | 40.3 | 107.2 | 26.9 |

Trails:

| tool | MegaCam, random | OmegaCAM |
| --- | ---: | ---: |
| `torchsky`, before | 5.0 | 4.3 |
| `findsat-mrt` | 124.1 | 92.7 |
| `weightmask` | 14.7 | 9.0 |
| `asta` | 4.0 | 3.3 |
| `maximask` | 239.5 | 121.6 |
| `astride` | 10.0 | 1.5 |
| `rubin-kht` | 2.7 | 2.0 |
| `satdet` | 1.6 | 1.2 |
| `pyradon` | 186.8 | 191.7 |

The new version of torchsky was not timed there. Side by side on one core of another machine it takes
1.3 times as long as the one before (15 CCDs of MegaCam).

## What this does not say

- The labels of `trails-known` and `trails-random` come from torchsky's makers, and `trails-known`
  was used to tune it.
- What the version before missed on `trails-random` and `trails-omegacam` led to changes too, so these
  two sets are not blind for the new one.
- The hits of `megacam` and `omegacam` come from repeated exposures, so a hit that is fainter than
  2.5 times the noise has no label.
- The tools ran without a GPU. Networks gain most from one.
- odle, asta and Cosmic-CoNN were made for one camera each. On others they are outside of what
  their authors promise.

[Implementation](../../bench_defects.py) · [Scores and installed subject identity](scores.json)

To reproduce, on 16 cores in one CANFAR session, or in parts on any machine:

```sh
RUN=defects-001 CORES=16 bash scripts/canfar/run_defects.sh
```
