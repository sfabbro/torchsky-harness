# Finders of cosmic rays and of trails

`benchmarks/bench_defects.py` asks `torchsky.experimental.defects.find_defects` and the public
tools for the same frames, and judges all of them on the same labels.

```sh
pixi run defects-bench-bootstrap   # the public tools, into ~/.cache/torchsky-harness/defect-peers
pixi run defects-bench rays --json-out benchmark_results/defects_rays.json
pixi run defects-bench trails --json-out benchmark_results/defects_trails.json
```

The frames (21 GB to download) are fetched into `~/.cache/torchsky-harness/defects`. Every answer
is kept in a small file under `benchmark_results/defects_<task>/<tool>/`, so a run goes on where it
stopped, and `--part 0/8` to `--part 7/8` share the work between processes. `--tools`, `--sets` and
`--like` choose a part of it, `--score-only` prints the tables again. `--check` asks every tool about
a small image of noise, to see in two minutes whether all are installed as they should be. The exit
code is 1 if a required tool has no answer for a frame. MaxiMask, the OmegaCAM network and the fast
Radon transform need minutes for a CCD on one core and are not required. All tools on all frames take
about 120 core hours: `scripts/canfar/run_defects.sh` runs them in one CANFAR session. With
`EARLIER=<folder of an earlier run>` it takes over the answers of the other tools and asks only
torchsky again.

`TORCHSKY_DEFECT_PEERS` and `TORCHSKY_DEFECT_FRAMES` move the two folders.

No version of a tool is fixed. The bootstrap installs the newest release, or the newest commit of a
tool that has none, and every answer names the versions that gave it.

## Tools

| tool | what it is | learned from | licence |
| --- | --- | --- | --- |
| `torchsky` | matched filters, a small network and rules, on the CPU | hits of dark frames of MegaCam and GMOS and of 210 frames of Las Cumbres, then clear hits on exposures of MegaCam, OmegaCAM, Las Cumbres and ZTF, and those of dark frames on 12 of FORS2 and VIMOS. None is among the frames for cosmic rays below. Trails are not learned | MIT |
| `astroscrappy` | [L.A.Cosmic](https://doi.org/10.1086/323894), [fast version](https://github.com/astropy/astroscrappy) | | BSD-3 |
| `lacosmic` | L.A.Cosmic, [version of L. Bradley](https://github.com/larrybradley/lacosmic) | | BSD-3 |
| `deepcr-acs`, `deepcr-uvis`, `deepcr-decam` | [deepCR](https://github.com/profjsb/deepCR), three of its models ([paper](https://arxiv.org/abs/1907.09500)) | Hubble ACS, Hubble WFC3, DECam | BSD-3 |
| `cosmic-conn`, `cosmic-conn-acs` | [Cosmic-CoNN](https://github.com/cy-xu/cosmic-conn), its models for the ground and for Hubble ([paper](https://arxiv.org/abs/2106.14922)) | Las Cumbres, Hubble ACS | GPL-3 |
| `maximask` | [MaxiMask](https://github.com/mpaillassa/MaxiMask), classes CR and TRL ([paper](https://arxiv.org/abs/1907.08298)) | hits of dark frames of MegaCam, OmegaCAM, HSC, CFH12K and MOSAIC, added to images of MegaCam, DECam and HSC; trails that were simulated | MIT |
| `findsat-mrt` | median Radon transform of [acstools](https://github.com/spacetelescope/acstools) | | BSD-3 |
| `satdet` | edges and Hough transform of acstools | | BSD-3 |
| `rubin-kht` | [`maskStreaks.py`](https://github.com/lsst/meas_algorithms) of the Rubin pipeline with its [kernel Hough transform](https://github.com/lsst/kht) | | GPL-3 |
| `asta` | [ASTA](https://github.com/FiorenSt/ASTA), a U-Net and a Hough transform | MeerLICHT | Apache-2.0 |
| `asta-network` | the U-Net of ASTA alone, before its search for lines | MeerLICHT | Apache-2.0 |
| `odle` | [network of Rachith and others](https://github.com/elisabethrachith/odle), line detector and classifier | OmegaCAM | MIT |
| `pyradon` | [fast Radon transform](https://github.com/guynir42/pyradon) of Nir and others ([paper](https://doi.org/10.3847/1538-3881/aaddff)) | | cite the paper |
| `astride` | [ASTRiDE](https://github.com/dwkim78/ASTRiDE), contours and their shapes | | MIT |
| `weightmask` | [weightmask](https://github.com/astroai/weightmask), cosmic ray bit and streak bit, without a flat | | MIT |

Tools under the GPL are run for the comparison only. Nothing of them, and nothing learned from their
answers, goes into torchsky.

Every tool runs with its defaults, on one thread and without a GPU. Some were made for other
images, and got these prepared, see the texts in `benchmarks/_defect_tools.py`:

- Rubin's search runs on difference images and pyradon on images without stars. Both get the image
  in units of its noise without round sources, which costs them the trail where it crosses a star.
- findsat-mrt gets bins of 2 pixels and full wells left out, as in its wrapper for ACS.
- The authors of deepCR advise a threshold of 0.1 to 0.2 for its WFC3 model, so 0.15 is taken.
- ASTA needs whole patches of 528 pixels, so the image is filled up with its median. Its search for
  lines drops what has fewer than 3,000 pixels. That is little on the images of 10,560 pixels that it
  was made for, but much on one CCD, so its network is judged alone as well.
- A tool that needs more than 15 minutes for a frame has found nothing there (`--limit`). ASTRiDE
  does that where a field is crowded.

torchsky searches each CCD alone here. Its search across the CCDs of one exposure, `link_trails`,
finds more, but no other tool has one.

Not compared: [WeightWatcher](https://www.astromatic.net/software/weightwatcher/) merges masks that
others made and finds nothing itself. The networks of
[Chen and others](https://arxiv.org/abs/2509.16771) and of
[StreakMind](https://arxiv.org/abs/2605.03429) for trails, and
[the one for the space telescope CSST](https://arxiv.org/abs/2511.01524) for cosmic rays, have no
public weights.

## Frames and labels

`campaigns/defects/frames.json` lists them, 652 in all, all public.

| set | frames | labels | whose home ground |
| --- | ---: | --- | --- |
| `megacam` | 19 CCDs of CFHT MegaCam | cosmic rays, from repeated exposures of one field | torchsky, MaxiMask |
| `omegacam` | 35 CCDs of OmegaCAM | the same | torchsky, MaxiMask |
| `lco` | 43 frames of Las Cumbres telescopes of 0.4, 1 and 2 m | cosmic rays, by [Xu and others](https://zenodo.org/records/5034763) (CC BY 2.0), their test set | cosmic-conn, torchsky |
| `darks-fors2-thin` | 9 frames of two blue detectors of FORS2 | cosmic rays: hits of dark frames, added | in part torchsky |
| `darks-fors2-thick` | 8 of two red detectors of FORS2 | the same | nobody's |
| `darks-vimos` | 14 of four detectors of VIMOS | the same | in part torchsky |
| `darks-wfi` | 8 of the eight detectors of WFI | the same | nobody's |
| `acs` | 12 windows of 2048 x 1024 pixels of Hubble's ACS | cosmic rays, from repeated exposures | deepcr-acs, cosmic-conn-acs |
| `uvis` | 12 of the UVIS channel of Hubble's WFC3 | the same | deepcr-uvis |
| `trails-known` | 57 CCDs of MegaCam with 61 pieces of trails | by eye, before torchsky had a finder | torchsky was tuned on them |
| `trails-random` | 59 CCDs of MegaCam drawn at random, 16 pieces | by eye, with what torchsky marks in view | see below |
| `trails-omegacam` | 52 CCDs of OmegaCAM with 55 pieces | by eye, by [Rachith and others](https://github.com/elisabethrachith/odle), every ninth of their exposures | odle, whose training set they come from |
| `trails-omegacam-2` | 47 CCDs of OmegaCAM with 48 pieces | the same, every ninth from their fifth exposure on | odle |
| `trails-meerlicht` | 60 windows of 4096 x 2048 pixels of MeerLICHT with 68 pieces | drawn by hand, by [Stoppa and others](https://zenodo.org/records/11642424) (CC BY 4.0), every third of their images | asta, which learned from them |
| `trails-orbits` | 123 CCDs of MegaCam with 127 pieces | light along the paths of satellites, computed from their orbits | nobody's exposures, but torchsky's and MaxiMask's camera |
| `trails-acs` | 60 chips of ACS with 47 pieces | by eye, on exposures with a satellite after [Kruk and others](https://zenodo.org/records/7474191) (CC BY 4.0) | findsat-mrt and satdet, made for ACS |
| `trails-uvis` | 34 chips of WFC3 with 28 pieces | the same | nobody's |

**Cosmic rays from repeats** (`megacam`, `omegacam`). Five exposures of one field follow each other.
The other four, laid on the frame and scaled to it, give a median image. A pixel more than 5 sigma
above that is hit, and so is one above 2.5 sigma that touches it. Sigma holds the noise of the sky
and of the light, 12% of the local gradient and 4% of the light, for the seeing changes. What
touches a hit without being hit, and what is above 3 sigma, is in doubt and counts neither way.
Where fewer than three other exposures look, or a well is full, nothing is judged. So no tool had a
part in the labels. The median image also tells which pixels hold the light of a star: a flag there
costs photometry, and is counted apart.

**Cosmic rays from dark frames** (`darks-*`). In a dark frame of half an hour nothing stands out but
hits, once the pixels that do so in the other dark frames of the night are set aside. The charge of
these hits, as the detector recorded it, is added to a raw exposure of the sky with the same detector,
at other rows and columns, and both go through the flat field. So it is known which pixels were hit and
by how much, and no tool had a part in it. A pixel counts as hit from 5 sigma of its own noise on, or
from 2.5 sigma if it touches such a one. What touches a hit, and what got more than half a sigma, is in
doubt. The exposure has hits of its own as well: the others of its sequence, laid on it, tell where its
light does not repeat. Nothing is judged there, nor where they do not look. That leaves 78 to 89% of
the pixels of VIMOS and WFI, and 29 to 70% of those of FORS2, whose detectors are larger than its field.

**Hubble** (`acs`, `uvis`, `trails-acs`, `trails-uvis`). These are the files of the archive after its
calibration and its correction for charge that the readout leaves behind (`_flc`). Above the
atmosphere a star is hardly wider than a hit, and the hits cover 1 to 5% of the pixels.

For the cosmic rays, exposures of 300 s and more were drawn at random from those that were taken three
times or oftener at the same place, one for each programme, and of each one window inside one
amplifier. The others of the pointing, two or three of them, are the reference. Where the stars can
tell, none is moved by a tenth of a pixel. A pixel more than 5 sigma above the reference is hit, and
so is one above 2.5 sigma that touches it. Sigma holds the noise, 10% of the local gradient and 3% of
the light, next to stars 35% and 15%. What touches a hit, what is above 3 sigma, and the faint tails
of charge along the columns are in doubt. Nothing is judged where the archive flags a pixel as bad or
full, nor where the others disagree.

For the trails, 48 exposures of 100 s and more were drawn at random from those on which Kruk and others
found a satellite, one for each visit. Their list says whether there is a trail, not where. So both
chips of each were looked at in bins of 6 and of 12 pixels, with no finder in view, and the lines
fitted to the light. One exposure had lost its guiding, so its lines are stars, and it was left out. A
line that begins and ends inside a chip may be a long cosmic ray: 12 of these and other doubtful ones
are `unsure` and count neither way.

**MeerLICHT.** These are pictures, not counts. Their authors took the sky off and stretched the rest
over 8 bits, so one unit of the noise is 26 levels, and all that is brighter than about six units has
the same value. A tool cannot see full wells there, and the gain and the read noise that it is told
are stand-ins. Each window lies at random around a random point of a labelled trail, and the labels
are the straight lines through the masks that the authors drew.

**Trails from orbits** (`trails-orbits`). The public elements of all satellites on a date tell which
of them crossed a field while its shutter was open, and whether the Sun lit them.
[SatChecker](https://satchecker.readthedocs.io) keeps them since July 2019. Of the 26,125 public
exposures of MegaCam since then, 744 were drawn at random, no more than three from a night. Whole
satellites and rocket stages should have crossed their CCDs 159 times in sunlight, and pieces of
debris as often. Of each crossing one CCD was drawn. The light next to every path on it, up to 120
arcsec aside and half a degree turned, was compared with that next to paths turned by 12 degrees and
more. Where it stands out, the line was moved onto it, and the straightened image looked at. That left
95 pieces from whole satellites and stages and 32 from debris. The others are too faint to see, or
were not where their elements say. No finder of trails had a part in the choice of the frames or in
these labels. The brightest pieces are hundreds of times brighter than the noise of the sky, 21 have
less than a third of it, and the faintest, a fragment of Fengyun 1C, has 6%. Nine other trails cross
these CCDs, of which the elements say nothing. They came to light in the answers of the tools, so they
are labelled `unsure` and count neither way.

The elements are data of SatHub at the Centre for the Protection of the Dark and Quiet Sky of the
International Astronomical Union. Its SatChecker was developed with support of the National Science
Foundation (AST 2332735 and AST 2332736), and is hosted at NSF NOIRLab.

**Trails.** A line that a tool draws where no label is can be a trail that nobody saw. The report
lists all of them under `unmatched`: look at them before calling them false. The random set was
looked at with the marks of torchsky in view, so a faint trail that it misses may lack a label, but
one that another tool finds would show up in that list. Lines that could be anything (stray light, a
spike of diffraction) are labelled `unsure` and count neither way.

## What torchsky had seen

This comparison comes from the makers of torchsky, so here is what its finder knew of the frames.

- `megacam`, `omegacam` and `lco`: nothing. No frame of them was used for training or to choose a
  threshold. That was done on others: other exposures of the two mosaics, and frames of the
  training set of Las Cumbres.
- `darks-*`: an earlier version, whose network knew none of these cameras, was asked first. What it
  missed next to the shaded edges of FORS2 led to a sky that follows the light there. It was written
  on twelve other frames, of one detector of FORS2 in g and of one of VIMOS in I. These twelve, with
  hits of dark frames on them, are also in 81 of the 1,139 windows that the present network learned
  from last. It has seen nothing of WFI. torchsky was then asked once more.
- `acs`, `uvis`, `trails-acs` and `trails-uvis`: nothing. No frame of Hubble was used for training or
  for a threshold. Two other exposures with ACS were used to check that nothing goes wrong there.
- `trails-known`: torchsky was tuned on them.
- `trails-random` and `trails-omegacam`: the pieces that an earlier version missed led to the
  second part of its search, which looks for faint trails without the pixels of sources. The network
  learned cosmic rays, and nothing of trails, on seven of the 59 CCDs of `trails-random` too.
- `trails-omegacam-2`: nothing. Each version was asked once, when it was final.
- `trails-meerlicht`: torchsky found 56 of the 68 pieces when it was first asked. Most of the others
  run along the columns and end inside the image, as satellites do that keep pace with the Earth. A
  search for these was then written on 18 windows of 14 other images of the same authors. After that
  each version was asked once.
- `trails-orbits`: an earlier version was asked first. What it missed among the whole satellites led
  to a rule for trails along the columns and to one for satellites that flash. The 37 CCDs with
  debris were left alone until the present version was final.

## Scores

Cosmic rays, over all judged pixels of a camera: the share of the hit pixels that is **found**, and
the share of the flagged pixels that is hit (**pure**), both at the default threshold of the tool.
The thresholds of the tools mean different things, so those that give a probability are also
compared at the same point of their curves: how pure they are where they find 95% of the pixels, and
how much they find where 95% of their flags are right. torchsky is asked again at nine thresholds for
this, because its rules follow the network. A false hit is a group of flagged pixels that touches
none that is hit or in doubt.

Trails: a labelled piece counts as found when at least half of its centre line lies within 10
pixels of what a tool marks, be it pixels or lines. A line matches no label when more than half of it
is farther than 25 pixels from all of them. For tools that give a mask alone, a connected piece
longer than 200 pixels is a line. "Masked off the trails" is the share of the image that a tool marks
farther than 25 pixels from every label.

pyradon draws some 40 lines on every CCD at the threshold of its own demonstration, so that hardly
any label is without one. It is therefore judged a second time with its threshold so high that no
more than one line on ten frames is without a label.

Times are the median over the frames. They mean something only from a run with one process and nothing
else on the machine.

## Results

[28 December 2026](../benchmarks/scorecards/20261228_defect_finders/README.md): all thirteen public
tools on all 652 frames, with Hubble, satellites known from their orbits and weightmask 0.4.1.
torchsky was asked in the version of [pull request 49](https://github.com/sfabbro/torchsky/pull/49) and
in that of pull request 43.

[27 December 2026](../benchmarks/scorecards/20261227_defect_finders/README.md): torchsky in the version
of [pull request 43](https://github.com/sfabbro/torchsky/pull/43) and in the one before it, and
all thirteen public tools.
