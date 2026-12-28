# A square degree in tiles

`survey.py` makes a map of any size from Euclid's exposures, and `motions.py` says what moved and what changed in it between
two dates. Here is the square degree around GOODS-South: 4,983 tiles with 1,327,216 sources, from 16 visits in August 2024 and
January 2025. The networks are those that come with torchsky. The rule among them has never read an exposure of Euclid.

| File | What it does |
| --- | --- |
| `euclid.py` | Finds the files that show a place, and fetches a part of one |
| `survey.py` | Plans the tiles, makes them, checks them, compares two maps, and puts all tiles on one grid |
| `motions.py` | Says of every source how far it moved and how much its light changed between two dates, and what came or went |
| `checks.py` | Holds the list of sources against itself, the stars of Gaia, and the deeper catalogue of JADES |
| `zoom.py` | Cuts the map into small pictures in colour, for a page that zooms |
| `../results/square_degree.json` | The numbers of this page, and the list of what changed |

## How a tile is made

The tiles are the pixels of a HEALPix grid of order 12, 0.86 arcmin wide, and the cells are 1/15 arcsec. The sky of a tile
depends only on the exposures that show it, so every tile is made alone, by public functions of torchsky. Every position
belongs to one tile, so maps and lists of sources join without gaps or doubles.

1. A first sky from the exposures as the archive has them.
2. `calibrate` fits a shift and a background to every exposure about this sky and looks for cosmic rays. The gains stay as the
   archive has them. They hold to one percent, and a fit would be worse in a tile with few bright sources.
3. `whiten` measures the noise that the pixels of an exposure share.
4. A new sky, because the first one holds a part of every cosmic ray.
5. A second look for cosmic rays, about this sky.
6. The final sky about the new one, and the list of its sources with their fluxes in every filter.

A tile with both dates has about 140 exposures and takes seven minutes on four processor cores (the median), and 8 GB of memory.
With one date it takes two. Beside the brightest stars 45 tiles took more than half an hour, because the search for sources
weighed over 10,000 points against each other there. torchsky has a faster search now. On three of the seven parts of an H100, 60
exposures take 50 to 70 seconds, and the light of every source is the same within a fifth of its error. The blur of the visible
camera comes from the stars of each block of 64 tiles on each visit.

**What spoils a tile.** Five things did before they were found:

- **A detector at a wrong place.** The archive fits the distortion of every near-infrared detector anew on each visit, some of
  them to six stars. In twelve visits one of 564 fits is so wrong that the detector is off by up to 18 arcsec.
  `euclid.misplaced` compares the fits of all visits and finds it, and `survey.py plan` leaves such a detector out.
- **A bright star at the edge of a tile.** A star of magnitude 11 to 14 can pull every exposure of a tile 30 to 100 milliarcsec
  away from where all other tiles have it. So each patch of the sky votes for the shift of an exposure with an own shift of about
  10 milliarcsec (`motion_error`). Then one patch cannot move the rest.
- **A cosmic ray with little else around it.** The archive marks the long trails of cosmic rays, but for a few pixels. Where no
  other pixels were in use, their patch of the sky could shift by many arcsec, or leave the map. Nothing was there to judge them,
  so they stayed. In the first 242 tiles 0.8% of the sources of the visible camera above a signal-to-noise ratio of 10 were such
  light. Now the shift of a patch counts only up to five times `motion_error`, and `calibrate` judges all pixels.
- **A trail that the archive did not mark.** The first sky holds a part of it. Beside this light the marked hits of other
  exposures did not stand out, so they came back into use. In four tiles this made 14 changes between the dates that were none,
  and four false sources. The second look takes them all out, and the other 1,362 sources stay as they were. It came when this
  map was done, so only the 486 tiles with a change between the dates or with false light were made again with it. There 73
  false sources above a signal-to-noise ratio of 10 went, up to a ratio of 87, and ten pieces of bright galaxies came.
- **An exposure that cannot be fitted.** It is left out alone, and the file of the tile says so. Of 452,000 pairs of an exposure
  and a tile, 42 are.

**The list of sources** that `survey.py report` writes has three columns that say how far to trust the light:

- `LEVEL` is the light of the empty sky in the tile of the source, in each filter. In the near infrared the archive's background
  leaves about 0.002 MJy/sr, and this changes from tile to tile by 0.001, about as much as the noise of a faint source. No fit
  of the exposures can tell it, because all of them share it. It is taken out of the light in every aperture already.
- `BEYOND` is the light that the exposures show beyond the sky, as that of a point. The rule takes a part of faint light for
  noise, so in J and H the sky has 17 to 23% too little light for a source of 3 to 5 times its error. This gives it back. It is
  a part of the light in every aperture already, and the stated error is that of both.
- `GLARE` says how far away the star of Gaia is that does most harm to the source, in units of its reach. Below one, the source
  can be a piece of a spike or a ghost. The glare of a star of magnitude 15 reaches 10 arcsec. That of a brighter one reaches
  farther, with the cube root of its light. The spikes reach 24 arcsec, with the square root. They lie on three lines through
  the star, at 20, 81 and 141 degrees from the telescope's angle, so they need `--plan`.

## How good the map is

All numbers here leave out what lies within the reach of a bright star.

| | VIS | Y | J | H |
| --- | --- | --- | --- | --- |
| Magnitude of a point at five times its error, 3 exposures | 27.6 | 25.3 | 25.3 | 25.2 |
| 7 exposures | 28.0 | 25.8 | 25.8 | 25.6 |
| 24 exposures, as where both dates look | 28.7 | 26.5 | 26.5 | 26.3 |
| Sources above a signal-to-noise ratio of 10 | 592,085 | 186,273 | 240,903 | 254,285 |
| Of these, false light: a point that the final sky does not have | 14 | 0 | 0 | 0 |
| The final sky on the border of two tiles, difference over stated error | 0.30 | 0.31 | 0.36 | 0.39 |
| The light of one source in two tiles, the same | 0.13 | 0.17 | 0.18 | 0.18 |
| Scale of the light from place to place, within 0.5 arcsec | 0.3% | 1.2% | 1.3% | 1.2% |
| The same for the light as a point | 1.0% | 1.9% | 2.2% | 1.5% |

The differences are half the width that holds 68% of them.

- **Places.** 1,130 stars of G = 18 to 20 lie where Gaia DR4 has them, within 2.2 to 2.7 milliarcsec to the east and 2.6 to 3.0
  to the north. In the middle they are off by 0.4 and 1.2.
- **Empty sky.** Its light has a step on the border of two tiles, because each one fits the backgrounds of its exposures alone.
  68% of the 9,773 borders have less than 0.12e-3 MJy/sr in VIS and 0.26e-3 in the infrared, a quarter of the error of one
  cell. The largest steps lie beside the brightest stars.
- **Scale.** It is how the light of Gaia's stars changes from one block of 64 tiles to another, beyond their magnitude and
  colour. The gains of the archive do not hold better: in raw exposures the same sources differ by 1.0% from one quadrant of a
  detector to another. Between the two dates the light of points in a tile differs by 1.5% in VIS, and by up to 5%. Neighbours
  in one block agree better than those in two, so a part of it is the blur, which every block has from its own stars.

**Two maps without a common exposure.** 12 blocks (768 tiles, 0.16 square degrees) were made twice, from August alone and from
January alone, and `survey.py compare` tests what the maps state. First, do they list the same sources?

| Signal-to-noise in one map | Sources of August | not in January's | Sources of January | not in August's |
| --- | --- | --- | --- | --- |
| 5 to 7 | 30,274 | 9.2% | 28,196 | 12.8% |
| 7 to 10 | 28,850 | 0.35% | 29,605 | 0.24% |
| 10 to 30 | 54,210 | 20 | 55,687 | 8 |
| above 30 | 23,956 | 1 | 24,581 | 7 |

Second, are the errors right? The table gives half the width that holds 68% of the differences of the light within 0.5 arcsec,
over the stated error. One would be right. The classes go by the light of both maps over the error of their difference:

| Signal-to-noise | VIS | Y | J | H |
| --- | --- | --- | --- | --- |
| 1 to 3 | 0.70 | 1.01 | 0.97 | 1.02 |
| 3 to 10 | 0.82 | 0.93 | 0.93 | 0.94 |
| 10 to 50 | 0.89 | 0.85 | 0.85 | 0.85 |
| 50 to 200 | 0.73 | 0.89 | 0.84 | 0.88 |
| above 200 | 1.32 | 1.33 | 1.37 | 1.60 |

- `LEVEL` and `BEYOND` are both needed for this. Without them the infrared light of faint sources differs by 1.6 to 2.1 times
  the stated errors, and with `LEVEL` alone by 1.2 to 1.3 times.
- The blur of the infrared camera has three corners and turns with the telescope, which moves 6% of the light of a point. So
  `compare` gives each map the blur of the other first.
- The brightest sources differ by 0.2 to 1.2% of their light, for the shape and the place of the blur. The stated errors do not
  hold this.
- Within 0.3 reaches of a star or its spikes, the light on the two dates differs by 14 to 23 times the stated errors. At 0.6 to
  1 reach it is 1.4 to 1.8 times, and farther away the star does no harm.

**A deeper survey.** JADES has a catalogue of 94,000 sources from JWST and Hubble in the middle of this map ([its second
release](https://archive.stsci.edu/hlsp/jades)). It goes much deeper, so it can tell which sources of the map are real, and
which ones the map does not have. First, the sources of the map that lie on one of JADES, less what chance gives:

| Signal-to-noise | VIS | Y | J | H |
| --- | --- | --- | --- | --- |
| 5 to 6 | 93.5% | 96.3% | 97.1% | 96.8% |
| 6 to 7 | 95.2% | 98.2% | 97.4% | 98.2% |
| 7 to 10 | 96.3% | 97.8% | 97.8% | 98.1% |
| 10 to 30 | 97.5% | 98.2% | 98.1% | 97.9% |
| above 30 | 98.4% | 97.9% | 98.1% | 98.3% |

Second, the sources of JADES that the map has in any filter, by their magnitude within 0.5 arcsec. Each magnitude stands for
the half that follows it:

| | 25 | 25.5 | 26 | 26.5 | 27 | 27.5 | 28 | 28.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VIS | 94% | 95% | 94% | 92% | 89% | 73% | 44% | 17% |
| Y | 97% | 95% | 95% | 90% | 78% | 53% | 26% | 10% |
| J | 97% | 95% | 94% | 89% | 74% | 49% | 24% | 8% |
| H | 97% | 95% | 92% | 88% | 73% | 47% | 21% | 7% |

- The two lists take large galaxies apart in different ways, so neither table reaches 100%. JADES also leaves some places out:
  a source with a signal-to-noise ratio of 118 at 53.01067, -27.87549 is plain in all four filters, and JADES has none there.
- **The light of faint sources.** Without `BEYOND` the light in J and H of a source of 3 to 5 times its error is 17 to 23% below
  that of JADES, 0.7 to 0.9 of its error. With it, the light in J and H is that of JADES to within 0.3 of the error, from 1 to
  100 times it. The light as a point (`POINT`) comes from the record alone and loses nothing.
- **Another zero in the visible.** From 3 to 30 times its error, a source has 5 nJy more in VIS than Hubble's filters give,
  whatever its brightness, colour or size. So the two differ in the zero of the empty sky, by 3e-4 MJy/sr, which is nearly the
  error of a faint source. Which of them is right is not known. In J and H, against filters of JWST, it is -2 to 8 nJy, a
  small part of the error.

## What moved and what changed

Visits that are more than 30 days apart are different dates. The exposures of a date judge each other, so that a supernova does
not pass for false light. The sky is that of all exposures. About this sky, `Record.motion` gives the shift and the change of
light of every source on the first and the last date, and `Record.change` finds what is left. The dates are 179 days apart.

**Galaxies should stand still**, so what they show is the error of the method. The scatter is that of the shifts and changes over
their stated errors, and one is right:

| Signal-to-noise | Galaxies | Median shift east, north | Median error | Scatter of the shift east, north | Scatter of the change of light |
| --- | --- | --- | --- | --- | --- |
| 10 to 20 | 249,617 | 0.2, 0.2 mas | 24.1 mas | 0.91, 0.91 | 0.99 |
| 20 to 50 | 173,896 | 0.3, 0.2 mas | 12.2 mas | 0.91, 0.91 | 0.99 |
| 50 to 100 | 56,187 | 0.2, 0.2 mas | 5.8 mas | 0.90, 0.89 | 0.99 |
| above 100 | 26,551 | -0.2, -0.2 mas | 3.2 mas | 0.83, 0.80 | 1.02 |

**Stars should move as Gaia DR4 says.** The galaxies of a tile do not move, so their mean is the zero of its motions. From G = 18
to 21 the stars follow Gaia to 1.1 to 1.7 mas on each axis. Brighter ones saturate. The share is how much of Gaia's motion ours
holds, from a fit that allows for the errors of both. Most of Gaia's own error comes from its parallaxes, for the dates are half
a year apart: 0.2 mas to the east at G = 18 to 19, 1.0 mas at 20 to 21 and 7 mas above 21.

| Star of magnitude G | Stars | Scatter of what Gaia says, east, north | Scatter of the difference | Over the stated error | Share |
| --- | --- | --- | --- | --- | --- |
| below 18, saturated | 378 | 4.6, 4.4 mas | 11.8, 11.4 mas | 2.4, 2.3 | 0.40 ± 0.02 |
| 18 to 19 | 278 | 3.7, 3.9 mas | 1.2, 1.1 mas | 0.7, 0.6 | 0.91 ± 0.01 |
| 19 to 20 | 383 | 3.0, 3.4 mas | 1.2, 1.3 mas | 0.7, 0.8 | 0.90 ± 0.01 |
| 20 to 21 | 521 | 3.3, 3.1 mas | 1.7, 1.4 mas | 0.8, 0.7 | 0.90 ± 0.01 |
| above 21 | 116 | 7.1, 3.5 mas | 6.8, 2.5 mas | 1.1, 0.9 | 0.83 ± 0.05 |

**But motions come out too small**, at 0.90 of what Gaia says. Made-up stars that move in the real exposures of one tile
show three causes:

- A record shares every value between cells. This takes 3% from the motion of a bright star and 7% from that of a faint one.
- Its weights fell in the middle of a bright star, which held the star back by 4%.
- The pointing of an exposure follows the brightest star of a tile by 4 to 5% of its motion. The galaxies around the star then
  seem to go the other way, so `motions.py` takes the mean of a tile's galaxies as the zero of its motions. Without this the
  share is 0.86.

The first two lie in torchsky's code, which has been repaired since these tiles were made. There the made-up stars come out at
0.99 of their motion instead of 0.93. The 60 tiles whose stars move most, made again with the repaired code, have 87 stars of
magnitude 18 to 21. In this map their shifts are 0.90 ± 0.01 of what Gaia says, and in the new tiles 0.97 ± 0.01.

**What did.** A source counts here if chance alone does this to one in 1.7 million:

| | Sources | Moved | Changed the light within the blur |
| --- | --- | --- | --- |
| Stars in Gaia DR4 | 1,298 | 157 | 30 |
| Galaxies in Gaia's list | 273 | 0 | 3 |
| Other points | 25,230 | 144 | 205 |
| Other galaxies | 505,978 | 77 | 258 |

**The list of changes** holds every place where something came, went or changed in the visible camera by seven times the error or
more. In a map of this size noise makes about 30 changes from six to seven times the error, and less than one above. The list also asks for four
exposures on each date and for the shape of a point. 324 places pass:

| | Places |
| --- | --- |
| Away from the middle of a galaxy, or without one, as supernovae are | 187 |
| In the middle of a galaxy or in a point, with a source of X-rays that Chandra or XMM-Newton saw | 47 |
| In the middle of a galaxy or of a knot in it, without one | 55 |
| In a point, as stars and quasars are, without one | 35 |

**How many of them are false?** `survey.py tiles --halves` makes tiles from two halves of the exposures that share all days, so
whatever changes between the halves is false. In 383 tiles with 73,732 sources ten changes pass, and all ten lie at places of
the real list. There the light did change between the dates. A half holds both dates, and its exposures throw each other out.
Nowhere else is there one, and no source has moved or changed. The noise falls off fast: 185 peaks have 4.75 to 5.75 times the
error, three have 5.75 to 6.5, and none has 6.5 to 8. The test does not see what turns with the telescope, because both halves
have the same angles.

**How faint may a change be?** `survey.py tiles --lights` puts 40 points of known light into one of the two dates of each tile,
two thirds of them beside a source, as supernovae are. The table counts those that no bright star reaches (it does over 5% of
the area) and that four exposures show on each date. In magnitudes, 60 nJy is 27.0:

| Light in nJy | 15 to 30 | 30 to 45 | 45 to 60 | 60 to 100 | 100 to 300 |
| --- | --- | --- | --- | --- | --- |
| Points in 60 tiles | 518 | 308 | 222 | 380 | 848 |
| In the list | 16 | 170 | 213 | 372 | 838 |

So 1,210 of 1,228 points above 60 nJy are in the list. The other 18 lie within 0.35 arcsec of the middle of a source that is at
least six times as bright. In the visible camera the list gives the points 0.98 of their light, because of the sharing between
cells named above. In the infrared it gives them the right light: 0.99, 0.99 and 1.00 of it in Y, J and H, each ± 0.01.

**Day by day.** The visits of August lie on three days, the 3rd, 6th and 7th. So every change also has its light on each day, in
all filters (`days` in the report). Only the exposures of one day judge each other there. Where a source appears between two days
of a date, the date throws out those from before, because those from after outvote them. This can make its light on the date 2%
wrong in the infrared, because the wings of the blur are left in the exposures from before. Ten changes also differ within
August by more than five times the error. These differ most, in nJy in the visible camera:

| Place | What it looks like | 3 August 2024 | 6 August | 7 August | 30 January 2025 |
| --- | --- | --- | --- | --- | --- |
| 53.62548, -28.04974 | Supernova on the rise | 114 ± 10 | 489 ± 9 | 516 ± 11 | 170 ± 9 |
| 52.93849, -28.08549 | Blue point that fades fast | 243 ± 5 | 136 ± 9 | 108 ± 8 | 12 ± 4 |
| 53.43838, -27.68049 | Supernova on the rise | 187 ± 6 | 289 ± 7 | 324 ± 8 | 31 ± 4 |
| 52.92074, -27.45700 | Knot of a blue, disturbed galaxy | 109 ± 9 | 223 ± 8 | 255 ± 10 | 121 ± 6 |

Every single exposure agrees. The blue point lost 0.9 magnitudes in four and a half days, faster than most supernovae fade.
None of these four is in the lists of transients that are named below, and nobody else has checked them.

**One is most likely a supernova in its first days.** It is the first of the four, and lies in a knot of a disturbed galaxy.
This is its light in all filters, in nJy:

| Day | Exposures | VIS | Y | J | H |
| --- | --- | --- | --- | --- | --- |
| 3 August 2024 | 4 | 114 ± 10 | 226 ± 50 | 282 ± 50 | 349 ± 58 |
| 6 August | 4 | 489 ± 9 | 486 ± 66 | 332 ± 71 | 432 ± 75 |
| 7 August | 3 | 516 ± 11 | 415 ± 66 | 645 ± 68 | 367 ± 73 |
| 30 January 2025 | 4 | 170 ± 9 | 402 ± 53 | 422 ± 51 | 449 ± 59 |

Within three and a half days it brightened by the light of a source of magnitude 25.0. Most of the new light is blue, as it is
when a star has just exploded.

**Two new lights lie in one spiral galaxy**, at 52.60385, -27.57243 and 52.60443, -27.57234, 1.9 arcsec apart. Both came between
August and January, with 3,270 and 1,010 nJy in the visible camera. Their colours differ, so two supernovae are more likely than
one that a gravitational lens shows twice. Nobody has checked them.

Five things look like changes and are none:

- **Colour.** The mirror that splits Euclid's light between its cameras moves the red light of a source by up to 4 milliarcsec
  from its blue light ([the Euclid team](https://arxiv.org/abs/2611.15890), section 4.2.3), along an axis of the telescope.
  Between August and January the telescope turned round, so red stars seem to go 8 milliarcsec another way than blue ones. With
  `--colours` the report learns this as a straight line in colour, one from the stars of Gaia and one from the galaxies. The
  motions of stars of G = 19 to 20 then differ from Gaia DR4 by 1.2 milliarcsec to the east and 1.3 to the north, instead of 2.7
  and 2.3. And 144 of the points that Gaia does not list seem to have moved, instead of 288.
- **A faint glow** a few arcsec wide on one of the dates. The matched filter makes many points of it. So a change also has to be
  clear with a level of its own.
- **Light that the blur moves.** A small shift, or a blur that is not quite right, takes light from one side of a bright galaxy
  and gives it to the other. So a change within 0.4 arcsec of a source has to be more than 7.5% of its light. The blur also has
  three corners, which turned round between the dates, so two pictures of the same galaxy differ. The report judges the shape of
  a change by pictures in which both dates show what they have in common through one blur. The 51 tiles in which a change had
  failed by its shape alone were made again for this.
- **A cosmic ray on a date with few exposures**, which the others of its date cannot tell from a source.
- **The trail of a saturated star.** It runs along the columns of the detector, and the archive does not mark its ends. For a
  star of magnitude 12 they lie 26 to 31 arcsec away. So a change may have no more than 50 cells in one piece. A point has 23.

**JWST saw two of the supernovae.** Public images of NIRCam show a new point of light at 53.04984, -27.89283 and at 53.14499,
-27.77827. There was none in 2022 and 2023. This is the light of the second one on five dates, in nJy:

| Filter | 30 September 2025 | 17 October | 18 November | 8 December | 31 December |
| --- | --- | --- | --- | --- | --- |
| F150W | 21.4 ± 0.6 | 14.0 ± 1.6 | 10.1 ± 0.8 | 10.1 ± 1.6 | 8.9 ± 0.8 |
| F200W | | 29.6 ± 0.7 | 25.4 ± 0.9 | 21.6 ± 1.6 | 21.1 ± 0.8 |
| F277W | | | | 21.1 ± 1.7 | 16.8 ± 1.0 |
| F356W | 51.9 ± 1.8 | | | 23.5 ± 2.0 | 21.1 ± 1.1 |

In the visible camera Euclid saw nothing there in August 2024 (4 ± 4 nJy) and 100 ± 3 nJy in January 2025. The images are of
programs 1180, 4549, 5324, 7336 and 8060.

**Other telescopes saw eight of the changes.** The list was held against the transients of three papers, on
[Euclid's first release](https://arxiv.org/abs/2503.15334) and on Rubin's first images
([one](https://arxiv.org/abs/2507.22864), [two](https://arxiv.org/abs/2507.22156)), and against the 828 objects of ZTF's alerts
in this field, from [ALeRCE](https://alerce.online). The light is in nJy in the visible camera, less the level around the place:

| Place | Name | Seen by | August 2024 | January 2025 |
| --- | --- | --- | --- | --- |
| 53.26566, -27.34375 | AT 2023spc | ZTF, ten times from 11 to 26 September 2023, at magnitude 19.5 to 19.9 | 116 ± 6 | 18 ± 6 |
| 53.19741, -27.42963 | ZTF23abdswgw | ZTF on 11 and 15 September 2023, at magnitude 20.4 and 20.5 | 45 ± 3 | 0 ± 3 |
| 53.12477, -27.73981 | AT 2024aigg | ZTF on 12 September 2024, Rubin in November and December 2024 | 166 ± 11 | 871 ± 12 |
| 53.21257, -27.68128 | AT 2024aigj | Rubin in November and December 2024 | 54 ± 5 | 319 ± 5 |
| 52.73153, -27.86635 | AT 2024aigw | Rubin in November and December 2024 | 84 ± 5 | 199 ± 5 |
| 52.92356, -28.08632 | ECDFS 21, in the middle of a galaxy | Rubin in November and December 2024 | 868 ± 9 | 1,522 ± 10 |
| 52.83656, -27.94702 | ECDFS 1690, in the middle of a galaxy, with X-rays | Rubin in November and December 2024 | 10,451 ± 121 | 13,417 ± 121 |
| 53.11255, -27.68482 | ZTF20achuujk, a quasar at redshift 0.734 | ZTF, 13 times from October to December 2020 | 53,876 ± 457 | 37,846 ± 457 |

The three supernova candidates of Rubin that lie where the map has both dates are all in the list. Eleven other candidates of the
second paper lie there too and are not: none changed by more than 6.7 times the error between August and January. AT 2023spc still
shows at magnitude 26.2 eleven months after ZTF found it, where the paper on Euclid's first release gives a limit of the same
size. The two supernovae that JWST saw are in none of these lists. The Transient Name Server itself was not searched.

## What it does not do

| Limit | What happens |
| --- | --- |
| One sky for all dates | A star that moves or changes between the exposures is smeared. `motions.py` says so, and the sky does not |
| One blur for all colours | A source has the place and the blur of light of the usual colour |
| The exposures of a date judge each other | Light that only a few of them show goes out with the cosmic rays, such as a flare of some hours |
| Changes are looked for in the visible camera alone | What changes only in the infrared, such as a supernova behind much dust, is not in the list. The light of each change in the infrared is |
| Wings and spikes of bright stars | They are not in the blur, so they stay in the sky and in the list. `GLARE` tells which sources they touch |
| The scale of the light | The gains of the detectors are not fitted. They hold to one percent |
| Light of sources beside a bright star, in the lists of the dates | `flux`, `flux error` and `share in the blur` there were measured with one level for each part of a tile. The light of a bright star just outside of a part spoils this level, so some fluxes are far off. torchsky is repaired. The table of the map does not have this, and the changes with their light and kinds do not depend on it |
| Light that the sky of both dates does not hold | In VIS the light of a change is 2% too small, and motions are too small, as said above. torchsky is repaired, and the tiles would have to be made again |

## Run it

As in the [README](README.md#run-it), with `$later` and `$many` from there.

```sh
visits="2960 2964 3024 3025 3029 3030 3031 3042 3043 3044 3048 3049" later_visits="6132 6133 6136 6141"
pixi run -e test -- python $many/survey.py plan both.json 53.1 -27.8 1 $visits $later_visits  # belongs next to nircam.json there
for k in 0 1 2 3 4 5 6 7; do $later survey both both; done                      # sessions share the tiles

# when all are done: the reports and the lists, one map per filter, and a picture. gaia.csv is what Gaia's archive gives for
# the query at the top of motions.py
$later atlas both both 53.1 -27.8 1 --gaia $arc/gaia.csv --plan $arc/both.json
$later pictures colour both 53.1 -27.8 1 Euclid_VIS,Euclid_Y,Euclid_H --blurs 0.16 0.39 0.50 --white 0.4 0.8 1.0

# the list against Gaia and JADES, and once more what changed, now with the X-ray sources. both.fits is the list that atlas
# wrote, and both/dates belongs to the tiles. xrays.csv has the active nuclei that HEASARC's tables of Chandra (7 Ms, 250 ks)
# and XMM-Newton list in this field, with the columns ra, dec and error
pixi run -e test -- python $many/checks.py both.fits checks.json --gaia gaia.csv --jades jades.fits
pixi run -e test -- python $many/motions.py both/dates dates.json --gaia gaia.csv --plan both.json --colours both.fits \
  --near X-rays=xrays.csv

# some tiles from each date alone, and whether they differ as much as both state
pixi run -e test -- python $many/survey.py plan august.json 53.1 -27.8 1 $visits
pixi run -e test -- python $many/survey.py plan january.json 53.1 -27.8 1 $later_visits
for date in august january; do $later survey $date $date --blocks 2299874,2299885,2299889; done
$later compare august january

# what motions.py finds where nothing changed, and how faint a change it finds
$later survey both null --blocks 2299866,2299878,2299885,2299896,2301252,2301264 --halves
$later survey both lights --most 3 --lights $arc/survey/both.fits
for test in null lights; do
  pixi run -e test -- python $many/motions.py $test/dates $test.json --gaia gaia.csv --plan both.json --colours both.fits
done
```

To make some tiles again with newer code, take away their `.pt` and `.taken`. First see that no job with older code still runs. It
looks for free tiles until there are none, so it would take these and make them as before.
