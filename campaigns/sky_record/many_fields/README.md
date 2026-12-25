# One rule, trained on many public fields

One small network turns a sky record into a sky, for every filter and every kind of place. It learned from 197 public fields
of JWST, Hubble, CFHT and WISE, 12 more followed the training, and 45 others test it, 11 of them from Euclid, which the
rule has never read. The record is `torchsky.experimental.record`, and the network is part of `torchsky.experimental.learned`.

| File | What it does |
| --- | --- |
| `nircam.json` | The fields: place, kind of sky, training or test, and the exposures of each filter |
| `hubble.json`, `megacam.json` | The same for the filters of Hubble and of CFHT's MegaCam in those fields |
| `megacam_layout.json` | Where the 40 detectors of MegaCam lie, for exposures that nobody has calibrated |
| `filters.py` | The filters of NIRCam, ACS, WFC3, MegaCam, WISE and Euclid |
| `nircam.py`, `hubble.py` | Where public exposures and blur tables are; how one exposure is opened |
| `wise.py`, `euclid.py` | Which places of these surveys are fields, and how their exposures are opened |
| `wise.json`, `euclid.json` | Those fields, in the form of `nircam.json` |
| `euclid_train.json`, `goods_deep.json` | 68 more places of Euclid. The networks that state the errors learn from them |
| `stars.py`, `megacam.py` | The blur, pointing and zero point of an exposure from its own stars; how MegaCam's exposures are opened |
| `archive.py`, `cameras.py` | What they share, and one way to ask any of the space telescopes |
| `prepare.py` | Makes a field ready: aligns its exposures, takes out backgrounds, stripes and cosmic rays, scales the noise |
| `add_hubble.py` | Makes Hubble's filters ready and puts them on the frame of the NIRCam filters of a field |
| `add_ground.py` | The same for MegaCam's filters, and a field twice as wide from the ground alone |
| `batches.py` | Draws training samples: place, angle, flip, cell size, filters, and which exposures are given |
| `train.py` | Trains it to predict the exposures that it was not given |
| `networks.py` | Reads and writes the weights of the three networks of `torchsky.experimental.learned`, and makes the file that comes with torchsky |
| `sure.py` | Learns how much of the last solve to take, and how wrong that solve is |
| `sums.py` | Learns how wrong the mean light of a block of cells is. The error of any sum follows from it |
| `law.py` | The likelihood that teaches both. An error shows only in products of two halves of the exposures |
| `reads.py` | Checks the stated errors of apertures, shapes and colours on exposures that the sky has not seen |
| `blur_error.py` | Measures how much light a wrong blur moves, from pairs of exposures at another angle or date |
| `noise.py` | Measures the noise of the prepared fields once more, about the learned sky |
| `pattern.py` | Looks for noise that stays on the pixels of a detector, and takes it out of the fields |
| `score.py` | Compares the rule with classical skies on the test fields |
| `summary.py` | Turns those scores into a few tables over all filters of the test fields |
| `chart.py` | Draws the main result: the squared error of the final sky over that of the best classical sky, filter by filter |
| `picture.py` | One exposure per filter, what the rule makes of it, and all the other exposures |
| `limits.py` | Asks what limits the final sky: the noise, the method, or what the model of the exposures leaves out |
| `points.py` | Puts a fit of one point in the place of every star that stands alone, and compares it with the final sky |
| `hidden.py` | Collects examples of filters without an exposure: what the others show there, what the rule says, and what there is |
| `patch.py` | Makes a map larger than a field from a few visits of Euclid, and small pictures of it for a page that zooms |
| `dates.py` | Compares two dates of such a map: which sources the later date confirms, whether the errors of fluxes hold, what changed, and how bright each clear change is on every visit |
| `motions.py` | Measures every source of such a map on two dates: how far it moved, and how much its light changed. It needs no prepared field, only torchsky's public functions |
| `speed.py` | Times every step from exposures to the final sky on one processor core |
| `submit.py`, `canfar.sh` | Run these steps in sessions on CANFAR |
| `test_many_fields.py` | Checks that need neither network nor real data |

## The fields

124 places with 4,613 exposures from 132 programs, in 28 filters:

| Kind of sky | Training | Test |
| --- | --- | --- |
| Blank | 22 | 3 |
| Nebulae | 19 | 4 |
| Spiral galaxies | 17 | 3 |
| Galaxy clusters | 14 | 2 |
| Stars | 14 | 2 |
| Compact galaxies and nuclei | 11 | 2 |
| Dwarf galaxies | 7 | 1 |
| Galactic centre | 2 | 1 |

- They come from the list of public, full-frame NIRCam images in MAST on 21 December 2026.
- Each place has six or more exposures in each of two or more filters. No two places are closer than 6 arcminutes.
- A field uses one short-wave detector (B1 or B2, which see little stray light) and the long-wave detector around it.
- A filter gives six to eight exposures, taken in turn from all of its visits. A field keeps six filters at most.
- I sorted the places into kinds by hand, from the names of the targets and programs, and set the 18 test fields aside
  before the first training.

Three filters of two fields could not be aligned and are left out: F187N of `f032`, F070W and F115W of `f067`.

### Hubble

64 of the fields, 7 of them test fields, have Hubble images at their middle: 267 pairs of field and filter, from 0.22 to
1.67 micron, with 1,257 exposures of ACS/WFC, WFC3/UVIS and WFC3/IR from 117 programs.

- They come from the list of public images in MAST on 22 December 2026.
- A filter gives three to eight exposures, taken in turn from its visits. A field keeps six of Hubble's filters at most, as
  far apart in wavelength as they can be.
- An exposure of ACS or UVIS holds two chips, and each counts as an exposure of its own. Two or more exposures come from
  every visit, because a cosmic ray is told by the others of its visit.
- The filters are put in place one after the other, from red to blue. Each is tried on the three nearest in wavelength that
  are there, and goes on the one where its place comes out best. It is left out if that place is not known to an eighth of
  the width of its blur.
- The search for that place covers the whole image, because a pointing can be far off. JWST's positions of the cluster
  NGC 6440 (`f058`) are 46 arcsec from those of Hubble, which are tied to Gaia.
- The blur is the public table of the filter, or a mix of those of its two neighbours. ACS has tables of its own for F606W and
  F814W after May 2009. The code uses them now. The fields here were made before that, which
  [hardly matters](#what-did-not-work).

### MegaCam, from the ground

74 of the fields, 9 of them test fields, were seen by MegaCam on the Canada-France-Hawaii Telescope: 332 pairs of field and
filter, from u to z, with 2,809 exposures.

- They come from the list of public images at CADC on 22 December 2026: 40 to 700 seconds long, from the four years that
  have the most of them. Up to twelve are tried for a filter, one from each night in turn.
- **No table tells the blur of the air, so the stars of each exposure do.** Each star that stands alone is an exposure of one
  small sky, a point of light seen through the blur. The library calibrates the stars on that sky and gathers them, and the
  sky is the blur. Gaia's catalogue (DR4) tells where the stars are. This is the only use of a catalogue here, and it is a
  calibration of the instrument.
- The same stars tell the pointing, which the header can have wrong by 30 arcsec, and the light that clouds have taken.
- The archive's headers are linear, and leave out the distortion of the camera: up to 1.8 arcsec in its corners. A cubic term
  measured on 2,125 stars brings that to 0.02 arcsec. The headers also misplace the detectors, by up to 0.6 arcsec in the
  corners of the camera and a few by 15 arcsec, so the stars place each detector by itself.
- The exposures of a filter with the most alike blurs are kept, eight at most. Their widths differ by 12% at most. The sky
  that they show in common settles the pointing of each to a tenth of a pixel, and brings them to their mean blur.
- The filters go on the frame of those of JWST and Hubble like Hubble's own, the sharper one blurred to the width of the
  other. Stars have put all of MegaCam's filters on one frame already, so a filter that shows too little goes with the rest.
  Each is looked for only where its stars allow it. It also goes with the rest if it disagrees with most of them by seven
  times its error.
- MegaCam sees far more than a field. So each field has a second one, with `g` after its name: 144 arcsec wide in place of
  72, with MegaCam's filters alone.

### WISE, the whole sky

60 more fields lie evenly over the whole sky: the middles of the 48 pixels of a division by HEALPix to train on, and of the
12 pixels of the next coarser one for tests. No other choice was made, but two of the 12 later served to follow the
training. A field is half a degree wide.

- WISE took every place several times, in four filters from 3.4 to 22 micron. Its blurs are 7 to 18 arcsec wide, a hundred
  times wider than those of JWST.
- The exposures are the single ones of its first survey, up to sixteen for a field: those whose middles lie the nearest.
- The blur is the mean of the 81 public tables over the detector. It differs by up to a tenth from place to place there.
- The archive has placed every exposure by its stars, and the small part on a field could not do better. So only the
  backgrounds are brought together.
- Asteroids and satellites cross the exposures and shine in the long filters. A value is left out where the mean over one
  blur misses the common sky by five times its error.

### Euclid

The rule has never read an exposure of Euclid. 11 fields, 144 arcsec wide, ask what it makes of a telescope that it does not
know. The two networks that state its errors have read Euclid at 68 other places: 48 that lie evenly over the first data
release, and every fifth field of the [map of GOODS-South](#a-map-larger-than-a-field-on-two-dates), with the exposures of
both dates. All of them are more than 8 arcminutes from every test field.

- The test fields are the middles of the 192 pixels of a division by HEALPix that the first data release covers in all four filters,
  eight places, and those of its three deep fields.
- A filter gives up to sixteen exposures: the long ones of the visible camera, and Y, J and H. Euclid takes four of a place,
  and more of the deep fields.
- An exposure is a file of several gigabytes. Only the rows of the detectors that lie on a field are fetched.
- The public blur of the visible camera has one value per pixel. Sines and cosines through these give the ones between.
- The blur of the infrared camera has three corners, and half of its detectors see it upside down. Their tables are turned.
- A star that is far too bright leaves a strip of false light beside it in the visible camera, which no flag tells. So every
  exposure is compared with the others over cells of 16 pixels, and a cell that they contradict is left out.
- The archive marks the pixels of the visible camera that a cosmic ray has hit, but not those beside them, which hold a part
  of its charge. One in 300 of these is above five standard deviations, and elsewhere one in 100,000 is. So they are left
  out too.
- Some cosmic rays in the near infrared have no mark, with up to 100 times the noise. Where few exposures see a place, the
  common sky shows one as a star. So the values of every exposure are compared with the mean of the others at the same
  place, and of those that disagree by five standard deviations the one that is furthest off is left out.

## What the rule learns

Every step draws new squares of sky. Each has its own place, angle, flip and cell size, one to five filters, and a random
split of the exposures. Some are given to the rule, and it must predict the others, pixel by pixel. One filter in five is
hidden altogether.

Twelve fields were kept aside with `--dev`, to follow the training and to choose between ways to do things: six places of
JWST's, the wide fields of MegaCam at four of them, and `w04` and `w07` of WISE. These two were test fields at first.

So that the rule does not count on the widths of the telescopes that it has seen, every other square is said to be larger or
smaller on the sky than it is, by a factor of 8 at most (`--zoom`).

A telescope can be further out still. Then it is described to the rule as the nearest that the rule knows. The file with
the weights holds the range of each of the six numbers that describe a filter, without the rarest hundredth at each end.

From coarse cells to fine ones, the rule predicts how far the light of a cell may be from what the coarser cells say. It
does so twice, for a quiet sky and for a cell with something in it, and the data of all filters decide between the two. The
first cell covers the whole map, however wide that is.

What the exposures see of a cell that they cover only in part is not the light of the whole cell, which may scatter by as much
as its mean. So before the rule reads a cell, a formula takes weight from such data: the more, the brighter they are and the
less of the cell they cover. Else the rule paints a glow beyond the edge of an exposure that ends at a bright galaxy. In
SMACS 0723 the squared error of the blank sky there was 12 times the noise of the given exposure, and is 0.2 times with the
formula.

In the spiral galaxy NGC 1792, which no training read, compact spots at signal-to-noise 30 to 100 show 95% of the light that
the given exposure has there, and 87% with one answer for both. Other exposures see 101%.

The sky has no preferred direction. So the rule reads the coarse levels from four sides, and takes the mean. On `f174` this
takes 3% off the squared error from one exposure and 1% from three, on `f053` 0.3%, for 3 seconds more at most.

Several sessions can share one training (`--team FOLDER --member N`). Each draws its own squares, and every 40 steps they
take the mean of their weights. All fields together need 120 GB of memory. With `--most 28` a session holds 28 at a time,
and every 20 seconds a new one takes the place of the oldest.

**The trainings behind the weights.** Each starts from the weights of the one before, with a rate that falls to zero, on
sessions of 8 processor cores. The last one made the weights that come with torchsky:

| Training | Fields | What was new | Steps | Sessions, hours |
| --- | --- | --- | --- | --- |
| First version | 99 of JWST, with Hubble | See `../results/many_fields_weights.json` | 33,429 | 3 to 6 |
| `rule32s` | The same | Each filter keeps its own colour where it has no exposure | 9,535 | 6, 2.0 |
| `rule32z` | The same | Sizes on the sky that are wrong on purpose | 10,080 | 3, 2.0 |
| `rule32t` | 197: 100 of JWST with the filters of Hubble and MegaCam, 49 of MegaCam alone, 48 of WISE | Four telescopes | 10,505 | 5, 2.5 |

The code of the training has gone on since then. It also counts the error of the mean light over the cells of every coarser
level, and draws trees of seven to nine levels where `rule32t` had seven. [What did not work](#what-did-not-work) says what
came of it.

## From the rule to the final sky

The rule tells how bright the sky is through the mean blur of a filter. Four steps in the library go on from there:

1. **One sharp image.** The rule's sky is made the blur of an image. The image tells what the blur of each single exposure
   makes of that sky. This needs double precision. In single precision, on a made-up sky with stars of 25,000 times the
   noise, the first pass has twice the squared error in F277W, and another number of processor threads gives another sky.
2. **The last solve.** The given exposures may change the sky by the error that the rule states, and each source by a third
   of its own light. The errors of light add up as light does, so a star changes as a whole, at its own place.
3. **`Sure`**, a second small network. The rule has read the exposures already, so the solve gives faint light some of their
   noise back. `Sure` says how much of the step to take, and how wrong the solve is. The error goes from the one that the
   rule states to that of the solve just as the light does.
4. **A second pass**, for bright sources. The exposures are gathered once more about the first sky, and everything is done
   again.

On one processor core, a million cells of one filter take 14 seconds from the record to the final sky: 4 for the rule, 6 for
the sharp image, and 4 for the solve and `Sure`. This is for three filters of `f174` together
(`speed.py`, `../results/speed_one_core_many_fields.json`).

**How far the last solve may go.** The first version let every cell change by 3% of its light. That is too little at bright
stars, which the rule can miss by more, above all where the core of a star has no data. The table divides the squared error
of the solve by that of the first version, from one exposure on the development fields `f174` and `f053`:

| Filters of | Pass | 10 to 50 | 50 to 200 | above 200 |
| --- | --- | --- | --- | --- |
| JWST | 1 | 0.92 | 0.77 | 0.85 |
| JWST | 2 | 0.92 | 0.72 | 0.83 |
| Hubble, infrared | 1 | 0.96 | 0.91 | 0.89 |
| Hubble, infrared | 2 | 0.95 | 0.85 | 0.81 |

**How `Sure` came to its form.** At first it stated the error of every cell by itself, and was told the filter. Its examples
came from 127 fields drawn by chance, and some medium and narrow filters were in one or two of them. On the development
fields it stated errors up to 20 times too small in such filters, though the sky there was good. So I taught twelve forms on
a part of the training fields, and judged them on the rest. Three things counted. The error of the final sky starts from the
one that the rule states. The network is not told the filter. And only the light teaches the share of the step, not the error
that is stated. It then learned from 20.8 million pixels of all 197 training fields. The table counts the filters, brightnesses
and numbers of exposures of the 12 development fields, by the stated variance over the real squared error:

| The error is stated by | Within a factor of two | More than five times too small | More than five times too large |
| --- | --- | --- | --- |
| The rule, of its own sky | 214 of 316 | 9 | 19 |
| The solve, by formula | 198 of 325 | 14 | 8 |
| The first form of `Sure`, from 123 fields | 188 of 317 | 32 | 19 |
| `Sure` | 211 of 314 | 8 | 18 |

**A later way to teach it.** This counts all pixels of a class alike, so a few hard training fields set the error that is
stated everywhere, and nothing tells the network that a field is hard. On JWST's development fields the stated variance is
mostly too large: 2.0 times the real squared error at signal-to-noise 10 to 50, and 6 times above 200, in the median. Now
every row of examples (one filter and class of brightness in one draw) has a factor of its own on the stated error. The
inverse of its square has a gamma law with the mean one. The shape of this law is learned for every class, and the factor
is integrated out. What is stated is then the error in a usual field. Both ways learned from the same examples. The table
counts those of the development fields after two passes:

| Telescope | Within a factor of two: in torchsky 0.7.0 | The later way | More than five times too large | The later way | More than five times too small | The later way |
| --- | --- | --- | --- | --- | --- | --- |
| JWST | 85 of 179 | 123 of 179 | 26 | 10 | 2 | 3 |
| Hubble | 26 of 49 | 24 of 49 | 7 | 5 | 1 | 1 |
| MegaCam | 34 of 67 | 26 of 65 | 3 | 1 | 10 | 16 |
| WISE | 29 of 36 | 27 of 35 | 2 | 1 | 0 | 2 |

The sky stays the same: its squared error changes by 2.5% at most in the median of every class with more than five cases.
In faint pixels of MegaCam's development fields both state too little. `sure.py` holds the later way. The network of torchsky
0.7.0 was taught with the loss `log V + e1 e2 / V`, where `V` is the stated variance and `e1`, `e2` are what two halves of
the exposures find left of the light.

**Taught once more, after torchsky 0.7.0.** The examples were collected anew, with [the noise as it was
measured](#noise-that-stays-on-the-detector), [the error of every blur](#the-error-of-a-blur) and the 68 places of Euclid. The
table counts the cases of fields that neither network has read:

| Development fields | Within a factor of two, 0.7.0 | Now |
| --- | --- | --- |
| 12 of JWST, Hubble, MegaCam and WISE | 154 of 287 | 180 of 286 |
| 10 places of Euclid | 28 of 90 | 36 of 90 |

The final skies are as good. In the median, their squared errors are 0.99 to 1.01 times those with the first network. On
Euclid it is 0.89 times at signal-to-noise 10 to 200.

**Weights below zero.** The record shares each value between 16 cells, and some of these shares are a little below zero.
Between wide pixels, and beside holes, the total weight of a cell can end below zero. In F444W of `f174`, whose pixels are
three cells wide, this happens in half of the cells. A solve needs weights of zero or more:

- The first version cut the rest off, so the data counted up to 1.28 times too much, and `Record.detect` gave fluxes up to
  19% too low. Now the weights that are left are scaled, so that a point source weighs what it did before.
- Once a sky is known, a value beside a hole is shared between the four nearest cells, whose shares are all above zero.
- On the same two fields, this takes 29 to 31% off the squared error of F444W at signal-to-noise 50 to 200 after one pass,
  and 5 to 16% after two. The other filters gain 1 to 7%.

**Until it settles.** At first every solve took a fixed number of steps, 160 in most cases. That is too few beside a star of
tenth magnitude, and too many in an empty field. Now a solve stops when no cell would change by more than 0.03 times the error
that a point source has there. A Fourier filter that acts as far as the data reach brings this down to 20 to 145 steps, and the
sums that decide it are done in double precision. The table divides the squared error of the final sky by that of the fixed
steps. It is for the 11 development fields with exposures that made neither sky (`../results/settling.json`):

| Exposures | 10 to 50 | 50 to 200 | above 200 |
| --- | --- | --- | --- |
| 1 | 1.000 | 1.000 | 0.987 |
| 3 | 1.000 | 0.997 | 0.975 |

Fainter light does not change. The stated errors stay as good, or come closer to the real ones. A gradient through a sky now
needs 3 to 4 kB per cell instead of 13, since it solves for itself and keeps no steps.

## The error of a sum

Neighbouring cells share their errors, so the error of an aperture does not follow from those of its cells. If it is taken
to do so, the variance of the sums below comes out 1.6 to 90 times too small, 14 times in the median. `sums.py` teaches a
third network, `Squares`, how wrong the mean light of a block of 2, 4, 8 and more cells is. It has 721 weights, the same for
blocks of all sizes, for all filters and telescopes. From its answers for all sizes the library works out the error of any
other sum (`Sky.sum`).

`reads.py` checks this on 11 development fields, against exposures that the sky has not seen. The table gives the factor that
the stated variance needs to be right, by the radius of the aperture in widths of the blur:

| Sum | Filters of | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- | --- |
| Light in an aperture | JWST | 1.35 | 1.06 | 1.43 | 1.35 |
| | Hubble | 1.27 | 0.76 | 0.86 | 0.46 |
| | MegaCam | 1.20 | 1.00 | 1.48 | |
| | WISE | 0.76 | 0.91 | 1.09 | 0.29 |
| The same less the light in a ring around it | JWST | 1.06 | 1.23 | 1.06 | 1.23 |
| | Hubble | 0.62 | 1.00 | 0.68 | 0.32 |
| | MegaCam | 0.94 | 0.91 | 1.20 | |
| | WISE | 1.57 | 0.81 | 1.03 | 0.74 |
| Shape: the light along one axis less that across | JWST | 1.31 | 1.00 | 0.76 | 0.68 |
| | Hubble | 0.94 | 1.00 | 1.23 | 0.60 |
| | MegaCam | 1.72 | 1.13 | 1.09 | |
| | WISE | 0.86 | 0.62 | 1.31 | 1.00 |

- 42 of the 45 are right within a factor of two. The other three state too much: the light in eight blurs has 0.3 times the
  stated variance in WISE and 0.5 times in Hubble's filters, and 0.3 times there less its ring.
- **Colours:** at one place, the errors of two filters of one telescope have a correlation of 0.0 to 0.3. Those of two
  telescopes have none.
- **Samples:** the rule takes a little light from every faint source. This counts in the error of each, but it does not average
  out over many. `Record.measure` reads fluxes without the rule, for the mean of a sample.

## The error of a blur

No table of a blur is exact. In torchsky after 0.7.0, `Response(error=...)` states the share of a point source's light that one
date gets wrong, and all errors that come from a record count it. `blur_error.py` measures this share. It compares two
groups of exposures of one place, taken at angles 3 degrees apart or on days three days apart. Both see the same sky through
blurs that are wrong in ways of their own. The table gives the scatter of their difference over its stated error, first
without the share and then with it. The columns say how bright the light beside a place is, or on it, over the noise:

| Camera | Pairs, places | Share | Blank | Beside a source | 30 to 100 | 100 to 300 | above 300 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| JWST NIRCam | 107, 29 | 1.9% | 1.16, 1.15 | 1.97, 0.98 | 1.81, 1.07 | 3.70, 0.94 | 4.72, 0.49 |
| The same, filters without a table | 31, 21 | 4.0% | 1.25, 1.20 | 3.39, 0.83 | 3.22, 1.00 | 8.96, 1.08 | 9.95, 0.38 |
| Hubble ACS | 29, 13 | 2.3% | 1.03, 1.03 | 1.60, 0.66 | 2.29, 1.15 | 5.23, 0.97 | 7.15, 0.58 |
| Hubble WFC3, visible | 8, 5 | 2.5% | 0.98, 0.97 | 1.43, 0.79 | 1.95, 1.07 |  |  |
| Hubble WFC3, infrared | 49, 16 | 1.3% | 1.08, 1.08 | 1.43, 0.94 | 1.59, 1.10 | 2.91, 0.94 | 8.62, 1.06 |
| Euclid, visible | 100, 100 | 1.1% | 0.98, 0.98 | 1.12, 0.69 | 1.54, 1.15 | 1.72, 0.75 | 3.56, 0.59 |
| Euclid, infrared | 300, 100 | 0.8% | 1.05, 1.05 | 1.17, 0.93 | 1.25, 1.07 | 1.70, 0.99 |  |
| MegaCam | 369, 55 | 0.8% | 1.08, 1.08 | 1.29, 0.91 | 1.34, 1.11 | 1.92, 0.95 | 5.45, 0.95 |
| WISE | 88, 18 | 0.5% | 1.24, 1.24 | 1.27, 1.01 | 1.39, 1.28 | 1.64, 1.08 | 3.08, 0.80 |

- Without the share, bright sources differ between two dates by 1.6 to 10 times their stated error above signal-to-noise 100.
  With it, they do so by 0.4 to 1.1 times.
- What two dates get wrong in the same way does not show in their difference. It is not in the share.
- **How the error lies on the sky.** A wrong blur moves light, so it does no harm where the light is even. The library takes
  the squared differences of the light between a cell and those around it, each over the cube of the distance. This law has
  no size of its own. Of 15 other laws, some with a size, none explains the differences better for JWST, and the best one for
  each of the other cameras does so by less than 0.02 in the mean logarithm of the likelihood.
- `open_exposures` of torchsky states these shares. `../results/blur_error.json` holds the numbers.

## Noise that stays on the detector

A part of the noise is not new in every exposure. It stays on the pixels of the detector while the sky moves over them. So
two exposures that look at different places share it, and nothing else, in the same pixel. Where exposures look at one place,
they agree on light that is not there, and no number of them averages it away.

`pattern.py survey` measures it from pairs of exposures. In the 18 test fields of JWST and Hubble it holds this share of the
variance of the noise:

| Camera | Filters | Median | Largest |
| --- | --- | --- | --- |
| NIRCam, above 2.4 micron | 48 | 0.085 | 0.43, F356W of NGC 6397 |
| NIRCam, below 2.4 micron | 34 | 0.026 | 0.042 |
| ACS | 4 | 0.032 | 0.040 |
| WFC3/UVIS | 12 | 0.007 | 0.016 |
| WFC3/IR | 7 | 0 | 0.013 |

The exposures of Euclid, WISE and MegaCam show none.

In NIRCam it looks like noise in the dark frame that the archive subtracts from every exposure. It is white, and even over the
detector. In two filters of one program it is as large in counts per second, and mostly the same. Another program has another
one.

**Taking it out.** `pattern.py clean` puts all cutouts of one detector back in their places, whatever their filters, and gives
them to the library's `whiten`. From each pixel this takes what the other exposures tell about its noise, and the pixel keeps
the variance that they cannot tell. The table divides the squared error of the final sky by that from the exposures as they
came, on two development fields. Below 2.4 micron nothing changes:

| Field, filter | Share | Exposures | below 1 | 1 to 3 | 3 to 10 | 10 to 50 | 50 to 200 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `f174`, F277W | 0.37 | 1 | 0.98 | 0.90 | 0.75 | 0.88 | 0.98 |
| | | 3 | 0.87 | 0.84 | 0.64 | 0.79 | 0.97 |
| `f174`, F444W | 0.24 | 1 | 1.01 | 0.92 | 0.83 | 0.88 | 0.94 |
| | | 3 | 0.90 | 0.86 | 0.75 | 0.85 | 0.83 |
| `f053`, F300M | 0.13 | 1 | 0.93 | 0.98 | 0.97 | 0.97 | 1.00 |
| | | 3 | 0.91 | 0.98 | 0.96 | 0.96 | 0.98 |
| `f053`, F360M | 0.13 | 1 | 0.95 | 0.98 | 0.96 | 0.96 | 0.99 |
| | | 3 | 0.92 | 0.91 | 0.96 | 0.96 | 0.99 |

The rule has learned from exposures with the pattern. It is told how much noise is left, so it needs no new training: with
that noise said to be 0.7 or 1.4 times as large, the sky of `f174` gets no better than by 1 or 2%.

**What it means for the test.** In 11 of the 18 test fields some exposures look at one place with the same pixels. They share
the pattern as if it were light, so a sky that shows it looks right to them. That made our blank fields look better than they
are. Now an exposure checks a sky only where its pixels look at least 1.5 widths of the blur away from where the same pixels
of the given exposures look, and the two halves of the checks differ in the same way. 5 of 407 cases from one exposure and 19
of 329 from three have no such check, and are left out.

Where three given exposures look at one place, their common pattern still counts here as if it averaged away. `whiten` itself
states the noise of such exposures right, but it has to know which ones go into one sky, and the fields are cleaned before
that is drawn.

**The noise once more.** `prepare.py` measures the noise of an exposure about a sky that follows the same exposures closely.
Such a sky takes up a part of it: a quarter of the variance from three exposures of Euclid's infrared camera, and up to a
tenth from eight of JWST. The learned sky takes up a thirtieth at most. So `noise.py` finds one factor for every filter of a
training field about that sky. Later trainings read it. In the test below it has no part, and all skies there count with the
same noise.

## Placing an exposure, and finding its false light

`calibrate` finds the pointing, the gain and the background of an exposure about a common sky, and the values that are wrong.
On the two dates of Euclid, torchsky 0.7.0 had four troubles with this. The code after it, in
[a pull request that is not released](<https://github.com/sfabbro/torchsky/pull/38>), deals with them as follows:

- **Stars move, and sources change.** Every patch of the sky, as wide as the kernel of the blur, now has a shift, a gain and a
  level of its own beside those of the exposure. They follow Student's law with three degrees of freedom. So the exposure is
  what most patches agree on, and one star that moved does not pull it along.
- **Very bright stars.** Place `a073` holds a star of G = 10.6 that moved by 46 milliarcseconds. All its 40 exposures settle, and
  their pointings agree with those from sources beyond 30 arcseconds to about one standard error.
- **Cosmic rays on bright light.** A value is held against what the other exposures of the call see there, not only against the
  sky. Of 360 made-up rays on real stars, `calibrate` finds 119 of 120 on light of 50 to 200 times the noise, 98 of 120 up to
  1,000 times, and 96 of 120 above.
- **Light of which no single value stands out.** Means over small squares are held against the other exposures too. A satellite
  had crossed one of 40 exposures of place `a066`, and the faint wings of its trail made 295 false changes. None is left.

**The halo of a bright star is not false light.** Its rays turn with the telescope, so they differ in every exposure by 4 to 5%. A
square must therefore also stand out from the scatter of all other exposures. The table shows the share of good values that is
lost around the star of place `a073`:

| Distance from the star | August, 3 exposures | Without the scatter | January, 13 exposures | Without the scatter |
| --- | --- | --- | --- | --- |
| Up to 10″ | 4.2% | 8.5% | 0.1% | 27.9% |
| 10 to 20″ | 0 | 0.1% | 0 | 4.1% |
| 20 to 30″ | 0 | 0 | 0.002% | 0.7% |

**Where the values cost least.** Votes make the fit hard. A patch that a cosmic ray has hit may have two places that cost almost
the same, and a first form went back and forth between them: one exposure did not settle in 8 of the 100 places. Now every step goes
to the least of a model of the total cost, and it counts only if the values themselves cost less there. A patch for which its old
place is cheaper stays there. So no number can go in circles. The noise stays the same through all steps. Values that are far off pull
with a constant force, so they do not count as a bend of the cost. The 155 exposures of the four hardest places all settle, in 5 steps
in the mean and 40 at most.

## How it is scored

On a test field, one or three exposures of every filter make the sky, and the others check it. The best classical sky, picked
afterwards for each filter and brightness, is what the rule has to beat. It is the best of 8 coadds and 60 positive fits.
Those are fits of 5 to 2,560 steps, in ten lengths, made in three ways: on the cells of the rule, once more there in a second
pass, and on cells half as wide. And each of the 30 is made with two kinds of weights, because neither is always the better:

- **As the record has them.** Beside holes and edges some of these weights are negative. There, fits of more than about 500
  steps ran away: at bright sources the worst of them were wrong by 10¹⁸ times. The first run of this test had only these fits,
  so the lead at bright light that it showed was too large.
- **Never below zero**, as `Positive` in torchsky has them since version 0.7.0. The fits stay bounded, but on fine cells those
  of a first pass leave up to five times the squared error of the others above signal-to-noise 200.

Up to version 1 of the rule, the fits stopped at 320 steps (at 40 in the first campaign), and their cells were as wide as those
of the rule. Faint light does not notice. At bright stars both were handicaps: on the development field `f053`, from one
exposure of F090W, cells half as wide and 1,280 steps leave a third of the squared error at signal-to-noise 50 to 200, and
half of it at 10 to 50. **So the lead at bright pixels that the first campaign and version 1 claimed was too large.** The results
below are against the stronger skies.

Pixels are sorted by brightness in two ways:

- **By the light there is**, as all exposures together tell it. This asks how well a sky does at things of a given
  brightness. Even the best rule can lose here: where faint stars are rare, a spot is more often noise than a star, and what
  is right on average is too low at the stars.
- **By the light that the given exposures show** over one blur. It is all that a user can know, and the best rule wins
  everywhere.

An error that neighbouring pixels share is small in each of them and large in their sum. So the mean light over squares
of 1, 3, 10 and 30 widths of the blur is checked too, without the pixels where something bright is shown.

The star cluster NGC 288, which no training read, shows the difference at signal-to-noise 3 to 10. The squared error of the
rule is 1.7 times that of the best classical sky by the light there is, and 0.65 times (one exposure) or 0.46 times (three)
by the light that is shown.

## Results

In each of the 45 test fields, one or three exposures of every filter make the sky of a square, and the other exposures check
it. Eight fields of Euclid have too few exposures for three, and give two instead. A field has four squares, 20 arcsec wide
for JWST and Hubble, 40 for MegaCam and Euclid, and 500 for WISE. A case is one filter of one field in one class of
brightness, for one number of exposures. `../results/many_fields.json` holds the numbers behind the tables, and
`../results/many_fields_weights.json` says where the weights are.

![The final sky against the best classical one](../results/many_fields.png)

From one exposure per filter (left), the final sky (middle) comes close to the mean of all the others (right). The squares
show M 51 with Hubble and JWST, M 51 with MegaCam, a field of WISE in Cygnus, and one of Euclid in Fornax. The rule fills
holes of a filter from the other filters. Where no filter has data, as in the corner of the third square, it stays blank:

![One exposure per filter, the final sky, and all the other exposures](../results/many_fields_picture.jpg)

**Against the best classical sky.** The ratio is the squared error of the final sky over that of the best classical one:

| Exposures of | Fields | Filters | Less error in | Median ratio | By the light there is | Median ratio | Stated error within a factor of two |
| --- | --- | --- | --- | --- | --- | --- | --- |
| JWST and Hubble | 18 | 91 | 736 of 845 | 0.57 | 655 of 834 | 0.68 | 576 of 846 |
| MegaCam | 6 | 20 | 67 of 81 | 0.74 | 66 of 80 | 0.77 | 67 of 79 |
| WISE | 10 | 40 | 270 of 332 | 0.72 | 196 of 331 | 0.87 | 247 of 325 |
| Euclid | 11 | 41 | 258 of 284 | 0.44 | 185 of 271 | 0.76 | 213 of 293 |
| MegaCam on the cells of JWST | 5 | 15 | 12 of 24 | 1.01 | 9 of 24 | 1.11 | 17 of 23 |

By the light that the given exposures show, the median ratio is as follows. The brackets count the cases with less error than
the best classical sky:

| Exposures | Of | below 1 | 1 to 3 | 3 to 10 | 10 to 50 | 50 to 200 | above 200 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | JWST | 0.49 (61 of 66) | 0.37 (60 of 66) | 0.50 (67 of 69) | 0.53 (65 of 69) | 0.65 (49 of 61) | 0.77 (32 of 49) |
| 1 | Hubble | 0.88 (9 of 12) | 0.75 (10 of 12) | 0.63 (9 of 13) | 0.74 (12 of 12) | 0.84 (3 of 6) | 1.01 (2 of 4) |
| 1 | MegaCam | 0.14 (3 of 3) | 0.68 (3 of 4) | 0.62 (6 of 7) | 0.78 (10 of 12) | 0.66 (14 of 17) | 0.88 (12 of 15) |
| 1 | WISE | 0.59 (40 of 40) | 0.42 (40 of 40) | 0.59 (31 of 31) | 1.03 (11 of 24) | 1.28 (1 of 17) | 1.03 (4 of 8) |
| 1 | Euclid | 0.35 (39 of 41) | 0.29 (40 of 40) | 0.41 (39 of 41) | 0.68 (20 of 26) | 0.66 (5 of 6) |  |
| 1 | MegaCam on the cells of JWST |  | 2 of 2 | 2 of 2 | 0 of 2 | 1.00 (3 of 5) | 1.39 (1 of 4) |
| 3 | JWST | 0.57 (56 of 64) | 0.56 (59 of 65) | 0.51 (64 of 68) | 0.54 (71 of 73) | 0.73 (57 of 63) | 0.54 (43 of 55) |
| 3 | Hubble | 1.44 (1 of 3) | 1.23 (0 of 3) | 0.98 (2 of 3) | 0.80 (3 of 3) | 1.01 (1 of 3) | 2.10 (0 of 3) |
| 3 | MegaCam |  | 0 of 1 | 0 of 1 | 0.67 (5 of 5) | 0.63 (6 of 7) | 0.81 (8 of 9) |
| 3 | WISE | 0.75 (38 of 39) | 0.60 (38 of 39) | 0.63 (34 of 34) | 0.94 (17 of 25) | 1.08 (9 of 22) | 0.98 (7 of 13) |
| 2 or 3 | Euclid | 0.42 (29 of 32) | 0.36 (30 of 31) | 0.43 (30 of 32) | 0.72 (21 of 28) | 0.88 (4 of 6) | 1 of 1 |
| 3 | MegaCam on the cells of JWST |  |  |  | 1 of 1 | 1.12 (2 of 4) | 1.13 (1 of 4) |

- **JWST** has about half the squared error of the best classical sky up to signal-to-noise 50, and 0.65 to 0.73 times from 50
  to 200. Above 200 it has 0.77 times from one exposure, and 0.54 times from three.
- **Hubble** has 0.63 to 0.88 times from one exposure up to signal-to-noise 200. From three exposures nothing is gained, but
  only three filters can be checked there.
- **MegaCam** has 0.62 to 0.88 times, except in blank sky, where only three filters can be checked.
- **WISE** has 0.42 to 0.75 times up to signal-to-noise 10. Above, it has 0.94 to 1.28 times that of the best positive fit.
- **Euclid** has 0.29 to 0.43 times up to signal-to-noise 10, and 0.68 to 0.72 times from 10 to 50. Of the 13 cases that are
  brighter, 10 have less error. The rule never saw an exposure of Euclid, and the network of the stated errors saw 68 other
  places.
- **MegaCam on the much finer cells of JWST** gains nothing. The rule states squared errors about nine times too large there.
  A telescope on the ground needs a target of its own, with wider cells.

**What each step gives**, for the filters of JWST and Hubble. Without the last solve the brightest sources come out worse than
in a classical fit:

| Exposures | Sky | below 1 | 1 to 3 | 3 to 10 | 10 to 50 | 50 to 200 | above 200 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Rule, each filter alone | 0.64 | 0.55 | 0.76 | 0.77 | 1.21 | 3.08 |
| 1 | Rule, all filters | 0.51 | 0.38 | 0.55 | 0.62 | 1.07 | 2.69 |
| 1 | Final sky after one pass | 0.51 | 0.38 | 0.52 | 0.56 | 0.68 | 0.87 |
| 1 | Final sky after two | 0.51 | 0.38 | 0.52 | 0.55 | 0.67 | 0.77 |
| 3 | Rule, each filter alone | 0.61 | 0.68 | 0.70 | 0.69 | 1.07 | 3.65 |
| 3 | Rule, all filters | 0.58 | 0.56 | 0.53 | 0.64 | 0.93 | 3.10 |
| 3 | Final sky after one pass | 0.58 | 0.57 | 0.52 | 0.59 | 0.76 | 0.74 |
| 3 | Final sky after two | 0.58 | 0.57 | 0.52 | 0.55 | 0.74 | 0.59 |

**Kinds of sky**, for JWST and Hubble. The least is gained where stars crowd:

| Kind of sky | Fields | Less error in | Median ratio |
| --- | --- | --- | --- |
| blank | 3 | 150 of 158 | 0.36 |
| compact | 2 | 85 of 89 | 0.47 |
| cluster | 2 | 97 of 106 | 0.51 |
| stars | 2 | 85 of 96 | 0.57 |
| nebula | 4 | 156 of 181 | 0.71 |
| spiral | 3 | 110 of 135 | 0.75 |
| dwarf | 1 | 38 of 44 | 0.77 |
| centre | 1 | 15 of 36 | 1.07 |

**The other filters help.** This table divides the squared error of the rule with all filters by that of the rule with fewer.
With all of its own telescope, a filter gains little more from the other one:

| Exposures | Filter of | Over | below 1 | 1 to 3 | 3 to 10 | 10 to 50 | 50 to 200 | above 200 | All |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | JWST | the filter alone | 0.88 | 0.78 | 0.75 | 0.79 | 0.78 | 0.85 | 0.82 |
| 1 | JWST | JWST alone | 0.94 | 0.98 | 0.98 | 1.01 | 1.02 | 0.99 | 0.99 |
| 1 | Hubble | the filter alone | 0.95 | 0.79 | 0.76 | 0.96 | 0.53 | 0.68 | 0.84 |
| 1 | Hubble | Hubble alone | 0.98 | 0.96 | 1.02 | 0.91 | 0.68 | 0.66 | 0.95 |
| 1 | MegaCam | the filter alone |  |  | 0.92 | 0.75 | 0.90 | 0.91 | 0.84 |
| 1 | WISE | the filter alone | 0.91 | 0.74 | 0.80 | 0.74 | 0.81 | 0.66 | 0.81 |
| 1 | Euclid | the filter alone | 0.61 | 0.52 | 0.47 | 0.45 | 0.75 |  | 0.52 |
| 3 | JWST | the filter alone | 0.96 | 0.88 | 0.81 | 0.90 | 0.89 | 0.92 | 0.91 |
| 3 | JWST | JWST alone | 1.00 | 0.99 | 0.99 | 1.03 | 1.10 | 0.98 | 1.00 |
| 3 | Hubble | the filter alone | 1.15 | 1.02 | 0.93 | 0.95 | 0.88 | 0.87 | 0.95 |
| 3 | Hubble | Hubble alone | 1.15 | 1.01 | 1.00 | 0.97 | 1.00 | 1.08 | 1.04 |
| 3 | MegaCam | the filter alone |  |  |  | 0.78 | 0.93 | 0.91 | 0.91 |
| 3 | WISE | the filter alone | 0.88 | 0.79 | 0.70 | 0.83 | 0.77 | 0.76 | 0.81 |
| 2 or 3 | Euclid | the filter alone | 0.90 | 0.68 | 0.55 | 0.60 | 0.78 |  | 0.70 |

**The stated errors.** Stated variance over real squared error, by the light that is shown. The brackets count the cases that
are right within a factor of two:

| Exposures of | Sky | Exposures | below 1 | 1 to 3 | 3 to 10 | 10 to 50 | 50 to 200 | above 200 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JWST and Hubble | rule | 1 | 1.10 (44 of 78) | 1.29 (63 of 78) | 1.27 (65 of 82) | 0.93 (64 of 81) | 0.70 (46 of 71) | 0.47 (21 of 54) |
| JWST and Hubble | rule | 3 | 1.05 (46 of 64) | 1.15 (55 of 68) | 1.15 (59 of 71) | 1.11 (60 of 75) | 1.04 (53 of 69) | 0.61 (20 of 58) |
| JWST and Hubble | final sky | 1 | 1.08 (48 of 78) | 1.19 (67 of 78) | 1.13 (70 of 82) | 0.79 (63 of 81) | 0.42 (30 of 71) | 0.19 (13 of 54) |
| JWST and Hubble | final sky | 3 | 1.03 (45 of 64) | 1.09 (59 of 68) | 1.01 (61 of 71) | 0.83 (63 of 75) | 0.72 (41 of 69) | 0.33 (16 of 55) |
| MegaCam | rule | 1 | 0.15 (1 of 3) | 0.92 (3 of 4) | 0.93 (4 of 5) | 1.12 (10 of 12) | 1.28 (14 of 17) | 1.49 (9 of 15) |
| MegaCam | rule | 3 |  |  (0 of 1) |  (0 of 1) | 1.27 (4 of 5) | 1.72 (6 of 7) | 1.89 (5 of 9) |
| MegaCam | final sky | 1 | 0.86 (2 of 3) | 0.59 (4 of 4) | 0.75 (4 of 5) | 1.03 (11 of 12) | 1.00 (15 of 17) | 0.77 (13 of 15) |
| MegaCam | final sky | 3 |  |  (0 of 1) |  (0 of 1) | 1.20 (5 of 5) | 1.20 (6 of 7) | 0.86 (7 of 9) |
| WISE | rule | 1 | 1.69 (19 of 40) | 1.07 (29 of 39) | 1.01 (30 of 31) | 1.02 (20 of 24) | 0.86 (17 of 17) | 0.40 (3 of 8) |
| WISE | rule | 3 | 1.15 (28 of 38) | 1.00 (31 of 36) | 0.98 (31 of 33) | 1.13 (23 of 25) | 1.08 (22 of 22) | 0.28 (3 of 13) |
| WISE | final sky | 1 | 1.44 (22 of 40) | 0.96 (33 of 39) | 0.91 (28 of 31) | 0.79 (21 of 24) | 0.48 (6 of 17) | 0.43 (3 of 8) |
| WISE | final sky | 3 | 0.95 (26 of 37) | 0.86 (29 of 36) | 0.88 (32 of 33) | 0.98 (23 of 25) | 0.70 (19 of 22) | 0.46 (5 of 13) |
| Euclid | rule | 1 | 1.55 (18 of 40) | 1.28 (33 of 40) | 1.51 (29 of 41) | 0.66 (18 of 30) | 0.20 (1 of 6) |  |
| Euclid | rule | 2 or 3 | 1.33 (19 of 31) | 1.15 (23 of 32) | 1.21 (24 of 33) | 0.88 (23 of 31) | 0.60 (3 of 8) |  (0 of 1) |
| Euclid | final sky | 1 | 1.62 (21 of 40) | 1.23 (34 of 40) | 1.22 (32 of 41) | 0.71 (19 of 30) | 0.89 (3 of 6) |  |
| Euclid | final sky | 2 or 3 | 1.21 (23 of 31) | 1.12 (23 of 32) | 1.28 (26 of 33) | 0.86 (27 of 31) | 0.68 (5 of 8) |  (0 of 1) |
| MegaCam on the cells of JWST | rule | 1 |  |  (0 of 1) |  (0 of 2) |  (0 of 2) | 8.73 (0 of 5) | 7.61 (0 of 4) |
| MegaCam on the cells of JWST | rule | 3 |  |  |  |  (0 of 1) | 9.19 (0 of 4) | 9.69 (0 of 4) |
| MegaCam on the cells of JWST | final sky | 1 |  |  (0 of 1) |  (1 of 2) |  (2 of 2) | 0.90 (3 of 5) | 0.68 (3 of 4) |
| MegaCam on the cells of JWST | final sky | 3 |  |  |  |  (0 of 1) | 0.78 (4 of 4) | 0.62 (4 of 4) |

- The rule states the error of its own sky well up to signal-to-noise 200, but for Euclid only up to 10. Above, it states
  too little.
- The final sky states the right error in the median up to signal-to-noise 50. Brighter cells err more than stated, most of all
  above 200. The network learns the error of a usual place, and at bright light a few places are far worse than the others:
  stars that moved or changed between two exposures, and blurs that fit less well. The training fields show the same.

**A filter without an exposure is the weakest part.** The other filters tell what it should show. The table gives the root of
the squared error over the root of the squared light, in the median, by the light there is. The best constant times the
nearest filter is picked afterwards, so nobody can have it beforehand:

| Filter of | Better than a power law in | Better than the best constant in | Rule | Power law | Best constant | Stated variance over real, rule |
| --- | --- | --- | --- | --- | --- | --- |
| JWST | 345 of 633 | 176 of 633 | 0.45 | 0.49 | 0.38 | 2.0 |
| Hubble | 45 of 63 | 24 of 63 | 0.59 | 1.17 | 0.52 | 1.2 |
| MegaCam | 32 of 64 | 5 of 64 | 0.20 | 0.21 | 0.07 | 2.1 |
| MegaCam on the cells of JWST | 21 of 24 | 10 of 24 | 0.33 | 0.65 | 0.15 | 1.0 |
| WISE | 102 of 260 | 45 of 260 | 0.58 | 0.55 | 0.37 | 3.1 |
| Euclid | 56 of 197 | 15 of 197 | 0.53 | 0.36 | 0.32 | 1.7 |

- For JWST and Hubble the rule is better than a power law through the two nearest filters. For WISE and Euclid it is worse.
- Most of its error is one of the mean colour. On the development fields, the better of the rule and the power law in every
  class of brightness has 0.6 to 0.9 times the error of the rule at bright light.
- The variance that it states there is one to three times the real squared error in the median.

For JWST, by class of brightness:

| Exposures of the others | Told by | 1 to 3 | 3 to 10 | 10 to 50 | 50 to 200 | above 200 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Rule | 0.57 | 0.43 | 0.41 | 0.44 | 0.67 |
| 1 | Power law | 0.63 | 0.49 | 0.48 | 0.47 | 0.59 |
| 1 | Best constant | 0.49 | 0.38 | 0.34 | 0.37 | 0.40 |
| 3 | Rule | 0.41 | 0.44 | 0.39 | 0.40 | 0.62 |
| 3 | Power law | 0.49 | 0.49 | 0.40 | 0.42 | 0.52 |
| 3 | Best constant | 0.28 | 0.41 | 0.34 | 0.32 | 0.39 |

**A filter and a telescope that no training has seen.** The filter is F658N of ACS, in the star cluster NGC 6397:

| Filter | Field | Less error in | Median ratio | Stated within two | Other filters of the field | Median ratio |
| --- | --- | --- | --- | --- | --- | --- |
| ACS F658N | f182 | 3 of 6 | 0.98 | 3 of 6 | 32 of 40 | 0.81 |

The telescope is Euclid. The rule is told the wavelengths, the blurs and the noise of its filters, and nothing else about it. The
network of the stated errors is not told which telescope it looks at, but some of its examples are from Euclid.
WISE stands beside it, for the four filters of a telescope that the training knew:

| Filter | Less error in | Median ratio | Stated within two |
| --- | --- | --- | --- |
| Euclid H | 61 of 67 | 0.39 | 56 of 73 |
| Euclid J | 61 of 67 | 0.41 | 58 of 71 |
| Euclid VIS | 81 of 89 | 0.60 | 63 of 87 |
| Euclid Y | 55 of 61 | 0.33 | 36 of 62 |
| WISE W1 | 76 of 113 | 0.91 | 97 of 113 |
| WISE W2 | 83 of 103 | 0.62 | 76 of 103 |
| WISE W3 | 65 of 69 | 0.57 | 48 of 67 |
| WISE W4 | 46 of 47 | 0.36 | 26 of 42 |

**Noise that stays on the detector.** The fields of JWST and Hubble were tested twice: as they came, and after `pattern.py
clean`. The table divides the squared errors of the two final skies. In the median nothing changes, because the pattern holds
only 0.03 to 0.09 of the variance in most of these filters:

| Filters of | Less error in | Median ratio | Middle two thirds |
| --- | --- | --- | --- |
| JWST, above 2.4 micron | 260 of 423 | 0.998 | 0.972 to 1.017 |
| JWST, below | 195 of 348 | 1.000 | 0.993 to 1.005 |
| Hubble | 43 of 77 | 0.999 | 0.971 to 1.013 |

**The mean light over squares.** Squared error of the final sky over that of the best classical one, for the mean over squares
of so many widths of the blur, without pixels where something bright is shown:

| Exposures of | Exposures | 1 blur | 3 blurs | 10 blurs | 30 blurs |
| --- | --- | --- | --- | --- | --- |
| JWST and Hubble | 1 | 0.41 (76 of 82) | 0.40 (71 of 79) | 0.71 (56 of 78) | 0.89 (37 of 65) |
| JWST and Hubble | 3 | 0.47 (66 of 70) | 0.49 (61 of 69) | 0.79 (41 of 64) | 0.94 (28 of 47) |
| MegaCam | 1 | 0.38 (8 of 9) | 0.41 (8 of 8) | 0.67 (3 of 3) |  |
| WISE | 1 | 0.37 (40 of 40) | 0.38 (38 of 40) | 0.61 (33 of 40) |  |
| WISE | 3 | 0.47 (38 of 40) | 0.53 (36 of 40) | 0.73 (30 of 40) |  |
| Euclid | 1 | 0.30 (40 of 41) | 0.27 (40 of 41) | 0.44 (39 of 40) | 0.63 (29 of 36) |
| Euclid | 2 or 3 | 0.31 (31 of 32) | 0.30 (31 of 32) | 0.63 (31 of 33) | 1.38 (10 of 31) |

**Cells.** The test uses cells of 0.3 times the blur of the sharpest filter. On the development fields the final sky was also
made on cells 0.66 times as wide. On two fields of WISE this takes 3 to 30% off the squared error above signal-to-noise 50,
and changes nothing below. In the star field `f053` it takes 30% off F090W, the sharpest filter, above signal-to-noise 50 from
three exposures, but adds 12 to 24% to F444W from one. So there is no general gain.

**Which torchsky.** All learned skies were made with the code and the networks of
[a pull request that is not released](<https://github.com/sfabbro/torchsky/pull/38>). The classical skies were made before that,
from the same exposures: what these leave by themselves agrees to one part in ten million.

**The networks of 0.7.0.** With them the same test gave less error than the best classical sky in 1,314 of the 1,542 cases, where
it is 1,331 now. The new ones were chosen on the development fields, [see above](#from-the-rule-to-the-final-sky),
and not with the test.

**Euclid three times.** After the first test, the map of GOODS-South showed that cosmic rays had been left in Euclid's
exposures: the pixels beside the marked ones in the visible camera, and short tracks that nobody marks in the infrared one. So
the eleven fields were prepared again, as `prepare.py` does it now, and both kinds of skies were made again there, with the
same weights. Later it turned out that half of the infrared detectors see the blur upside down. Three fields have exposures of
such detectors, and were made once more: 253 instead of 255 of the 284 cases had less error, with the networks of 0.7.0. Only the
last result is given here. The best classical sky of Euclid is picked from 8 coadds and 30 positive fits, and that of the others from 8 and 60: the
shorter list has the same best sky in the median, and one 2% worse above signal-to-noise 200.

**What still fails:**

- Faint light among very bright stars. In the Galactic centre (`f081`), cells that show less than three times the noise have
  1.3 to 1.4 times the squared error of the best coadd in the median, and up to 2.4 times.
- Bright stars of WISE, where the final sky is no better than the best positive fit.
- Filters without an exposure, see above.
- Wide squares of Euclid from two or three exposures. Over 30 blurs, the best coadd is better in 22 of 31 cases, and
  the squared error of the final sky is 1.5 times as large in the median.

## A map larger than a field, on two dates

Euclid saw GOODS-South in August 2024 and again in January 2025. `patch.py` made one map of 20 by 20 arcminutes from 100 fields
of the first date, with four exposures per filter and the networks of torchsky 0.7.0. `dates.py` then asked the later visits, up
to sixteen exposures per filter, what of it is true. `../results/two_dates.json` holds the numbers.

**Are the sources real?** A source counts as confirmed if the later date shows it with more than four standard deviations, in
the visible camera or in all filters together. That is so for 8% of places taken at random. This many confirmed sources are in a
list of which one in twenty is not:

| Found in | VIS | Y | J | H |
| --- | --- | --- | --- | --- |
| The exposures of the filter, by a matched filter | 84,124 | 32,259 | 39,648 | 38,654 |
| The final sky | 83,303 | 76,331 | 74,506 | 70,988 |

In the infrared the final sky shows about twice as many, because it knows from the sharper filter where to look. The matched
filter finds 87,742 if it adds up all four filters with the colour of a usual faint galaxy.

**Do the stated errors of fluxes hold?** `Record.measure` gives the light of every source on each date beyond the sky that both
have in common. The table shows how widely the difference of the two dates scatters, over its stated error. One is right:

| Signal-to-noise on the first date | Fluxes | The blur of | VIS | Y | J | H |
| --- | --- | --- | --- | --- | --- | --- |
| 1 to 3 | 73,257 | the table | 1.12 | 1.03 | 1.03 | 1.04 |
| 1 to 3 | 73,257 | the table, with its error | 1.08 | 1.02 | 1.01 | 1.02 |
| 3 to 10 | 107,208 | the table | 1.03 | 1.04 | 1.05 | 1.09 |
| 3 to 10 | 107,208 | the table, with its error | 1.02 | 1.02 | 1.03 | 1.06 |
| 10 to 30 | 51,952 | the table | 1.06 | 1.06 | 1.08 | 1.10 |
| 10 to 30 | 51,952 | the table, with its error | 1.05 | 1.03 | 1.05 | 1.05 |
| 30 to 100 | 18,094 | the table | 1.31 | 1.15 | 1.18 | 1.16 |
| 30 to 100 | 18,094 | the table, with its error | 1.22 | 0.96 | 1.01 | 0.97 |
| 100 to 300 | 3,167 | the table | 3.47 | 2.52 | 2.08 | 1.38 |
| 100 to 300 | 3,167 | the table, with its error | 2.13 | 1.32 | 1.14 | 0.81 |

Noise alone explains the fluxes up to signal-to-noise 30. The error of brighter sources grows with their light, because the
table of the blur is a little wrong. With [the error of the blur](#the-error-of-a-blur) the infrared filters hold up to 100
and nearly so above. In the visible camera some of what is left is true, as the next question shows.

**What changed?** The two dates differ in 2,433 places by more than the noise and a wrong blur explain. In many of them something
is left of a bright star or of the middle of a galaxy. So `dates.py` picks the clear ones: the visible camera shows them with
seven standard deviations or more, both halves of the exposures agree, and nothing of that kind is near. These are 101 places.

In 62 of them a bright source became fainter or brighter by about a tenth, or it moved. 16 are active nuclei that Chandra sees, one
of them a quasar at redshift 2.56 that lost 17 ± 1.4% of its light. 32 others are stars in Gaia DR4, and 14 have no match. A
star that moves by a few hundredths of a pixel in half a year looks like this too, as `motions.py` shows.

In the other 39 something appeared or went, and 18 of them became brighter. Measured anew, [38 of them are
there](#how-sources-moved-and-changed-between-the-dates).

- Nine lie within 0.52 arcsec of an active nucleus in the [catalogue of Chandra's seven million
  seconds](https://arxiv.org/abs/1611.03501). By chance it would be 0.24.
- 22 lie away from the middle of a galaxy or are new, as supernovae are. The other eight are at the middle of a source.
- `dates.py curves` measures them on every visit. All 39 are there in each of the three groups of January, which took place within
  12 hours. Two became brighter in that time, by 4.5 standard deviations each. Of 417 sources that did not change, none
  shows more than 3.1.

**JWST saw two of the supernovae.** Public images of NIRCam from other dates show a new point of light at changes 2 and 27.
There was none in 2022 and 2023. At change 27 it is within 0.03 arcsec of Euclid's place. This is its light on five dates, in
nJy:

| Filter | 30 September 2025 | 17 October | 18 November | 8 December | 31 December |
| --- | --- | --- | --- | --- | --- |
| F150W | 21.4 ± 0.6 | 14.0 ± 1.6 | 10.1 ± 0.8 | 10.1 ± 1.6 | 8.9 ± 0.8 |
| F200W | | 29.6 ± 0.7 | 25.4 ± 0.9 | 21.6 ± 1.6 | 21.1 ± 0.8 |
| F277W | | | | 21.1 ± 1.7 | 16.8 ± 1.0 |
| F356W | 51.9 ± 1.8 | | | 23.5 ± 2.0 | 21.1 ± 1.1 |

Euclid had seen it on 30 January 2025 with 61 ± 5 nJy, and with 94 ± 6 nJy ten hours later. It is one of the two that became
brighter within hours. The images are of programs 1180, 4549, 5324, 7336 and 8060.

## How sources moved and changed between the dates

`motions.py` measures every source of the same patch on both dates. It starts from the exposures as Euclid's archive has them, and
uses only public functions of torchsky, as they are after 0.7.0. For each of the 100 places it makes one sky from both dates, finds the pointing, the
gain and the false light of every exposure about it, and makes the sky anew. Then `Record.motion` gives the shift and the change of
light of every source on each date, and `Record.change` finds what is left. The dates are 181 days apart. A place has 20 to 45
exposures and takes about seven minutes on eight cores. `../results/motions.json` holds the lists.

One blur serves both dates. It comes from the stars in the January exposures of one place.

**Do galaxies stand still?** They should, so what they show is the error of the method. These are the sources away from bright stars
that are neither points nor in Gaia's list. The scatter is that of the shifts and changes over their stated errors, and one is right:

| Signal-to-noise | Sources with an answer | Galaxies | Median shift east, north | Median error | Scatter of the shift east, north | Scatter of the change of light |
| --- | --- | --- | --- | --- | --- | --- |
| 10 to 20 | 79% of 56,872 | 39,920 | 1.5, 0.6 mas | 29.2 mas | 0.91, 0.91 | 0.99 |
| 20 to 50 | 95% of 31,230 | 26,459 | 1.2, 0.8 mas | 14.9 mas | 0.92, 0.91 | 0.98 |
| 50 to 100 | 99% of 9,959 | 8,186 | 0.1, 0.5 mas | 7.2 mas | 0.97, 0.92 | 0.97 |
| above 100 | 97% of 4,104 | 3,525 | −1.7, 0.0 mas | 3.7 mas | 1.24, 1.00 | 0.98 |

A source has no answer if its shift, or the error of it, is as large as the blur, or if a border cuts it.

The stated errors hold, but for shifts to the east above a signal-to-noise of 100. There something moves the light by 2 to 3 mas, a
fortieth of a pixel. Faint galaxies seem to go to the east, and bright ones to the west. The telescope was turned by half a circle
between the dates, and the rows of its detectors run 66° from north to east, about as these shifts do. So this may be charge that
stays behind when a row is read out. Nothing here tests that.

**Do stars move as Gaia says?** Gaia DR4 gives the motion and the parallax of each star, so it says how far a star goes between the
two dates:

| Star of magnitude G | Stars | Scatter of what Gaia says, east, north | Scatter of the difference | Over the stated error |
| --- | --- | --- | --- | --- |
| below 18, saturated | 43 | 3.2, 3.4 mas | 7.8, 5.2 mas | 3.5, 2.5 |
| 18 to 19 | 39 | 3.5, 3.3 mas | 2.2, 1.3 mas | 1.4, 0.8 |
| 19 to 20 | 65 | 4.0, 3.1 mas | 2.7, 2.4 mas | 1.9, 1.6 |
| above 20 | 106 | 3.9, 3.2 mas | 3.2, 2.0 mas | 2.1, 1.3 |

From G = 18 on they do, to 1.3 to 3.2 mas on each axis. The stated errors of the stars are too small, by 1.4 to 2.1 times to the
east and up to 1.6 times to the north. Stars that saturate have no trustworthy shift.

**What moved, and what changed?** A source counts here if chance alone does this to one in 1.7 million, and if no bright star is
beside it:

| | Sources | Moved | Changed the light within the blur |
| --- | --- | --- | --- |
| Stars in Gaia DR4 | 210 | 46 | 6 |
| Galaxies in Gaia's list | 40 | 0 | 0 |
| Other points | 3,320 | 43 | 25 |
| Other galaxies | 78,050 | 17 | 30 |

- 43 faint points moved for which Gaia gives no motion. They have AB magnitudes of 20.9 to 25.2, and went 8 to 33 mas. Two
  of them are 2.2 arcsec apart, at RA 52.9846 and Dec −27.7538, and move together, as a wide pair of stars does.
- 24 of the 61 sources that changed lie within 0.6 arcsec of a source that Chandra saw. The clearest is the quasar at RA 53.11255 and
  Dec −27.68482, which lost 35 ± 1% of its light within the blur.
- A supernova moves the light of a faint host, or changes it. So many galaxies in the table may be places where one came or went.

A search of the whole patch, where no source is known, needs six standard deviations: noise alone makes about two such changes in
a ninth of a square degree, and hundreds of five. At 13 places something came, and at 8 something went. 3 more were seen by one
exposure only, which may be a cosmic ray. 29 other changes lie beside a source that is too faint for a shift, or on one.
839 are rings around bright sources, with less light than the change of the blur moves. The report counts these and does not
list them.

**What about the 39 changes of the first map?** 38 of them are there again. The other one, at RA 53.10498 and Dec −27.96294, was −139 ± 12
nJy, and measured anew it is −2 ± 16 nJy. It lies 39 arcsec from a star of G = 10.6. The first map took pointings and blur from the
archive, and this one measures both.

**The blur changed between the dates.** All sources of a place seem to change their light within the blur by the same share, from
−2.1% to 1.5%, while their whole light stays. This share rises by 0.375 ± 0.004% per arcmin to the east. In January
2.5% of the light within 0.2 arcsec of a point lies in a ring at 0.3 to 0.4 arcsec, as a small change of focus does. The report
takes the mean of each place out.

**Beside a bright star** its spikes and ghosts turn with the telescope, and look like changes. The 4,123 sources there count apart:
218 of them seem to have moved and 140 to have changed, and 253 changes lie away from a source.

## What it does not do

| Limit | What happens |
| --- | --- |
| The noise is taken as white | JWST's readout drifts (see below), so the error of faint light over wide squares is larger than the cells say |
| Noise that stays on the detector | What exposures of one place share cannot be told from light. `whiten` needs exposures that look at different places |
| Backgrounds come first | Each exposure is brought to the background of the others before anything is gathered. After that they still differ by 0.1 to 0.3 of the noise over one blur |
| Light from beyond the data | The glow of a very bright star just outside the exposures of a filter is mostly missed. With MegaCam's r in `f002` the squared error is half that of an empty sky, and 4 to 7 times that of a power law through the other filters |
| Bright nebulae with holes in the data | The formula for cells that are covered only in part takes too much there. With one exposure of the nebula NGC 3132 (`f127`), places without data come out too faint in three filters, with 2 to 6 times the squared error that they had before the formula |
| Stars without their core | If the only exposure of a filter has no data at the core of a star, the star comes out too faint |
| The sharpest filter, from one exposure | In the star field `f053`, a positive fit of 1,280 steps on cells half as wide has 0.57 to 0.68 times the squared error of the final sky in F090W, above signal-to-noise 10 |
| One sky for all dates | A star that moves or changes between the exposures is smeared. `Record.change` shows what one date has beyond the common sky |
| `Sky.variance` is the error of one cell | Neighbouring cells share a part of theirs. `Sky.sum` gives the error of a sum |
| What all blurs of a camera get wrong alike | [The error of a blur](#the-error-of-a-blur) is measured from the differences between dates. An error that all dates share is not in it, and shifts all fluxes of stars by the same share |
| The checks are not quite blind | The place, the background and the stripes of every exposure were found with all exposures of its field, also with those that check |

## What limits it now

`limits.py` holds three squared errors against each other, on one square of 12 arcseconds:

- of the final sky from the real exposures;
- of the final sky from invented ones. The final sky of all exposures is then the truth, so the blur, the pointing and the
  law of the noise are perfect;
- of a fit that is told there is one point, and has nothing free but its flux and its place. No fit can have less (the
  Cramér-Rao bound).

In units of the noise over one blur, by the light that is shown:

| Field and filter | Exposures | Below 1 | 1 to 3 | 3 to 10 | 10 to 50 | 50 to 200 |
| --- | --- | --- | --- | --- | --- | --- |
| `f053`, F090W | 1 | 0.25 / 0.16 / 0.00 | 0.53 / 0.43 / 0.01 | 1.57 / 1.33 / 0.12 | 8.34 / 6.00 / 0.91 | 95 / 62 / 5.96 |
| `f053`, F200W | 1 | 0.38 / 0.27 / 0.00 | 0.74 / 0.56 / 0.02 | 1.56 / 1.37 / 0.13 | 3.73 / 3.55 / 0.68 | 24 / 21 / 4.63 |
| `f053`, F444W | 1 | 0.48 / 0.23 / 0.00 | 0.48 / 0.41 / 0.01 | 0.98 / 0.87 / 0.11 | 2.38 / 2.43 / 0.45 | 5.69 / 6.55 / 2.84 |
| `f053`, F090W | 3 | 0.28 / 0.09 / 0.00 | 0.54 / 0.40 / 0.01 | 1.22 / 1.08 / 0.10 | 3.09 / 2.44 / 0.68 | 16 / 14 / 3.93 |
| `f053`, F200W | 3 | 0.45 / 0.39 / 0.00 | 0.95 / 0.64 / 0.01 | 1.63 / 1.43 / 0.12 | 2.90 / 3.06 / 0.54 | 8.40 / 7.76 / 3.20 |
| `f053`, F444W | 3 |  | 0.95 / 0.68 / 0.01 | 1.02 / 1.08 / 0.10 | 2.26 / 2.29 / 0.37 | 4.34 / 5.40 / 2.03 |
| `f174`, F115W | 1 | 0.04 / 0.00 / 0.00 | 0.05 / 0.04 / 0.01 | 1.70 / 1.53 / 0.12 |  |  |
| `f174`, F277W | 1 | 0.14 / 0.03 / 0.00 | 0.16 / 0.08 / 0.01 | 1.27 / 0.97 / 0.12 |  |  |
| `f174`, F444W | 1 | 0.07 / -0.01 / 0.00 | 0.12 / 0.00 / 0.01 | 2.38 / 0.90 / 0.11 |  |  |
| `f174`, F115W | 3 | 0.06 / 0.03 / 0.00 | -0.01 / 0.03 / 0.01 | 0.80 / 0.73 / 0.11 | 2.54 / 4.51 / 0.66 |  |
| `f174`, F277W | 3 | 0.31 / 0.03 / 0.00 | 0.12 / 0.15 / 0.01 | 0.45 / 0.08 / 0.10 |  |  |
| `f174`, F444W | 3 | 0.00 / 0.03 / 0.00 | 0.17 / -0.01 / 0.01 | 0.32 / 0.41 / 0.10 |  |  |

- **Above signal-to-noise 3 the noise and the method set the limit, not the model of the instrument.** `f053` is a dwarf
  galaxy full of stars. There the real exposures leave 0.8 to 1.3 times the squared error of perfect ones, except in F090W (up
  to 1.5 times). `f174` is a deep field with few stars, so its numbers are less sure.
- Where little light is shown, the real exposures leave up to 0.3 units more. The drift of the readout and the backgrounds
  are not in the model.
- The fit of a point has 2 to 10 times less error above signal-to-noise 10. But it is told what the sky does not know, and it
  needs a perfect blur.

**Would a catalogue do better at stars?** `points.py` puts the fit of one point in the place of every star that stands alone
in the final sky of three exposures. The other exposures check both, on the four squares of a field, twice each. The table
sums the squared error over the pixels of one star, in units of the noise over one blur. It gives the mean, and in brackets
the median:

| Field and filter | Height of the star | A point explains the exposures | Stars | Final sky | One point each |
| --- | --- | --- | --- | --- | --- |
| `f174`, F115W | 50 to 200 | yes | 9 | 34 (17) | 20 (-6) |
| `f174`, F200W | 50 to 200 | yes | 7 | 67 (55) | 67 (85) |
| `f174`, F444W | 50 to 200 | yes | 17 | 160 (130) | 78 (78) |
| `f174`, F200W | above 200 | yes | 17 | 320 (200) | 350 (320) |
| `f174`, F115W | above 200 | no | 24 | 1,000 (510) | 3,200 (1,600) |
| `f174`, F200W | above 200 | no | 23 | 5,300 (950) | 57,000 (10,000) |
| `f053`, F090W | above 200 | no | 52 | 1,800 (400) | 2,500 (1,600) |
| `f053`, F200W | above 200 | no | 16 | 690 (320) | 18,000 (8,100) |
| `f053`, F444W | above 200 | no | 4 | 12,000 (14,000) | 69,000 (68,000) |

- Where a point explains the exposures, its fit has 0.5 to 1.1 times the squared error of the final sky.
- Above signal-to-noise 200 it does not explain them for 119 of 145 stars. The median fit leaves 3 to 6% of the height of
  such a star, because the tables of the blur are not exact enough. The final sky leaves 1 to 3%, since its cells take up
  what the blur misses. So a catalogue of points would need the blur of every exposure first.
- 13 sources above 200 are not counted. A point leaves more than a fifth of their height, so they are wide or double.

## What did not work

**Taking the drift of JWST's readout out of the exposures.** The level of a detector drifts while it is read. Between 0.75
and 25 cycles per row the power of this noise is one over the frequency. In F115W, the mean over squares of 64 pixels has 29
times the variance that white noise would give it. I tried to take the drift out twice, as what is most likely if the sky
is known:

- *About the sky of all exposures, before the training.* That sky has a part of the drift of each exposure. Afterwards two
  halves of the exposures differ by less than white noise allows, 0.76 of its variance for the same squares. A rule trained
  or tested on them would look better than it is.
- *About the sky of the given exposures, between two passes.* In F115W and F200W of the blank field `f174` this takes 2 to
  42% off the squared error of pixels that show less than three times the noise. But it takes faint wide light for drift. In
  the three short-wave filters of `f053`, which is full of such light, the squared error over squares of ten blurs grows
  five to seven times. In the long-wave filters of `f174` the drift is a quarter as strong, and nothing is gained.

Drift and sky have to be solved for together, with a prior for errors that neighbours share. This is not done here.

**Other things that were tried, on the training fields kept aside:**

- *More training.* Three more trainings went on from `rule32t`. The table divides their squared error by its own: medians
  over the brightnesses and filters of 11 development fields, for one exposure and for three. Each gains over wide squares
  and loses in single pixels. The mean of the weights of two trainings does better than either, but not better than
  `rule32t`. So a network of this size has learned what it can hold.

  | What was new | Steps | JWST | Hubble | MegaCam | WISE | JWST, squares of 30 blurs |
  | --- | --- | --- | --- | --- | --- | --- |
  | The error of wide squares counts; seven to nine levels | 8,087 | 1.01, 1.01 | 1.04, 1.01 | 1.04, 1.04 | 1.03, 1.01 | 0.94 |
  | After that: skies said to be up to 100 times brighter or fainter, filters with up to 10 times more noise, exposures that end at a line | 9,458 | 1.03, 1.04 | 1.03, 1.00 | 1.04, 1.02 | 1.01, 1.00 | 0.98 |
  | From the mean of this and `rule32t`: few such changes | 8,000 | 1.03, 1.03 | 1.01, 0.99 | 1.02, 1.01 | 1.03, 0.99 | 0.95 |

- *A wider network that learns Euclid too.* It has 64 numbers per cell instead of 32, so 152,713 weights. It began as a wide
  form of `rule32t` and went on for 11,647 steps, with the 68 places of Euclid beside all other fields. The table divides the
  squared error of its sky by that of `rule32t`: the median over the filters and brightnesses of 12 development fields and of
  ten places of Euclid that neither has read.

  | Exposures | JWST | Hubble | MegaCam | WISE | Euclid |
  | --- | --- | --- | --- | --- | --- |
  | 1 | 1.02 | 0.98 | 0.91 | 1.03 | 0.95 |
  | 2 or 3 | 1.05 | 0.98 | 1.00 | 1.03 | 0.97 |

  It gains on the telescope that is new to it, and loses on the others, for 2.5 times the work. So torchsky keeps `rule32t`.
- *Better blurs.* Hubble's ACS has public tables of its own for two filters after May 2009, and the stars of that time fit them
  better. For JWST's filters without a table, a mix of both neighbours, each stretched to the wavelength, fits the stars better
  in five of six. On 18 fields outside of the test, both together change the squared error by less than 1% up to signal-to-noise
  50. Above, ACS has 0.94 to 1.00 times as much in the median. So wrong tables are not why the rule gains nothing from three
  exposures of Hubble.
- *A small network for filters without an exposure* (`hidden.py`). It weighs the answer of the rule and a power law through two
  other filters. On the development fields it gains nothing.
- *A learned number for how much weight the data of a cell lose if they cover it only in part*, one for each filter. After 900
  steps with all other weights fixed it does as well as the plain formula, and no better. Beyond the cut edges of exposures
  of `f174` and `f053` it has 1.00 ± 0.05 times the squared error.
- *Freedom cell by cell.* If every cell may change by 25% of its light, JWST's squared error falls about as much as with stars
  that change as a whole. That of Hubble's infrared filters falls by half as much above signal-to-noise 10.
- *The sharp image made a second time*, about the sky of the last solve. It takes 2 to 7% off Hubble's infrared filters. On
  `f174` it adds 3 to 5% to JWST's at signal-to-noise 50 to 200, and up to 15% above.
- *The scatter of the given exposures as a sign of a larger error.* Where the blur or the pointing is a little wrong, they
  should scatter more about the sky than their noise allows. But on `f174` and `f053` the real error over the stated one is
  the same where they scatter most and where they scatter least.
- *Stated errors that are also right for the brightest cells.* Above signal-to-noise 50 the squared error of JWST and Hubble
  is 1.2 to 5 times what `Sure` states. In the law that teaches it, every place has a factor of its own. So it states the
  error of a usual place, and a few places are far worse. The table counts the cases that are right within a factor of two:
  one filter of one field at one brightness is a case.

  | Network | 12 development fields | Training fields kept aside, above signal-to-noise 50 |
  | --- | --- | --- |
  | As it is | 195 of 325 | 95 of 154 |
  | Taught with a class of its own above signal-to-noise 1,000 | 202 of 325 | 87 of 154 |
  | The same, twice as wide and with 8,000 steps | 196 of 325 | 91 of 154 |

  If the geometric mean of all places is stated instead, 179 of 331 cases are right where it was 187, and 195 half way there.
- *Given exposures kept back, as a check of their own sky.* Of three given exposures, skies made from one can be checked by
  the other two. What this says of the stated error is then carried over to the final sky, by the same light or the same
  signal-to-noise. On `f174` and `f053` the stated variance scatters less about the real squared error afterwards, by a
  factor of 2.1 instead of 3.4. But one number for both fields does as well there. Tried on the examples of `Sure`, it
  brings 32 of 47 cases of JWST's development fields within a factor of two instead of 22. On training fields kept aside it
  does harm: 35 of 89 instead of 47. So three exposures are too few for this.
- *Light beyond the edge of a filter.* Where one filter covers a part of a wide square and another all of it, the first should
  tell the colour of the rest. On `f174` and `f053` it does not help: beyond its edge, the squared error of JWST's filters is
  the same on average as if the filter had no exposure at all. In a strip of SMACS 0723 that holds one elliptical galaxy and
  one star it is 1.3 to 2.7 times as large above signal-to-noise 1. Six changes to the formulas did not pay. Colours from the
  cells that both filters cover, a colour that drifts back to the usual one, and each cell without data treated as part of a
  hidden filter were three of them.
- *A last network that looks at neighbours.* `Sure` sees one cell at a time. A small convolutional network after it (37,000
  weights) sees the cells around, on maps with about three cells to the blur: the final sky, those of the rule and of the
  last solve, their errors, the coverage, what the data still say, and the sharp image. It changes the sharp image, and the
  blur of the filter then acts on the change. It learned for eight minutes on 132 squares of six training fields. On `f053`
  and `f174` it has 0.89 to 0.99 times the squared error of the final sky above signal-to-noise 10 in JWST's short-wave
  filters, 1.00 to 1.02 times in the long-wave ones, and 1.1 to 1.5 times below signal-to-noise 1 in the short-wave ones. On
  the six fields that it learned from, the median is 0.96 above signal-to-noise 10. So the cells around hold little that the
  final sky has not used.
- *The maps moved by a part of a cell, or all levels read from four sides.* The first gains nothing. The second takes another
  0.3% off, for four times the time.

## Run it

From a torchsky checkout next to this repository. `CADC_USERNAME` and `CADC_PASSWORD` hold the account.

```sh
cd ../torchsky
many=../torchsky-harness/campaigns/sky_record/many_fields
pixi run -e test -- pytest -q $many
submit="pixi run -e test -- python $many/submit.py --torchsky ."
arc=/arc/projects/astroai/torchsky/onesky/many_fields

# the fields
for set in nircam hubble megacam wise euclid euclid_train goods_deep; do $submit fields $many/$set.json; done
$submit --sessions 3 prepare nircam                                             # one hour
$submit --name torchsky-add --cores 16 --ram 96 add -- hubble nircam both       # one to two hours
$submit --name torchsky-ground --cores 16 --ram 96 ground -- megacam both three
$submit --sessions 3 prepare -- wise --bands 8 --size 1800
for set in euclid euclid_train goods_deep; do $submit --sessions 1 prepare -- $set --bands 8 --size 144; done

# six sessions that do what they find in the folder jobs, and stop after an hour without work
$submit --name torchsky-rule --sessions 6 --cores 8 --flexible jobs jobs 60
later="$submit later -- jobs"
for k in 0 1 2 3 4 5; do
  $later train three,wise rule-$k --hours 2 --all 240 --least 20 --most 28 --cells 491520 --team TEAM --member $k
done
$later noise three,wise rule-0                                                  # the noise about the learned sky
all=three_quiet,three,wise,euclid_train,goods_deep                              # a field comes from the first set that has it
dev=f128,f002,f174,f053,f127,f033,f128g,f002g,f174g,f053g,w04,w07
for k in 0 1 2 3 4 5; do $later sure $all rule-0 part$k --member $k --of 6 --draws 350 --dev $dev; done
$later learn three,wise rule-0                                                  # when all of these are done
for k in 0 1 2 3 4 5; do $later sure $all rule-0 share$k --member $k --of 6 --draws 264 --seed 4$k --dev $dev; done
$later squares three,wise rule-0                                                # the second time they wrote what this reads
$later blur three,wise rule-0                                                   # the error of the blurs
$later reads three rule-0 f174 --names f174                                     # do the errors of sums hold?
$later reads wise rule-0 w04 --names w04
$later score both rule-0 f009 --names f009                                      # and every other test field
$later score euclid rule-0 e03 --names e03 --given 1 2
$later clean both both_quiet f009 --names f009                                  # takes out what stays on the detector
$later score both_quiet rule-0 quiet_f009 --names f009 --before $arc/both/prepared  # and scores with it and without it
$later picture both rule-0 some f148:F115W,F200W,F444W:12

# 20 by 20 arcminutes of GOODS-South from one visit of Euclid
pixi run -e test -- python $many/patch.py fields goods.json 53.12 -27.80 10 2964
for k in 0 1 2 3; do $later prepare goods --size 144 --bands 8; done            # goods.json belongs next to nircam.json there
for k in 0 1 2 3; do $later patch goods rule-0; done
$later map goods rule-0 Euclid_VIS,Euclid_Y,Euclid_H --blurs 0.21 0.39 0.50 --white 0.4 0.8 1.0

# the same place half a year later, and what changed
pixi run -e test -- python $many/patch.py fields later.json 53.12 -27.80 10 6132 6133 6136 6141 --first b
for k in 0 1 2 3; do $later prepare later --size 144 --bands 8; done
for k in 0 1 2 3; do $later dates later rule-0 goods; done
$later report goods-to-later rule-0                                              # when all places are done
for k in 0 1 2 3; do $later curves later rule-0 goods; done                     # the clear changes on every visit
for k in 0 1 2 3; do $later motions later rule-0 goods b060; done               # how far every source moved
# gaia.csv is what Gaia's archive gives for the query at the top of motions.py
pixi run -e test -- python $many/motions.py report goods-to-later motions.json --gaia gaia.csv --near Chandra=chandra.csv
```

Every job can also have a session of its own, such as `$submit --name torchsky-score --cores 8 --ram 32 score -- both rule-0
f009 --names f009`. Sessions wait for their turn, sometimes for an hour. With `--flexible` a session sets only one core and
4 GB aside, so its turn comes sooner, and it uses more where the machine has it. If a session is stopped in the middle of a
job, the job stays in the folder under the name of that session, and has to be left there once more.

The training also runs on a GPU (`--gpus 1 --cores 8 --ram 96`). On processor cores, `--cells 491520` makes the batch a
quarter as large, and 8 cores do 1.3 steps per second. 16 are no faster, so a team does more with the same cores.

Everything lands in `/arc/projects/astroai/torchsky/onesky/many_fields/`: `nircam/prepared/` holds the fields, `both/prepared/`
the same with Hubble's filters and `three/prepared/` with MegaCam's too, `trained/` the rules and scores, and `logs/` one log
per session. The other steps take one of these sets, or several at once, such as `three,wise`. A session runs the code as it
was when it was sent.
