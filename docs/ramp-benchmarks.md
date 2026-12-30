# Jumps in ramps

`benchmarks/bench_ramps.py` asks `torchsky.experimental.ramps.find_jumps` and the methods of the
pipelines of JWST, Hubble and Roman for the jumps in the same exposures, and judges the rates that follow
from each.

```sh
pixi run ramps-bench --json-out benchmark_results/ramps.json
```

The files are fetched into `~/.cache/torchsky-harness/ramps`; `TORCHSKY_RAMP_FRAMES` moves the folder.
`--discard` deletes the raw files of an exposure once it is judged, `--telescopes jwst` asks one telescope
only, and `--exposures` and `--tools` choose a part of the rest.

| telescope | to download | on the disk |
| --- | ---: | ---: |
| `jwst` | 6.2 GB | 6.2 GB |
| `hubble` | 10 GB | 10 GB |
| `roman` | 6 GB | 5.5 GB |

The raw files of Roman have a gigabyte or more. Only the rows that are needed are read from them, and kept.

Every answer is kept in a small file under `benchmark_results/ramps/<method>/`, so a run goes on where it
stopped, and `--part 0/2` and `--part 1/2` share the work between processes. The exit code is 1 if a method
has no answer for an exposure. A MIRI exposure of 55 groups needs 6 GB of memory.

## Methods

| method | asked on | what it is | licence |
| --- | --- | --- | --- |
| `torchsky` | all | exact fit of the steps between groups, chance from the falls of the same exposure | MIT |
| `stcal-twopoint` | JWST | the jump step of the pipeline: each step against the median of all ([stcal](https://github.com/spacetelescope/stcal)) | BSD-3 |
| `stcal-likelihood` | all | the jumps of the likelihood fit ([Brandt 2024](https://arxiv.org/abs/2404.01326)), which JWST's pipeline offers and Roman's uses | BSD-3 |
| `stcal-cas22` | Roman | the fit that Roman's pipeline had before (Casertano et al. 2022) | BSD-3 |
| `calwf3` | Hubble | Hubble's own pipeline (`CRCORR`) | |
| `nothing` | all | no search at all, to see what the hits do | |

On JWST both methods run with the settings that the pipeline takes for the instrument from its calibration
database, and with its search for snowballs, showers, persistence and neighbours, where the instrument has
it on. The likelihood method gets the snowballs as well. On Hubble and Roman it runs with its defaults,
which are those of Roman's pipeline. The two-point method takes all steps for equally long, so it is asked
on JWST only. torchsky runs with its defaults everywhere, and gets no setting for an instrument.

Hubble's pipeline has run already when its files are made. They show the first hit of a pixel only, since
all later reads carry the same flag. Later ones follow here from
[the rule in its handbook](https://hst-docs.stsci.edu/wfc3dhb/chapter-3-wfc3-data-calibration/3-3-ir-data-calibration-steps),
four standard deviations above the line through the piece of the ramp.

## Exposures

The lists are in `campaigns/ramps`.

- **JWST**, `exposures.json`: 16 public exposures, eight of NIRCam, four of NIRISS and four of MIRI. Each has
  three to five integrations of the same sky and 4 to 55 groups. 512 rows of each are used. **They guided the
  development of torchsky's module.** So they show how the methods compare on many kinds of ramps, and not
  how torchsky does on data that nobody had looked at.
- **Hubble**, `hubble.json`: 27 times three equal public exposures of WFC3's infrared detector, one after
  the other, taken for three integrations. They have 7 to 16 reads, the first after 3 seconds and the others
  up to 100 seconds apart. A rule chose them before any pixel was looked at: full frames of 150 seconds or
  more with six reads or more, no scan, no lamp and no Earth, of which three or more of one visit have the
  same filter, readout and place. Of each filter and program, and of each readout of the darks, the longest.
  The second list follows from the same rule on what the first one left.
- **Roman**, `roman.json`: 16 exposures that the [Roman team
  simulated](https://spacetelescope.github.io/roman_notebooks/notebooks/ccs_simulations/ccs_simulations.html)
  for the bulge (`r00340`) and the high latitudes (`r00342`), one or two for each filter and program, on
  eleven detectors. They have 5 to 15 averages of 1 to 16 reads. 1,024 rows of each are used.
- Euclid is not here. It fits the ramps on board and
  [sends the slopes only](https://euclid.esac.esa.int/dr/q1/dpdd/le1dpd/dpcards/le1_nisprawframe.html).

`asked` says when. The lists marked `first` were a blind test of the module as it was at `f5edafb`. It then
got better at steps of uneven length, and those exposures guided that. The lists marked `second` are a blind
test of the module as it is now.

Entries with `apart` stay out of the means, and say why. On Hubble these are the sets in which more than 1,000
of a million rates are too low even without any search. Hits only make rates higher, so there the exposures do
not match: the telescope moved. All methods fail there in the same way.

All methods get the same groups. On JWST bias, reference pixels, full wells and their neighbours, linearity
and gain are treated once for all, with the reference files that the pipeline would take. On MIRI the first
and the last group, and the first four after a reset, are not used, as in the pipeline. The files of Hubble
hold reads that its pipeline has made linear. On Roman full wells, linearity and gain follow from the
reference files that the raw file names, and an average in which a pixel fills up half way is not used.

## Scores

### By the other integrations

Nobody has a list of the cosmic rays in an exposure of JWST or Hubble. But the sky is the same in all
integrations, and no hit strikes the same pixel twice. So the rate that a method's steps give a pixel in
one integration is compared with that of the other integrations.

- The rate is fitted in the same way for all methods, by an exact fit that belongs to the harness. Only
  the steps differ.
- The rates of the other integrations come from the steps that all methods keep. So no method is judged
  by its own choice.
- **Above and below.** How many rates are more than five standard deviations above and below the
  others, for a million pixels. Hits that were missed make a rate too high. Steps that are too low
  and were kept, or good high ones that were left out, make it too low. Noise alone gives 0.3.
- **Variance.** That of the rates, relative to a fit of all steps. It says how much good data was thrown away.
- **No rate.** Pixels of a million that had usable steps, of which the method kept none.
- **Bright** pixels, with three times the light of the sky and more, are counted apart.

Pixels in which the same step is as far off in two integrations have no steady rate. That is the detector
and no hit, and they are left out for all methods. So are pixels that one of the methods leaves without a
rate. The level of each row of each amplifier is taken off before the comparison, because it is noise of
the readout.

On MIRI the integrations differ by more than their noise whatever is done, because the detector drifts
after a reset. There the numbers say less.

### By the true hits

The files of Roman say where the simulator put the hits. So the rate from the steps that a method keeps is
compared with the rate from all steps without a hit, by the same exact fit. A hit in the middle of an average
is in the step before it as well.

- Both rates have the same noise where a method keeps the same steps, so most differ by nothing at all. Hence
  the counts start at **one** standard deviation, and three and five follow.
- **Variance** is relative to the fit of all steps without a hit. If a method keeps hits it is below one. A few
  pixels of which a method keeps one short step only can rule its mean. So the scores have the mean of the
  inverse as well, which is the share of the information that is left.
- The simulated ramps have no snowballs, no drift and no afterglow. Some pixels have many times the noise that
  the reference file says, and no mask names them. No method treats those well.

### What is not judged

Only the steps that a method keeps are judged, and not the rates that it gives itself. Its own treatment of
the noise of the rows, for example, does not count here.
