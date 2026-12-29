# Jumps in ramps

`benchmarks/bench_ramps.py` asks `torchsky.experimental.ramps.find_jumps` and the methods of the
pipeline of JWST for the jumps in the same raw exposures, and judges the rates that follow from each.

```sh
pixi run ramps-bench --json-out benchmark_results/ramps.json
```

The raw files and their reference files (6.2 GB to download) are fetched into
`~/.cache/torchsky-harness/ramps`; `TORCHSKY_RAMP_FRAMES` moves the folder. Every answer is kept in a
small file under `benchmark_results/ramps/<method>/`, so a run goes on where it stopped, and
`--part 0/2` and `--part 1/2` share the work between processes. `--exposures` and `--tools` choose a part
of it. The exit code is 1 if a method has no answer for an exposure. A MIRI exposure of 55 groups needs
6 GB of memory.

## Methods

| method | what it is | licence |
| --- | --- | --- |
| `torchsky` | exact fit of the steps between groups, chance from the falls of the same exposure | MIT |
| `stcal-twopoint` | the jump step of the pipeline: each step against the median of all ([stcal](https://github.com/spacetelescope/stcal)) | BSD-3 |
| `stcal-likelihood` | the jumps of the pipeline's likelihood fit ([Brandt 2024](https://arxiv.org/abs/2404.01326)) | BSD-3 |
| `nothing` | no search at all, to see what the hits do | |

Both methods of the pipeline run with the settings that it takes for the instrument from its calibration
database, and with its search for snowballs, showers, persistence and neighbours, where the instrument has
it on. The likelihood method gets the snowballs as well. torchsky runs with its defaults, and gets no
setting for an instrument.

## Exposures

`campaigns/ramps/exposures.json` lists 16 public exposures: eight of NIRCam, four of NIRISS and four of
MIRI. One of NIRISS (jw01079004001) began while the telescope still moved. Each has three to five
integrations of the same sky and 4 to 55 groups. 512 rows of each are used. **They guided the development of torchsky's
module.** So they show how the methods compare on many kinds of ramps, and not how torchsky does on data
that nobody had looked at.

All methods get the same groups: bias, reference pixels, full wells and their neighbours, linearity and
gain are treated once for all, with the reference files that the pipeline would take. On MIRI the first
and the last group, and the first four after a reset, are not used, as in the pipeline.

## Scores

Nobody has a list of the cosmic rays in an exposure of the sky. But the sky is the same in all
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
