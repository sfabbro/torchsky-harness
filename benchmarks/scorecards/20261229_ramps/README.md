# Jumps in the ramps of JWST

`torchsky.experimental.ramps.find_jumps` and the two methods of the pipeline of JWST (stcal 1.22), on 16
public exposures: eight of NIRCam, four of NIRISS and four of MIRI. Every method got the same groups, and
its steps were fitted in the same way. How the rates are judged is described in
[Jumps in ramps](../../../docs/ramp-benchmarks.md). **These exposures guided the development of torchsky's
module**, so this is no blind test of it. The answers are those of commit `f5edafb` of
[pull request 51](https://github.com/sfabbro/torchsky/pull/51). The times are from the day before, with
the same file `ramps.py`.

- **NIRCam and NIRISS.** Without a search, 14,300 of a million rates of the sky are more than five standard
  deviations too high. This is the mean of the eleven exposures on which the telescope stood still.
  torchsky leaves 22, the two-point method 44 and the likelihood method 328. 17 to 24 of a million are too
  low with any of them.
- **What it costs.** The variance of the rates grows by 2.3% with torchsky, 8.3% with the two-point method
  and 9.4% with the likelihood method. The last two leave 700 and 582 of a million pixels without any rate,
  torchsky one. The two methods of the pipeline flag the neighbours of a hit and what follows it by a
  fixed rule, and torchsky only where the exposure shows that something is there.
- **Where the pipeline is better.** On seven of these eleven exposures the two-point method leaves fewer
  high rates than torchsky, by 2 to 21 of a million pixels. It pays for that with more variance on all
  eleven, and with 61 to 1,975 of a million pixels that get no rate.
- **MIRI.** All methods leave thousands of rates off, because the detector drifts and the integrations
  differ. No method is better than the others on all four. On jw02302, where the fewest rates are off, both
  methods of the pipeline leave fewer (233 and 237 of a million too high, and 424 with torchsky). There
  they are also three to nine times faster.
- **A telescope that moves.** On jw01079, which began before JWST stood still, nothing helps.

## Rates of the sky that are off

More than five standard deviations above / below the other integrations, of a million pixels:

| exposure, groups | `torchsky` | `stcal-twopoint` | `stcal-likelihood` | `nothing` |
| --- | ---: | ---: | ---: | ---: |
| jw01159 NRCALONG, 4 RAPID | 33 / 31 | 17 / 19 | 204 / 33 | 3,085 / 25 |
| jw01464 NRCA1, 10 BRIGHT1 | 24 / 21 | 86 / 21 | 550 / 19 | 11,880 / 41 |
| jw01465 NRCALONG, 4 BRIGHT1 | 16 / 14 | 7 / 8 | 336 / 13 | 6,082 / 17 |
| jw04519 NRCBLONG, 5 BRIGHT2 | 16 / 17 | 11 / 15 | 553 / 14 | 4,319 / 14 |
| jw04552 NRCBLONG, 8 MEDIUMDEEP8 | 21 / 55 | 7 / 25 | 87 / 39 | 46,805 / 37 |
| jw05409 NRCB3, 8 SHALLOW2 | 5 / 3 | 3 / 5 | 44 / 3 | 9,549 / 12 |
| jw06434 NRCB1, 6 DEEP8 | 36 / 35 | 15 / 35 | 656 / 30 | 35,280 / 84 |
| jw06584 NRCB4, 5 BRIGHT2 | 21 / 11 | 22 / 8 | 635 / 14 | 2,805 / 15 |
| jw01079 NIRISS, 5 NISRAPID | 2,945 / 2,193 | 2,511 / 1,932 | 2,791 / 2,131 | 6,035 / 2,164 |
| jw01334 NIRISS, 10 NIS | 45 / 62 | 227 / 40 | 162 / 52 | 32,464 / 37 |
| jw01446 NIRISS, 4 NISRAPID | 22 / 13 | 20 / 10 | 244 / 12 | 2,719 / 13 |
| jw04471 NIRISS, 5 NISRAPID | 3 / 6 | 64 / 3 | 136 / 6 | 2,243 / 5 |
| jw01335 MIRI, 38 SLOWR1 | 14,330 / 20,709 | 12,628 / 20,029 | 15,709 / 14,073 | 46,241 / 28,219 |
| jw01764 MIRI, 55 FASTR1 | 1,357 / 1,527 | 1,590 / 1,899 | 1,364 / 1,653 | 16,683 / 2,464 |
| jw02302 MIRI, 22 FASTR1 | 424 / 287 | 233 / 212 | 237 / 260 | 4,275 / 338 |
| jw04586 MIRI, 11 SLOWR1 | 1,714 / 6,290 | 1,659 / 6,095 | 2,031 / 6,458 | 13,842 / 7,336 |

The same for pixels with three times the light of the sky and more, where there are 2,000 or more:

| exposure, groups | `torchsky` | `stcal-twopoint` | `stcal-likelihood` | `nothing` |
| --- | ---: | ---: | ---: | ---: |
| jw01159 NRCALONG, 4 RAPID | 228 / 608 | 76 / 456 | 152 / 456 | 2,202 / 456 |
| jw01464 NRCA1, 10 BRIGHT1 | 62 / 51 | 72 / 31 | 174 / 41 | 9,235 / 51 |
| jw01465 NRCALONG, 4 BRIGHT1 | 0 / 180 | 0 / 0 | 0 / 180 | 5,773 / 180 |
| jw04519 NRCBLONG, 5 BRIGHT2 | 0 / 49 | 0 / 0 | 730 / 49 | 3,552 / 0 |
| jw04552 NRCBLONG, 8 MEDIUMDEEP8 | 41 / 123 | 41 / 82 | 41 / 82 | 35,882 / 0 |
| jw01079 NIRISS, 5 NISRAPID | 142,281 / 165,740 | 105,844 / 104,474 | 133,978 / 160,661 | 144,216 / 164,853 |
| jw01334 NIRISS, 10 NIS | 0 / 0 | 0 / 0 | 0 / 0 | 31,286 / 0 |
| jw01446 NIRISS, 4 NISRAPID | 0 / 0 | 0 / 0 | 120 / 0 | 2,292 / 0 |
| jw04471 NIRISS, 5 NISRAPID | 26 / 17 | 17 / 17 | 78 / 26 | 1,583 / 22 |

## What the search costs

Growth of the variance of the rates / pixels of a million that are left without a rate:

| exposure, groups | `torchsky` | `stcal-twopoint` | `stcal-likelihood` |
| --- | ---: | ---: | ---: |
| jw01159 NRCALONG, 4 RAPID | 1.3% / 0 | 3.2% / 237 | 4.1% / 230 |
| jw01464 NRCA1, 10 BRIGHT1 | 4.3% / 0 | 6.0% / 589 | 3.3% / 585 |
| jw01465 NRCALONG, 4 BRIGHT1 | 2.5% / 0 | 4.5% / 451 | 2.1% / 451 |
| jw04519 NRCBLONG, 5 BRIGHT2 | 1.2% / 0 | 2.9% / 669 | 1.3% / 705 |
| jw04552 NRCBLONG, 8 MEDIUMDEEP8 | 3.0% / 0 | 5.1% / 1,975 | 2.9% / 1,965 |
| jw05409 NRCB3, 8 SHALLOW2 | 1.1% / 0 | 2.3% / 476 | 0.9% / 476 |
| jw06434 NRCB1, 6 DEEP8 | 6.1% / 11 | 14.1% / 782 | 7.9% / 784 |
| jw06584 NRCB4, 5 BRIGHT2 | 1.3% / 0 | 4.2% / 608 | 7.2% / 648 |
| jw01079 NIRISS, 5 NISRAPID | 0.5% / 0 | 2.5% / 7,751 | 6.6% / 2,120 |
| jw01334 NIRISS, 10 NIS | 3.0% / 2 | 4.3% / 61 | 22.6% / 48 |
| jw01446 NIRISS, 4 NISRAPID | 1.1% / 0 | 43.1% / 767 | 23.3% / 121 |
| jw04471 NIRISS, 5 NISRAPID | 0.6% / 0 | 1.6% / 1,078 | 27.9% / 391 |
| jw01335 MIRI, 38 SLOWR1 | 11.0% / 3 | 12.0% / 816 | 11.4% / 0 |
| jw01764 MIRI, 55 FASTR1 | 1.6% / 0 | 14.7% / 92 | 1.6% / 0 |
| jw02302 MIRI, 22 FASTR1 | 0.3% / 6 | 1.1% / 108 | 0.4% / 0 |
| jw04586 MIRI, 11 SLOWR1 | 2.8% / 0 | 3.4% / 440 | 1.8% / 0 |

## Time

Seconds for 512 rows of 2,048 pixels (1,032 on MIRI) and one integration, on one core with little else on
the machine:

| exposure, groups | `torchsky` | `stcal-twopoint` | `stcal-likelihood` |
| --- | ---: | ---: | ---: |
| jw01159 NRCALONG, 4 RAPID | 1.9 | 2.5 | 2.7 |
| jw01464 NRCA1, 10 BRIGHT1 | 7.3 | 5.4 | 4.1 |
| jw01465 NRCALONG, 4 BRIGHT1 | 2.0 | 3.6 | 3.7 |
| jw04519 NRCBLONG, 5 BRIGHT2 | 3.0 | 6.9 | 6.7 |
| jw04552 NRCBLONG, 8 MEDIUMDEEP8 | 5.7 | 24.5 | 23.4 |
| jw05409 NRCB3, 8 SHALLOW2 | 5.5 | 10.9 | 8.6 |
| jw06434 NRCB1, 6 DEEP8 | 5.4 | 14.3 | 11.5 |
| jw06584 NRCB4, 5 BRIGHT2 | 2.9 | 9.4 | 11.0 |
| jw01079 NIRISS, 5 NISRAPID | 3.3 | 2.9 | 4.4 |
| jw01334 NIRISS, 10 NIS | 8.5 | 7.2 | 15.8 |
| jw01446 NIRISS, 4 NISRAPID | 2.4 | 3.5 | 3.9 |
| jw04471 NIRISS, 5 NISRAPID | 3.7 | 2.9 | 7.4 |
| jw01335 MIRI, 38 SLOWR1 | 26.4 | 5.2 | 13.5 |
| jw01764 MIRI, 55 FASTR1 | 36.5 | 8.9 | 12.2 |
| jw02302 MIRI, 22 FASTR1 | 9.3 | 1.0 | 3.5 |
| jw04586 MIRI, 11 SLOWR1 | 4.1 | 1.4 | 2.1 |

[Implementation](../../bench_ramps.py) · [Scores and installed subject identity](scores.json)
