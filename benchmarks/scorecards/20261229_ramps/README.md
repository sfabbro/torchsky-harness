# Jumps in the ramps of JWST, Hubble and Roman

`torchsky.experimental.ramps.find_jumps` and the methods of the pipelines of the three telescopes, on 16 public
exposures of JWST, 27 times three of Hubble's WFC3 in the infrared, and 16 that the Roman team simulated. Every
method got the same groups, and its steps were fitted in the same way. How the exposures were chosen and how
the rates are judged is described in [Jumps in ramps](../../../docs/ramp-benchmarks.md). The answers are those of
commit `1d72b470` of [pull request 51](https://github.com/sfabbro/torchsky/pull/51), with stcal 1.22. They were made just
before that commit, from the same file `ramps.py`, so `scores.json` names the commit before it.

- **Hubble, blind.** On seven fields that the module had never seen, and after which it was not changed, torchsky
  leaves 97 of a million rates of the sky more than five standard deviations too high, the likelihood method
  225 and Hubble's own pipeline 393. Without a search it is 3,282. torchsky leaves the fewest on all seven.
  Its search costs 0.9% of the variance, the others 0.4% and 2.2%.
- **Roman, blind.** On ten exposures that it had never seen, torchsky has the fewest rates that are off by one
  standard deviation on all ten: 69 of a million, 181 with the likelihood method and 338 with the one that
  Roman's pipeline had before. That one has the fewest that are off by three and more on the five exposures with
  15 averages, by 1 to 11 of a million. On the other five it has the most.
- **What came before.** The lists marked `first` were asked with commit `f5edafb`, and showed that the module took
  all steps for equally long. In a crowded field of Roman with 5 averages 313 of a million rates were too high by
  one standard deviation and 429 too low. Now it is 75 and 18. The rates that the module gives also kept
  stripes along the rows of Roman, which no score here shows. All answers below are those of the repaired module.
- **JWST.** These 16 exposures guided the development of torchsky's module, so this is no blind test. On the
  eleven exposures of NIRCam and NIRISS on which the telescope stood still, torchsky leaves 22 of a million rates
  too high, the two-point method 44 and the likelihood method 328. Their searches cost 2.3%, 8.3% and 9.4% of the
  variance.
- **Where the pipeline of JWST is better.** On seven of these eleven exposures the two-point method leaves fewer
  high rates than torchsky, by 1 to 20 of a million pixels. It pays for that with more variance on all eleven,
  and with 61 to 1,975 of a million pixels that get no rate.
- **MIRI.** All methods leave thousands of rates off, because the detector drifts and the integrations differ. No
  method is better than the others on all four.
- **A telescope that moves.** On jw01079, which began before JWST stood still, and on four sets of Hubble nothing
  helps.
- **Time.** On JWST's short ramps torchsky takes half as long as the methods of the pipeline. On Hubble and Roman it
  takes two to five times as long as the likelihood method, and on MIRI three to nine times as long as the
  two-point one.

## Rates that are off

### Hubble

More than five standard deviations above / below the two other exposures, of a million pixels of the sky. The
last lines are sets that are not in the mean, because the telescope moved between the exposures. The list
that the module had never seen:

| exposures, reads | `torchsky` | `calwf3` | `stcal-likelihood` | `nothing` |
| --- | ---: | ---: | ---: | ---: |
| ibaq03 F110W, 7 SPARS50 | 457 / 592 | 489 / 570 | 459 / 592 | 1,292 / 594 |
| ibaq06 F160W, 7 SPARS50 | 36 / 21 | 170 / 18 | 98 / 20 | 2,722 / 33 |
| ibmfa4 dark, 16 SPARS25 | 21 / 19 | 205 / 22 | 43 / 19 | 4,136 / 31 |
| ibvi03 dark, 10 STEP50 | 32 / 27 | 241 / 31 | 184 / 30 | 1,661 / 27 |
| ic5j01 dark, 16 SPARS50 | 71 / 85 | 982 / 100 | 408 / 87 | 7,583 / 100 |
| id1p22 dark, 9 SPARS50 | 31 / 23 | 314 / 26 | 202 / 24 | 2,939 / 22 |
| idvx01 dark, 13 SPARS25 | 30 / 27 | 348 / 32 | 182 / 32 | 2,642 / 30 |
| **mean of 7** | 97 / 113 | 393 / 114 | 225 / 115 | 3,282 / 119 |
| ibaq04 F160W, 7 SPARS50 (apart) | 134,237 / 106,893 | 153,509 / 109,790 | 142,429 / 107,325 | 173,485 / 115,763 |
| ibm515 F160W, 12 SPARS25 (apart) | 73,584 / 70,393 | 73,639 / 70,110 | 73,559 / 70,377 | 74,591 / 70,402 |

The list that guided the repair:

| exposures, reads | `torchsky` | `calwf3` | `stcal-likelihood` | `nothing` |
| --- | ---: | ---: | ---: | ---: |
| iabz34 F098M, 11 SPARS50 | 155 / 37 | 1,542 / 38 | 799 / 36 | 7,544 / 42 |
| iabz34 F105W, 16 SPARS25 | 151 / 51 | 2,685 / 48 | 1,034 / 51 | 7,748 / 51 |
| iabz34 F139M, 11 SPARS50 | 170 / 69 | 1,246 / 70 | 688 / 69 | 6,359 / 76 |
| iabz34 F160W, 16 SPARS25 | 144 / 30 | 3,136 / 30 | 1,047 / 28 | 8,847 / 35 |
| ibaq01 F110W, 7 SPARS50 | 7 / 7 | 58 / 7 | 30 / 7 | 2,253 / 8 |
| ibaq02 F160W, 7 SPARS50 | 26 / 12 | 105 / 13 | 57 / 12 | 1,676 / 23 |
| ibce11 dark, 16 SPARS50 | 177 / 114 | 1,236 / 133 | 533 / 118 | 8,369 / 150 |
| ibda01 F140W, 8 SPARS50 | 17 / 21 | 158 / 21 | 69 / 18 | 3,650 / 27 |
| ic6c01 dark, 16 STEP50 | 104 / 90 | 709 / 93 | 441 / 100 | 3,963 / 91 |
| icrq02 dark, 16 SPARS25 | 483 / 195 | 995 / 202 | 694 / 200 | 4,411 / 205 |
| icv301 G141, 13 SPARS25 | 14 / 12 | 73 / 9 | 21 / 11 | 2,145 / 13 |
| id1k29 G141, 10 SPARS100 | 27 / 34 | 138 / 34 | 47 / 33 | 6,582 / 31 |
| idncm2 G141, 11 SPARS100 | 18 / 30 | 105 / 30 | 26 / 26 | 7,155 / 31 |
| ie6404 F153M, 9 SPARS50 | 28 / 32 | 151 / 32 | 71 / 32 | 2,459 / 33 |
| iev104 G102, 15 SPARS50 | 46 / 38 | 116 / 38 | 59 / 37 | 4,147 / 41 |
| ifkt62 dark, 16 STEP25 | 52 / 51 | 428 / 55 | 239 / 59 | 2,483 / 56 |
| **mean of 16** | 101 / 51 | 805 / 53 | 366 / 52 | 4,987 / 57 |
| ibm502 F160W, 12 SPARS25 (apart) | 6,617 / 6,013 | 6,644 / 5,787 | 6,610 / 6,012 | 7,474 / 6,018 |
| idnck2 G102, 12 SPARS100 (apart) | 2,539 / 3,149 | 6,941 / 3,436 | 4,159 / 3,204 | 58,352 / 6,357 |

### Roman

Of a million pixels, more than 1 · 3 · 5 standard deviations above / below the rate without the hits. The list that
the module had never seen:

| exposure, averages | `torchsky` | `stcal-likelihood` | `stcal-cas22` | `nothing` |
| --- | ---: | ---: | ---: | ---: |
| r00340 WFI02 F106, 5 | 61 · 25 · 5 / 23 · 6 · 5 | 65 · 23 · 12 / 53 · 28 · 14 | 220 · 79 · 43 / 206 · 76 · 42 | 1,417 · 1,411 · 1,395 / 0 · 0 · 0 |
| r00340 WFI03 F129, 5 | 74 · 24 · 5 / 29 · 10 · 9 | 74 · 28 · 16 / 55 · 26 · 14 | 240 · 84 · 41 / 230 · 76 · 43 | 1,479 · 1,474 · 1,456 / 0 · 0 · 0 |
| r00340 WFI04 F158, 5 | 96 · 39 · 11 / 37 · 21 · 19 | 105 · 48 · 29 / 58 · 29 · 18 | 247 · 79 · 38 / 233 · 75 · 43 | 1,466 · 1,457 · 1,428 / 0 · 0 · 0 |
| r00340 WFI05 F184, 5 | 84 · 27 · 6 / 27 · 12 · 10 | 86 · 33 · 19 / 48 · 25 · 15 | 222 · 71 · 33 / 211 · 61 · 32 | 1,431 · 1,422 · 1,400 / 0 · 0 · 0 |
| r00340 WFI06 F087, 5 | 58 · 22 · 4 / 16 · 4 · 3 | 60 · 18 · 10 / 54 · 31 · 14 | 224 · 89 · 53 / 208 · 79 · 46 | 1,418 · 1,415 · 1,407 / 0 · 0 · 0 |
| r00342 WFI07 F087, 15 | 17 · 4 · 2 / 34 · 20 · 17 | 47 · 14 · 10 / 215 · 61 · 10 | 126 · 4 · 3 / 147 · 9 · 7 | 6,689 · 6,687 · 6,684 / 0 · 0 · 0 |
| r00342 WFI08 F106, 15 | 19 · 4 · 3 / 18 · 6 · 4 | 43 · 7 · 3 / 220 · 44 · 4 | 107 · 1 · 1 / 124 · 5 · 5 | 6,768 · 6,765 · 6,763 / 0 · 0 · 0 |
| r00342 WFI09 F129, 15 | 16 · 2 · 1 / 15 · 6 · 5 | 42 · 7 · 3 / 202 · 43 · 4 | 109 · 1 · 1 / 127 · 3 · 3 | 6,625 · 6,625 · 6,624 / 0 · 0 · 0 |
| r00342 WFI10 F146, 15 | 14 · 1 · 1 / 14 · 2 · 2 | 34 · 3 · 2 / 130 · 5 · 2 | 66 · 1 · 1 / 76 · 2 · 1 | 6,594 · 6,593 · 6,582 / 0 · 0 · 0 |
| r00342 WFI11 F184, 15 | 19 · 2 · 2 / 18 · 9 · 6 | 36 · 8 · 4 / 184 · 45 · 5 | 117 · 1 · 1 / 140 · 6 · 6 | 6,583 · 6,583 · 6,580 / 0 · 0 · 0 |
| **mean of 10** | 46 · 15 · 4 / 23 · 10 · 8 | 59 · 19 · 11 / 122 · 34 · 10 | 168 · 41 · 22 / 170 · 39 · 23 | 4,047 · 4,043 · 4,032 / 0 · 0 · 0 |

The list that guided the repair:

| exposure, averages | `torchsky` | `stcal-likelihood` | `stcal-cas22` | `nothing` |
| --- | ---: | ---: | ---: | ---: |
| r00340 WFI01 F062, 5 | 75 · 25 · 6 / 18 · 6 · 4 | 74 · 22 · 13 / 49 · 30 · 20 | 217 · 91 · 55 / 235 · 101 · 65 | 1,411 · 1,406 · 1,396 / 0 · 0 · 0 |
| r00340 WFI01 F146, 5 | 102 · 28 · 2 / 23 · 4 · 3 | 114 · 35 · 18 / 49 · 15 · 6 | 225 · 58 · 23 / 219 · 61 · 28 | 1,444 · 1,423 · 1,378 / 0 · 0 · 0 |
| r00340 WFI01 F213, 5 | 94 · 28 · 3 / 23 · 6 · 4 | 103 · 32 · 16 / 43 · 16 · 8 | 227 · 76 · 29 / 229 · 77 · 39 | 1,478 · 1,466 · 1,437 / 0 · 0 · 0 |
| r00342 WFI01 F158, 15 | 14 · 2 · 1 / 15 · 6 · 4 | 41 · 8 · 3 / 159 · 36 · 3 | 131 · 1 · 1 / 147 · 3 · 3 | 6,570 · 6,569 · 6,566 / 0 · 0 · 0 |
| r00342 WFI01 F213, 15 | 21 · 3 · 2 / 11 · 3 · 2 | 32 · 3 · 2 / 109 · 3 · 2 | 53 · 2 · 2 / 59 · 3 · 3 | 6,548 · 6,543 · 6,516 / 0 · 0 · 0 |
| r00342 WFI01 F158, 6 | 47 · 14 · 4 / 23 · 4 · 3 | 71 · 25 · 17 / 63 · 31 · 21 | 389 · 217 · 107 / 416 · 230 · 108 | 2,364 · 2,364 · 2,359 / 0 · 0 · 0 |
| **mean of 6** | 59 · 17 · 3 / 19 · 5 · 3 | 72 · 21 · 11 / 79 · 22 · 10 | 207 · 74 · 36 / 218 · 79 · 41 | 3,302 · 3,295 · 3,275 / 0 · 0 · 0 |

### JWST

More than five standard deviations above / below the other integrations, of a million pixels of the sky:

| exposure, groups | `torchsky` | `stcal-twopoint` | `stcal-likelihood` | `nothing` |
| --- | ---: | ---: | ---: | ---: |
| jw01159 NRCALONG, 4 RAPID | 33 / 30 | 17 / 19 | 204 / 33 | 3,085 / 25 |
| jw01464 NRCA1, 10 BRIGHT1 | 24 / 21 | 86 / 22 | 550 / 19 | 11,880 / 41 |
| jw01465 NRCALONG, 4 BRIGHT1 | 16 / 14 | 7 / 8 | 336 / 13 | 6,082 / 17 |
| jw04519 NRCBLONG, 5 BRIGHT2 | 16 / 17 | 11 / 15 | 553 / 14 | 4,319 / 14 |
| jw04552 NRCBLONG, 8 MEDIUMDEEP8 | 21 / 54 | 7 / 25 | 87 / 38 | 46,806 / 37 |
| jw05409 NRCB3, 8 SHALLOW2 | 5 / 3 | 3 / 5 | 44 / 3 | 9,549 / 12 |
| jw06434 NRCB1, 6 DEEP8 | 35 / 34 | 15 / 35 | 656 / 30 | 35,281 / 84 |
| jw06584 NRCB4, 5 BRIGHT2 | 21 / 11 | 22 / 8 | 635 / 14 | 2,805 / 15 |
| jw01079 NIRISS, 5 NISRAPID | 2,920 / 2,198 | 2,511 / 1,936 | 2,792 / 2,134 | 6,035 / 2,168 |
| jw01334 NIRISS, 10 NIS | 46 / 62 | 227 / 40 | 162 / 52 | 32,461 / 37 |
| jw01446 NIRISS, 4 NISRAPID | 22 / 13 | 20 / 10 | 244 / 12 | 2,719 / 13 |
| jw04471 NIRISS, 5 NISRAPID | 3 / 6 | 64 / 3 | 136 / 6 | 2,243 / 5 |
| jw01335 MIRI, 38 SLOWR1 | 12,658 / 21,689 | 11,176 / 21,445 | 14,382 / 14,722 | 45,099 / 29,125 |
| jw01764 MIRI, 55 FASTR1 | 1,389 / 1,520 | 1,594 / 1,860 | 1,371 / 1,625 | 16,680 / 2,420 |
| jw02302 MIRI, 22 FASTR1 | 341 / 253 | 240 / 197 | 243 / 246 | 4,277 / 318 |
| jw04586 MIRI, 11 SLOWR1 | 1,696 / 6,260 | 1,635 / 6,077 | 2,014 / 6,444 | 13,823 / 7,320 |
| **mean of 11** | 22 / 24 | 44 / 17 | 328 / 21 | 14,293 / 27 |

The same for pixels with three times the light of the sky and more, where there are 2,000 or more:

| exposure, groups | `torchsky` | `stcal-twopoint` | `stcal-likelihood` | `nothing` |
| --- | ---: | ---: | ---: | ---: |
| jw01159 NRCALONG, 4 RAPID | 228 / 532 | 76 / 456 | 152 / 456 | 2,202 / 456 |
| jw01464 NRCA1, 10 BRIGHT1 | 62 / 51 | 72 / 31 | 174 / 41 | 9,234 / 51 |
| jw01465 NRCALONG, 4 BRIGHT1 | 0 / 180 | 0 / 0 | 0 / 180 | 5,773 / 180 |
| jw04519 NRCBLONG, 5 BRIGHT2 | 0 / 49 | 0 / 0 | 730 / 49 | 3,551 / 0 |
| jw04552 NRCBLONG, 8 MEDIUMDEEP8 | 41 / 123 | 41 / 82 | 41 / 82 | 35,882 / 0 |
| jw01079 NIRISS, 5 NISRAPID | 141,671 / 166,344 | 105,870 / 104,419 | 134,011 / 160,619 | 144,251 / 164,812 |
| jw01334 NIRISS, 10 NIS | 0 / 0 | 0 / 0 | 0 / 0 | 31,286 / 0 |
| jw01446 NIRISS, 4 NISRAPID | 0 / 0 | 0 / 0 | 120 / 0 | 2,292 / 0 |
| jw04471 NIRISS, 5 NISRAPID | 26 / 17 | 17 / 17 | 78 / 26 | 1,583 / 22 |

## What the search costs

Growth of the variance of the rates / pixels of a million that are left without a rate:

| exposure, groups | `torchsky` | `stcal-twopoint` | `stcal-likelihood` |
| --- | ---: | ---: | ---: |
| jw01159 NRCALONG, 4 RAPID | 1.3% / 0 | 3.2% / 237 | 4.1% / 230 |
| jw01464 NRCA1, 10 BRIGHT1 | 4.2% / 0 | 6.0% / 589 | 3.3% / 585 |
| jw01465 NRCALONG, 4 BRIGHT1 | 2.5% / 0 | 4.5% / 451 | 2.1% / 451 |
| jw04519 NRCBLONG, 5 BRIGHT2 | 1.2% / 0 | 2.9% / 669 | 1.3% / 705 |
| jw04552 NRCBLONG, 8 MEDIUMDEEP8 | 3.0% / 6 | 5.1% / 1,975 | 2.9% / 1,965 |
| jw05409 NRCB3, 8 SHALLOW2 | 1.1% / 0 | 2.3% / 476 | 0.9% / 476 |
| jw06434 NRCB1, 6 DEEP8 | 6.2% / 11 | 14.1% / 782 | 7.9% / 784 |
| jw06584 NRCB4, 5 BRIGHT2 | 1.3% / 0 | 4.2% / 608 | 7.2% / 648 |
| jw01079 NIRISS, 5 NISRAPID | 0.5% / 1 | 2.5% / 7,751 | 6.6% / 2,120 |
| jw01334 NIRISS, 10 NIS | 3.0% / 3 | 4.3% / 61 | 22.6% / 48 |
| jw01446 NIRISS, 4 NISRAPID | 1.1% / 0 | 43.1% / 767 | 23.3% / 121 |
| jw04471 NIRISS, 5 NISRAPID | 0.6% / 1 | 1.6% / 1,078 | 27.9% / 391 |
| jw01335 MIRI, 38 SLOWR1 | 8.1% / 5 | 11.6% / 816 | 10.4% / 0 |
| jw01764 MIRI, 55 FASTR1 | 1.4% / 0 | 14.7% / 92 | 1.6% / 0 |
| jw02302 MIRI, 22 FASTR1 | 0.7% / 5 | 1.1% / 108 | 0.4% / 0 |
| jw04586 MIRI, 11 SLOWR1 | 2.8% / 0 | 3.4% / 440 | 1.8% / 0 |
| **mean of 11** | 2.3% / 2 | 8.3% / 700 | 9.4% / 582 |

| exposures, reads | `torchsky` | `calwf3` | `stcal-likelihood` |
| --- | ---: | ---: | ---: |
| ibaq03 F110W, 7 SPARS50 | 0.2% / 1 | 12.0% / 0 | 0.1% / 0 |
| ibaq06 F160W, 7 SPARS50 | 0.7% / 0 | 1.1% / 0 | 0.4% / 0 |
| ibmfa4 dark, 16 SPARS25 | 0.7% / 0 | 0.3% / 0 | 0.4% / 0 |
| ibvi03 dark, 10 STEP50 | 1.3% / 0 | 0.5% / 0 | 0.5% / 0 |
| ic5j01 dark, 16 SPARS50 | 1.1% / 0 | 0.5% / 0 | 0.6% / 0 |
| id1p22 dark, 9 SPARS50 | 1.0% / 0 | 0.5% / 0 | 0.5% / 0 |
| idvx01 dark, 13 SPARS25 | 1.0% / 0 | 0.5% / 0 | 0.5% / 0 |
| **mean of 7** | 0.9% / 0 | 2.2% / 0 | 0.4% / 0 |

| exposures, reads | `torchsky` | `calwf3` | `stcal-likelihood` |
| --- | ---: | ---: | ---: |
| iabz34 F098M, 11 SPARS50 | 1.6% / 0 | 0.6% / 0 | 0.7% / 0 |
| iabz34 F105W, 16 SPARS25 | 1.5% / 0 | 0.4% / 0 | 0.6% / 0 |
| iabz34 F139M, 11 SPARS50 | 1.6% / 0 | 0.7% / 0 | 0.8% / 0 |
| iabz34 F160W, 16 SPARS25 | 1.8% / 0 | 0.4% / 0 | 0.7% / 0 |
| ibaq01 F110W, 7 SPARS50 | 0.9% / 0 | 1.7% / 0 | 0.2% / 0 |
| ibaq02 F160W, 7 SPARS50 | 0.4% / 0 | 0.7% / 0 | 0.2% / 0 |
| ibce11 dark, 16 SPARS50 | 1.4% / 0 | 0.7% / 0 | 0.8% / 0 |
| ibda01 F140W, 8 SPARS50 | 0.8% / 5 | 0.7% / 0 | 0.4% / 0 |
| ic6c01 dark, 16 STEP50 | 1.8% / 0 | 0.9% / 0 | 1.0% / 0 |
| icrq02 dark, 16 SPARS25 | 1.3% / 0 | 0.7% / 0 | 0.7% / 0 |
| icv301 G141, 13 SPARS25 | 0.3% / 0 | 0.1% / 0 | 0.2% / 0 |
| id1k29 G141, 10 SPARS100 | 0.7% / 0 | 0.3% / 0 | 0.3% / 0 |
| idncm2 G141, 11 SPARS100 | 0.6% / 0 | 0.3% / 0 | 0.3% / 0 |
| ie6404 F153M, 9 SPARS50 | 0.7% / 0 | 1.6% / 0 | 0.3% / 0 |
| iev104 G102, 15 SPARS50 | 0.4% / 0 | 0.2% / 0 | 0.2% / 0 |
| ifkt62 dark, 16 STEP25 | 1.1% / 0 | 0.6% / 0 | 0.6% / 0 |
| **mean of 16** | 1.1% / 0 | 0.7% / 0 | 0.5% / 0 |

On Roman no method loses more than 0.1% of the information that the steps without a hit hold. The mean of the
variance grows by 7.5% with torchsky on the second list, by 0.6% with the likelihood method and by 2.7% with
`stcal-cas22`. Nearly all of the first comes from three exposures. On the worst, WFI07 F087, it comes from 73 of
four million pixels, which have many times the noise of the reference file. torchsky keeps one short step of
them, or a few.

## Time

Seconds for one integration, on one core with little else on the machine.

| exposure | pixels | `torchsky` | `stcal-likelihood` | the other one of the pipeline |
| --- | --- | ---: | ---: | ---: |
| Hubble ibmfa4 dark, 16 reads | 1,014 x 1,014 | 12.3 | 4.0 | 4.2 (`calwf3`) |
| Hubble id1p22 dark, 9 reads | 1,014 x 1,014 | 5.8 | 2.5 | 2.1 (`calwf3`) |
| Hubble ibaq06 F160W, 7 reads | 1,014 x 1,014 | 4.3 | 1.7 | 0.9 (`calwf3`) |
| Roman r00342 WFI09 F129, 15 averages | 1,024 x 4,096 | 55.7 | 12.5 | 3.0 (`stcal-cas22`) |
| Roman r00342 WFI01 F158, 6 averages | 1,024 x 4,096 | 17.9 | 4.6 | 1.7 (`stcal-cas22`) |
| Roman r00340 WFI03 F129, 5 averages | 1,024 x 4,096 | 15.4 | 5.8 | 1.9 (`stcal-cas22`) |

`calwf3` is here the rule for later hits only, since the first ones are in the files.

On JWST, for 512 rows of 2,048 pixels (1,032 on MIRI), measured with commit `f5edafb`. Two of them, measured again with
the repaired module, took 7.0 and 4.5 seconds (jw01464 and jw05409):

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
