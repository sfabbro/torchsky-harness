"""The light of a filter that has no exposures, from the filters that have some.

The rule tells such a filter too. Its colours are those of its training, and at bright places a power law through two other
filters is often better. So a small network weighs both. It learns, as ``sure.py`` does, from the product of what a sky
leaves in two halves of the exposures of the hidden filter: the expectation of this product is the squared error.

The places come from the training fields, each in its turn. They are spread evenly over what the nearest filter with
exposures shows there. A choice by the light of the hidden filter would teach a wrong error: nobody knows it.

usage: hidden.py collect FIELDS_DIR RULE.pt SURE.pt ROWS.pt SCRATCH_DIR [the options of sure.py]
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import replace

import torch
from filters import FILTERS
from networks import final_sky, load, load_sure, read
from score import FWHM, Check, only
from sums import blocks
from sure import Drawn, cells_of, draws, keep, options
from torch import Tensor
from torchsky.experimental.learned import Seen, last_solve, widen
from torchsky.experimental.record import Sky, gather
from train import CLASSES

MOST = 250  # pixels of a class that a hidden filter of a draw gives
# the others are seen through Gaussians so many times as wide as the blur of the hidden filter
WIDTHS = 1, 2, 5


def through(sky: Sky, band: str, fwhm: float, own: float) -> Tensor:
    """The light of a filter through blurs that are ``WIDTHS`` times as wide as ``fwhm``, in arcsec, ``(W, H, W)``. A
    filter whose ``own`` blur is wider than that stays as it is."""
    cell = sky.target.header["CDELT2"] * 3600
    more = [max(0.0, (w * fwhm) ** 2 - own**2) / (FWHM * cell) ** 2 for w in WIDTHS]
    maps = sky.mean[sky.bands.index(band)][None, :1]
    return widen(maps, maps.new_tensor(more)[None, :, None])[0, :, 0]


def examples(draw: Drawn, seen: Seen, sky: Sky, band: str, check: Check) -> list[dict]:
    """Pixels that see a hidden filter: what the rule leaves there and what it says of the place, and what the other
    filters show, those next to it in wavelength first. All light is in units of the noise of one exposure of the hidden
    filter."""
    field, mine = draw.field, only(sky, band)
    noise = {b: float(u) for b, u in zip(sky.bands, seen.unit, strict=True)}
    rule = check.compare(mine)
    others = sorted(
        (b for b, ks in draw.made.items() if ks),
        key=lambda b: abs(math.log(FILTERS[b][0] / FILTERS[band][0])),
    )
    light, doubt = [], []
    for b in others:
        variance = sky.variance[sky.bands.index(b)][None]
        for image in through(sky, b, field[band].fwhm, field[b].fwhm):
            mean = torch.zeros_like(mine.mean)
            mean[0, 0] = image
            found = check.compare(replace(mine, mean=mean, variance=variance))
            light.append(found["kept"])
        doubt.append(found["stated"])
    light = torch.stack(light).view(len(others), len(WIDTHS), -1)
    place = seen.hidden[sky.bands.index(band)].flatten(1)
    place = place[:, cells_of(check, rule["bin"], draw.target)]
    shown = light[0, 0] * noise[band] / noise[others[0]]
    kind, rows = torch.bucketize(shown, CLASSES.to(shown)), []
    for k in range(len(CLASSES) + 1):
        all_ = torch.nonzero(kind == k)[:, 0]
        if not len(all_):
            continue
        pick = all_[torch.randperm(len(all_), device=all_.device)[:MOST]]
        maps = {
            "left": rule["left"],
            "information": rule["information"],
            "rule": rule["kept"],
            "stated": rule["stated"],
            "others": light,
            "doubt": torch.stack(doubt),
        }
        rows.append(
            {name: m[..., pick].float().cpu() for name, m in maps.items()}
            | {
                "place": place[:, pick].half().cpu(),
                "real": rule["class"][pick].to(torch.uint8).cpu(),
                # the rest is one number for all pixels, or one per filter
                "noise": [noise[b] / noise[band] for b in others],
                "fwhm": [field[b].fwhm for b in (band, *others)],
                "bands": [str(b) for b in (band, *others)],
                "class": k,
                "of": len(all_),
                "field": draw.name,
                "draw": draw.number,
            }
        )
    return rows


def collect(a: argparse.Namespace) -> None:
    rule, sure = load(a.rule, a.device), load_sure(a.sure, a.device)
    rows, more, start = [], [], time.time()
    for draw in draws(a, hide=True):
        hidden = [b for b, h in draw.halves.items() if all(h) and not draw.made[b]]
        if hidden:
            record = gather(draw.exposures(), draw.target)
            solved = last_solve(read(rule, record), record)
            sky = final_sky(solved, sure)
            checks = {
                b: Check(draw.field[b], draw.halves[b], draw.target, float(unit))
                for b, unit in zip(sky.bands, solved.seen.unit, strict=True)
                if all(draw.halves[b])
            }
            for b in hidden:
                rows += examples(draw, solved.seen, sky, b, checks[b])
            if a.blocks:
                more += blocks(draw, solved, sky, checks)
        if draw.number % 20 == 19:
            keep(rows, a.out, draw.number + 1, start, more, a.blocks)
    keep(rows, a.out, a.draws, start, more, a.blocks)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    what = p.add_subparsers(required=True)
    q = what.add_parser("collect")
    q.set_defaults(run=collect)
    options(q, "fields", "rule", "sure", "out", "scratch")
    a = p.parse_args()
    a.scratch.mkdir(parents=True, exist_ok=True)
    a.run(a)


if __name__ == "__main__":
    main()
