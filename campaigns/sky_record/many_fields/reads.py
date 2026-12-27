"""Do the stated errors of sums over the final sky hold? The light in an aperture, that light less the light around it, and
a shape are such sums.

``Sky.sum`` states an error for each. Here the exposures that did not make the sky say how large the error is. Two halves
of them each give the sum of what the sky leaves in their pixels. Their noise is independent, so the product of both is the
squared error of the sky, without noise. The same places are taken in all filters, which tells how far the errors of two
filters agree, as a colour needs it.

usage: reads.py make FIELDS_DIR RULE.pt OUT.pt SCRATCH_DIR [--sure SURE.pt] [--squares SQUARES.pt] --names f002,f174
       reads.py judge OUT.pt [OUT.pt ...]
"""

from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from pathlib import Path

import torch
from law import ratios
from networks import load, load_squares, load_sure, passes
from prepare import empty
from score import (
    SHARP,
    Check,
    choose,
    covering,
    every,
    only,
    open_field,
    split,
    square,
)
from torch import Tensor
from torch.nn import functional as F
from torchsky.experimental import _sums
from torchsky.experimental.learned import Learned
from torchsky.experimental.record import Sky
from train import CLASSES

KINDS = "aperture", "less its ring", "shape"
RADII = 1.0, 2.0, 4.0, 8.0  # of the apertures, in blurs of one of the filters
RING = 1.5, 2.0  # from here to there, in radii, is the light around an aperture
MOST = 8  # places of each step of brightness
WIDEST = 100  # cells, of the radius of an aperture
FULL = 0.7  # share of a sum that both halves must see: turned pixels miss some of the squares
SOME = 32  # sums at a time


def weigh(kind: str, x: Tensor, y: Tensor, radius: float) -> Tensor:
    """The weight of a sum so many arcsec from its middle."""
    away = torch.hypot(x, y) / radius
    if kind == "shape":  # how much longer than wide, within a round window
        return (x**2 - y**2) / radius**2 * torch.exp(-2 * away**2) * (away < RING[1])
    within = (away < 1).to(x)
    if kind == "aperture":
        return within
    low, high = RING
    return within - ((away >= low) & (away < high)).to(x) / (high**2 - low**2)


class Held:
    """What a sky leaves in the held-out exposures of one filter, on squares as large as their pixels."""

    def __init__(self, check: Check, sky: Sky, band: str) -> None:
        self.sky, self.band, self.fwhm = sky, band, check.fwhm
        self.step, self.pixel = sky.target.header["CDELT2"] * 3600, check.pixel
        found, n = check.compare(only(sky, band)), check.count
        maps = found["left"].new_zeros(5, n * n)
        maps[0, found["bin"]] = 1
        maps[1:3, found["bin"]] = found["left"] * check.unit
        maps[3:, found["bin"]] = check.unit**2 / found["information"]
        self.there, self.left, self.noise = maps.view(5, n, n).split([1, 2, 2])

    def stamps(
        self, middle: Tensor, reach: float, step: float, count: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Around each place ``(N, 2)``, in arcsec from a corner, the lines of a grid: rows and columns ``(N, side)``, and
        what of both exists."""
        line = torch.arange(-1, math.ceil(2 * reach / step) + 1, device=middle.device)
        columns, rows = (
            (m[:, None] - reach).div(step).floor().long() + line for m in middle.T
        )
        down, across = ((k >= 0) & (k < count) for k in (rows, columns))
        rows, columns = (k.clamp(0, count - 1) for k in (rows, columns))
        return rows, columns, down[..., None] & across[:, None]

    def weights(
        self, kind: str, radius: float, middle: Tensor, rows: Tensor, columns: Tensor
    ) -> Tensor:
        """At the middle of the squares in some lines."""
        x, y = (
            (k + 0.5) * self.pixel - m[:, None]
            for k, m in zip((columns, rows), middle.T, strict=True)
        )
        return weigh(kind, x[:, None], y[..., None], radius)

    def __call__(self, kind: str, radius: float, middle: Tensor) -> Tensor:
        """For every place: the light of the sum, what is left of it in both halves, their noise as variances, the
        variance that the sky states, that of independent cells, and the share of the sum that is seen: ``(8, N)``."""
        count, out = self.there.shape[-1], []
        sky, b = self.sky, self.sky.bands.index(self.band)
        mean, variance = sky.mean[b, 0].double(), sky.variance[b].double()
        reach = radius * (1.0 if kind == "aperture" else RING[1])
        for some in middle.split(SOME):
            rows, columns, inside = self.stamps(some, reach, self.pixel, count)
            whole = self.weights(kind, radius, some, rows, columns)
            at = rows[..., None], columns[:, None]
            own = whole * self.there[0][at] * inside
            share = own.abs().sum((1, 2)) / whole.abs().sum((1, 2)).clamp(min=1e-9)
            left = (own * self.left[:, *at]).sum((-1, -2)) * self.pixel**2
            noise = (own**2 * self.noise[:, *at]).sum((-1, -2)) * self.pixel**4
            # the same weights on the cells of the sky
            rows, columns, inside = self.stamps(some, reach, self.step, len(mean))
            down, across = (
                ((k + 0.5) * self.step / self.pixel).long().clamp(max=count - 1)
                for k in (rows, columns)
            )
            own = self.weights(kind, radius, some, down, across) * inside
            own = own * self.there[0][down[..., None], across[:, None]] * self.step**2
            stated = _sums.variance_of(
                own, sky._errors(self.band, rows, columns).double()
            )
            at = rows[..., None], columns[:, None]
            alone = (own**2 * variance[at]).sum((1, 2))
            light = (own * mean[at]).sum((1, 2))
            out.append(torch.stack([light, *left, *noise, stated, alone, share]))
        return torch.cat(out, 1)


def places(held: Held, radius: float) -> Tensor:
    """Places ``(N, 2)`` for sums, in arcsec: some at random, and ``MOST`` on sources of each step of brightness, which are
    factors of three."""
    sky, b = held.sky, held.sky.bands.index(held.band)
    light = sky.mean[b, 0] / sky.variance[b].sqrt()
    near = 2 * round(held.fwhm / held.step) + 1
    top = F.max_pool2d(light[None, None], near, 1, near // 2)[0, 0]
    peak = torch.nonzero((light == top) & (light > 3)).flip(1)
    peak = peak[torch.randperm(len(peak), device=peak.device)]
    of = light[peak[:, 1], peak[:, 0]].log().div(math.log(3)).long()
    low, high = radius / held.step, len(light) - radius / held.step
    inside = ((peak + 0.5 > low) & (peak + 0.5 < high)).all(1)
    chosen = [torch.nonzero(inside & (of == k))[:MOST, 0] for k in of.unique()]
    even = torch.rand(2 * MOST, 2, dtype=torch.float64, device=peak.device)
    sources = peak[torch.cat(chosen)] + 0.5 if chosen else even[:0]
    return torch.cat([low + (high - low) * even, sources]) * held.step


def make(a: argparse.Namespace) -> None:
    a.scratch.mkdir(parents=True, exist_ok=True)
    prior = Learned(
        rule=load(a.rule, a.device),
        sure=a.sure and load_sure(a.sure, a.device),
        squares=a.squares and load_squares(a.squares).to(a.device),
    )
    out = []
    for name in a.names.split(","):
        start = time.time()
        about, field = open_field(a.fields / f"{name}.pt", a.scratch, a.device)
        cell = min(f.fwhm for f in field.values()) / SHARP
        size = 20 / 72 * about["size"]
        for number in range(a.many):
            torch.manual_seed(number)
            middle = tuple(size * 0.75 * (k * 2 - 1) for k in (number % 2, number // 2))
            target = square(about, cell, size, middle)
            there = {b: covering(f, target) for b, f in field.items()}
            for given in a.given:
                enough = [b for b, ks in there.items() if len(ks) >= given + 2]
                bands = choose(enough, a.bands)
                if not bands:
                    continue
                count = dict.fromkeys(bands, given)
                made, halves = split(
                    {b: there[b] for b in bands}, count, field, target, number
                )
                checks = {
                    b: Check(field[b], halves[b], target, field[b].one / given**0.5)
                    for b in bands
                    if all(halves[b])
                }
                if not checks:
                    continue
                seen = {
                    b: [field[b].exposures[k] for k in ks] for b, ks in made.items()
                }
                # a sky can only predict exposures whose blur went into its record
                blur = {b: [empty(e) for e in field[b].exposures] for b in made}
                *_, sky = passes(every(made, seen, blur), target, prior)
                held = {b: Held(c, sky, b) for b, c in checks.items()}
                for lead in held:
                    for blurs in RADII:
                        radius = blurs * held[lead].fwhm
                        if radius > min(size / 6, WIDEST * cell):
                            continue
                        at = places(held[lead], radius)
                        rows = [
                            torch.stack([h(kind, radius, at) for h in held.values()])
                            for kind in KINDS
                        ]
                        out.append(
                            {
                                "field": name,
                                "kind": about["kind"],
                                "square": number,
                                "given": given,
                                "lead": lead,
                                "bands": list(held),
                                "radius": radius,
                                "fwhm": [h.fwhm for h in held.values()],
                                "sums": torch.stack(
                                    rows
                                ).cpu(),  # (kind, band, 8, place)
                            }
                        )
        print(
            name, about["kind"], len(out), round(time.time() - start), "s", flush=True
        )
        torch.save(out, a.out)


def judge(a: argparse.Namespace) -> None:
    """The squared errors over the stated ones, in the middle row: one is right. Also the share of the sums whose
    difference from the held-out exposures is within one and two of its own errors, noise included: 68 and 95% if right."""
    groups: dict[tuple, list] = defaultdict(list)
    for path in a.made:
        for e in torch.load(path, weights_only=True):
            for k, kind in enumerate(KINDS):
                for b, band in enumerate(e["bands"]):
                    if band != e["lead"]:
                        continue
                    s = e["sums"][k, b]
                    s = s[:, s[7] >= FULL]
                    of = torch.bucketize(
                        e["sums"][0, b][0] / e["sums"][0, b][5].sqrt(), CLASSES.double()
                    )[e["sums"][k, b][7] >= FULL]
                    blurs = round(e["radius"] / e["fwhm"][b])
                    for c in of.unique():
                        groups[kind, blurs, int(c)].append(s[:, of == c])
    print(
        "sum, radius in blurs, class of brightness, rows, sums; squared error over the stated one, over that of independent cells; "
        "within one, within two"
    )
    for (kind, blurs, c), rows in sorted(groups.items()):
        if len(rows) < a.least:
            continue
        s = torch.cat(rows, 1)
        row = torch.repeat_interleave(
            torch.arange(len(rows)), torch.tensor([r.shape[1] for r in rows])
        )
        _, one, two, *noise, stated, alone, _ = s
        information = 1 / torch.stack(noise)
        found = [
            ratios(v, one * two, information, row).median() for v in (stated, alone)
        ]
        # the mean of both halves, each counted by its information
        total = information.sum(0)
        left = (one * information[0] + two * information[1]) / total
        z = left.abs() / (stated + 1 / total).sqrt()
        cover = [float((z < k).double().mean()) for k in (1, 2)]
        print(
            f"{kind:14s} {blurs:3d} {c} {len(rows):5d} {s.shape[1]:6d}  {found[0]:6.2f} {found[1]:8.2f}  "
            f"{cover[0]:.2f} {cover[1]:.2f}"
        )


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    what = p.add_subparsers(required=True)
    q = what.add_parser("make")
    q.set_defaults(run=make)
    for name in ("fields", "rule", "out", "scratch"):
        q.add_argument(name, type=Path)
    q.add_argument("--sure", type=Path)
    q.add_argument("--squares", type=Path)
    q.add_argument("--names", required=True, help="fields, separated by commas")
    q.add_argument("--given", type=int, nargs="+", default=[1, 3])
    q.add_argument("--many", type=int, default=4, help="squares of a field")
    q.add_argument("--bands", type=int, default=5)
    q.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    q = what.add_parser("judge")
    q.set_defaults(run=judge)
    q.add_argument("made", type=Path, nargs="+")
    q.add_argument("--least", type=int, default=20, help="rows that a line needs")
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
