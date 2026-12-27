"""The last step to the final sky: a small network that says how much of the last solve to take.

It learns from the product of what a sky leaves in two halves of the exposures that it was not given. The expectation of
this product is the squared error of the sky. What the final sky leaves is what the rule's sky leaves, less the share taken
of what the solve changes.

While it learns, the network also says how wrong the solve is. Without this the brightest places, which have the largest
errors, would set the share everywhere. The error of the final sky is a matter of ``answers.py`` and ``sums.py``.

The places come from the training fields, each field in its turn. They are spread evenly over the classes of brightness,
by what the solve shows there. A choice by the light that the other exposures have would teach a wrong error: it knows
more than the final sky.

usage: sure.py collect FIELDS_DIR RULE.pt ROWS.pt SCRATCH_DIR [--draws 400] [--member 0 --of 6] [--dev f002,f053]
       sure.py learn OUT.pt ROWS.pt [ROWS.pt ...]
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from filters import FILTERS
from law import surprise, teach
from networks import load, read
from score import (
    SHARP,
    Check,
    Filter,
    choose,
    covering,
    empty,
    only,
    open_field,
    split,
    square,
)
from torch import Tensor, nn
from torchsky.experimental.learned import NUMBERS, Sure, evidence, last_solve, numbers
from torchsky.experimental.record import Exposure, gather
from torchsky.map import Target
from train import CLASSES, some

SIZE = 1 / 6  # side of a square over that of its field
MOST = 1000  # pixels of a class that a filter of a draw gives
STEPS = 4000
ROWS, PER_ROW = 24, 200  # that a class gives to a step, and pixels that a row gives
ALIKE = 6  # pixels in one blur


class Taught(Sure):
    """The network as it learns, with the error of the last solve as a second number."""

    def __init__(self, hidden: int) -> None:
        super().__init__(hidden)
        width = self.net[-1].in_features
        self.net[-1] = nn.Linear(width, 2)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 0.0)
        with torch.no_grad():
            self.net[-1].bias[0] = -2.0  # it starts near the rule's sky

    def both(self, x: Tensor, least: Tensor) -> tuple[Tensor, Tensor]:
        """The shares, and the errors of the solve. ``least`` is the one that it leaves by formula."""
        share, more = self.net(x).unbind(1)
        return torch.sigmoid(share), least * torch.exp(2.5 * torch.tanh(more / 5))


class Drawn(NamedTuple):
    """A square of a training field: the exposures of some filters that make its sky, and two halves of the others that
    check it."""

    name: str  # of the field
    number: int
    field: dict[str, Filter]
    target: Target
    made: dict[str, list[int]]
    halves: dict[str, tuple[list[int], list[int]]]

    def exposures(self) -> list[Exposure]:
        """Those that make the sky. All others leave their blur, so that the sky can predict them."""
        given = [self.field[b].exposures[k] for b, ks in self.made.items() for k in ks]
        return given + [empty(e) for b in self.made for e in self.field[b].exposures]


def draws(a: argparse.Namespace, hide: bool = False) -> Iterator[Drawn]:
    """Squares of the training fields, four of each field in its turn. Up to five filters have at least one exposure each
    that makes the sky. With ``hide``, some of them have none, but never all."""
    rng, least = np.random.default_rng(a.seed), 1 + hide
    chosen = list(filter(None, a.names.split(",")))
    mine = chosen or some(a.fields, set(a.dev.split(",")))[a.member :: a.of]
    for number in range(a.draws):
        if number % 4 == 0:  # opening a field takes longer than a square
            name = mine[number // 4 % len(mine)]
            about, field = open_field(a.fields / f"{name}.pt", a.scratch, a.device)
        size = SIZE * about["size"]
        middle = tuple(rng.uniform(-0.5, 0.5, 2) * (about["size"] - size))
        spot = square(about, 0.1, size, middle)
        there = {b: covering(f, spot) for b, f in field.items()}
        names = choose([b for b, ks in there.items() if len(ks) > 2], 5)
        if len(names) < least:
            continue
        count = int(rng.integers(least, len(names) + 1))
        names = sorted(
            rng.choice(names, count, replace=False), key=lambda b: FILTERS[b][0]
        )
        cell = min(field[b].fwhm for b in names) / SHARP
        if a.finer > 1 and rng.random() < 1 / 3:
            cell /= rng.uniform(1, a.finer)
        target = square(about, cell, size, middle)
        given = {b: int(rng.integers(1, len(there[b]) - 1)) for b in names}
        if hide:
            hidden = rng.choice(names, int(rng.integers(1, count)), replace=False)
            given |= dict.fromkeys(hidden, 0)
        made, halves = split(
            {b: there[b] for b in names}, given, field, target, int(rng.integers(2**31))
        )
        yield Drawn(name, number, field, target, made, halves)


def cells_of(check: Check, bins: Tensor, target: Target) -> Tensor:
    """The flat cells of the target on which the middles of some pixels of a check lie."""
    step = target.header["CDELT2"] * 3600
    y, x = (
        ((m + 0.5) * check.pixel / step).long().clamp(max=target.shape[0] - 1)
        for m in (bins // check.count, bins % check.count)
    )
    return y * target.shape[1] + x


def collect(a: argparse.Namespace) -> None:
    net, rows, start = load(a.rule, a.device), [], time.time()
    for draw in draws(a):
        field, target, made = draw.field, draw.target, draw.made
        checks = {
            b: Check(field[b], halves, target, field[b].one / len(made[b]) ** 0.5)
            for b, halves in draw.halves.items()
            if all(halves)
        }
        if not checks:
            continue
        exposures = draw.exposures()
        passes, sky = [], None
        for _ in range(2):
            record = gather(exposures, target, sky=sky)
            passes.append(solved := last_solve(read(net, record), record))
            sky = solved.final
        for b, c in checks.items():
            n = sky.bands.index(b)
            scale = [c.unit / float(s.seen.unit[n]) for s in passes]  # to its own unit
            rule = [c.compare(only(s.first, b)) for s in passes]
            solve = [c.compare(only(s.final, b)) for s in passes]
            where = cells_of(c, solve[0]["bin"], target)
            maps = []
            for s in passes:
                said, hidden = evidence(s, n), s.seen.hidden[n].float()
                told = torch.cat([numbers(said), hidden]).flatten(1)[:, where]
                least = said.left + (0.005 * said.solve) ** 2
                maps.append(
                    (told.T, *(m.flatten()[where].sqrt() for m in (said.told, least)))
                )
            shown = solve[0]["kept"] * scale[0]
            kind = torch.bucketize(shown, CLASSES.to(shown))
            for k in range(6):
                all_ = torch.nonzero(kind == k)[:, 0]
                if not len(all_):
                    continue
                pick = all_[torch.randperm(len(all_), device=all_.device)[:MOST]]
                for number, by in enumerate(scale):
                    told, before, least = (m[pick] for m in maps[number])
                    left = {
                        "rule": rule[number]["left"][:, pick] * by,
                        "solve": solve[number]["left"][:, pick] * by,
                        "information": solve[number]["information"][:, pick] / by**2,
                    }
                    rows.append(
                        {k: v.float().cpu() for k, v in left.items()}
                        | {
                            "told": told.half().cpu(),
                            "before": before.cpu(),
                            "least": least.cpu(),
                            "class": k,
                            "of": len(all_),
                            "pass": number,
                            "field": draw.name,
                            "band": str(b),
                            "given": len(made[b]),
                            "draw": draw.number,
                        }
                    )
        if draw.number % 20 == 19:
            keep(rows, a.out, draw.number + 1, start)
    keep(rows, a.out, a.draws, start)


def keep(rows: list[dict], out: Path, count: int, start: float) -> None:
    """Write the rows of so many draws, and say so."""
    torch.save(rows, out)
    pixels, passed = sum(r["rule"].shape[-1] for r in rows), time.time() - start
    print(count, "draws", pixels, "pixels", round(passed), "s", flush=True)


def learn(a: argparse.Namespace) -> None:
    """A row of examples is one filter and class of brightness in one draw, see ``law.py``."""
    torch.manual_seed(0)
    rows = [r for p in a.rows for r in torch.load(p, weights_only=True)]
    told, before, least = (
        torch.cat([r[k] for r in rows]) for k in ("told", "before", "least")
    )
    rule, solve, information = (
        torch.cat([r[k] for r in rows], 1) for k in ("rule", "solve", "information")
    )
    size = torch.tensor([len(r["least"]) for r in rows])
    first = size.cumsum(0) - size
    # pixels within one blur share their error: this many of a row tell something of their own
    whole = torch.tensor([r["of"] for r in rows])
    own = size / (1 + (ALIKE - 1) * size / whole)
    kinds = torch.tensor([r["class"] for r in rows])
    classes = [torch.nonzero(kinds == k)[:, 0] for k in range(6)]
    assert all(len(c) > ROWS for c in classes), "too few examples in a class"
    net = Taught(told.shape[1] - NUMBERS)
    lines = torch.arange(6 * ROWS)

    def loss(log_shape: Tensor) -> Tensor:
        line = torch.cat([c[torch.randint(len(c), (ROWS,))] for c in classes])
        pick = torch.rand(len(line), PER_ROW) * size[line][:, None]
        pick = (first[line][:, None] + pick.long()).flatten()
        share, after = net.both(told[pick].float(), least[pick])
        error2 = torch.lerp(rule[:, pick], solve[:, pick], share).prod(0)
        # only the light teaches the share, not the error that is stated
        v = torch.lerp(before[pick], after, share.detach()).square()
        return surprise(
            v,
            error2,
            information[:, pick],
            (own[line] / PER_ROW).repeat_interleave(PER_ROW),
            lines.repeat_interleave(PER_ROW),
            log_shape.repeat_interleave(ROWS),
        )

    shapes = teach(net, 6, STEPS, loss)
    print("shapes", " ".join(f"{v:.2f}" for v in shapes))
    torch.save({"hidden": told.shape[1] - NUMBERS, "net": net.state_dict()}, a.out)
    with torch.no_grad():
        parts = zip(told.split(1 << 18), least.split(1 << 18), strict=True)
        share, after = (
            torch.cat(m)
            for m in zip(*(net.both(t.float(), v) for t, v in parts), strict=True)
        )
    stated = torch.lerp(before, after, share).square()
    final = torch.lerp(rule, solve, share).prod(0)
    weight = 1 / (1 / information + stated).prod(0)
    row = torch.repeat_interleave(torch.arange(len(rows)), size)

    def show(name: str, values: Tensor) -> None:
        """In the middle of the rows of each class."""
        up, down = (
            torch.zeros(len(rows), dtype=torch.float64).index_add_(0, row, x.double())
            for x in (weight * values, weight)
        )
        found = (float((up / down)[c].median()) for c in classes)
        print(f"{name:32s}", " ".join(f"{v:9.3g}" for v in found))

    show("share taken", share)
    show("squared error: rule", rule.prod(0))
    show("squared error: last solve", solve.prod(0))
    show("squared error: final", final)
    show("stated: rule", before.square())
    show("stated: last solve, by formula", least.square())
    show("stated: final", stated)


def options(p: argparse.ArgumentParser, *paths: str) -> None:
    """What a collection needs to be told."""
    for name in paths:
        p.add_argument(name, type=Path)
    p.add_argument("--draws", type=int, default=400)
    p.add_argument("--member", type=int, default=0, help="which share of the fields")
    p.add_argument("--of", type=int, default=1, help="number of shares")
    p.add_argument("--dev", default="", help="fields to leave out, as in train.py")
    p.add_argument("--names", default="", help="these fields, whatever they are for")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--finer",
        type=float,
        default=1.0,
        help="a third of the squares have cells up to so many times finer",
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    what = p.add_subparsers(required=True)
    q = what.add_parser("collect")
    q.set_defaults(run=collect)
    options(q, "fields", "rule", "out", "scratch")
    q = what.add_parser("learn")
    q.set_defaults(run=learn)
    q.add_argument("out", type=Path)
    q.add_argument("rows", type=Path, nargs="+")
    a = p.parse_args()
    if "scratch" in a:
        a.scratch.mkdir(parents=True, exist_ok=True)
    a.run(a)


if __name__ == "__main__":
    main()
