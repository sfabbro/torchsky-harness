"""The last step to the final sky: a small network that says how much of the last solve to take, and how wrong the solve is.

It learns from the product of what a sky leaves in two halves of the exposures that it was not given. The expectation of
this product is the squared error of the sky. What the final sky leaves is what the rule's sky leaves, less the share taken
of what the solve changes. Its error goes from the one that the rule states to that of the solve in the same way.

The places come from the training fields, each field in its turn. They are spread evenly over the classes of brightness,
by what the solve shows there. A choice by the light that the other exposures have would teach a wrong error: it knows
more than the final sky.

usage: sure.py collect FIELDS_DIR RULE.pt ROWS.pt SCRATCH_DIR [--draws 400] [--member 0 --of 6] [--dev f002,f053]
       sure.py learn OUT.pt ROWS.pt [ROWS.pt ...]
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from filters import FILTERS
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
from torch import Tensor
from torchsky.experimental.learned import NUMBERS, Sure, evidence, last_solve
from torchsky.experimental.record import Exposure, gather
from torchsky.map import Target
from train import CLASSES, some

SIZE = 1 / 6  # side of a square over that of its field
MOST = 1000  # pixels of a class that a filter of a draw gives
STEPS = 4000
ROWS, PER_ROW = 24, 200  # that a class gives to a step, and pixels that a row gives
ALIKE = 6  # pixels in one blur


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
            passes.append(last_solve(read(net, record), record))
            sky = passes[-1].final
        for b, c in checks.items():
            n = sky.bands.index(b)
            scale = [c.unit / float(s.seen.unit[n]) for s in passes]  # to its own unit
            rule = [c.compare(only(s.first, b)) for s in passes]
            solve = [c.compare(only(s.final, b)) for s in passes]
            where = cells_of(c, solve[0]["bin"], target)
            shown = solve[0]["kept"] * scale[0]
            kind = torch.bucketize(shown, CLASSES.to(shown))
            for k in range(6):
                all_ = torch.nonzero(kind == k)[:, 0]
                if not len(all_):
                    continue
                pick = all_[torch.randperm(len(all_), device=all_.device)[:MOST]]
                for number, by in enumerate(scale):
                    told, before, least = evidence(passes[number], n, where[pick])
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
    """Some fields are far harder than the others, and nothing that the network is told gives them away. If all pixels
    counted alike, these few would set the error that is stated everywhere. So the error of every row of examples (one
    filter and class of brightness in one draw) is the stated one times a factor of its own. The inverse of its square
    has a gamma law with the mean one, whose shape is learned for every class, and is integrated out. What is stated is
    then the error in a usual field."""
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
    net, shape = Sure(told.shape[1] - NUMBERS), torch.zeros(6, requires_grad=True)
    opt = torch.optim.AdamW(
        [
            {"params": net.parameters(), "top": 3e-3, "weight_decay": 1e-4},
            {"params": [shape], "top": 3e-2, "weight_decay": 0.0},
        ]
    )
    state = net.state_dict() | {"shape": shape.data}
    mean = {k: v.clone() for k, v in state.items()}
    for step in range(STEPS):
        some = torch.cat([c[torch.randint(len(c), (ROWS,))] for c in classes])
        pick = torch.rand(len(some), PER_ROW) * size[some][:, None]
        pick = (first[some][:, None] + pick.long()).flatten()
        share, after = net(told[pick].float(), least[pick])
        error2 = torch.lerp(rule[:, pick], solve[:, pick], share).prod(0)
        # only the light teaches the share, not the error that is stated
        v = torch.lerp(before[pick], after, share.detach()).square()
        # a product is as noisy as (1 / w1 + v) (1 / w2 + v) says
        t = information[:, pick] * v.detach()
        counts = (t / (1 + t)).prod(0).view(-1, PER_ROW)
        counts = counts * (own[some] / PER_ROW)[:, None]
        n = counts.sum(1)
        log_v, square = (
            (counts * x.view(-1, PER_ROW)).sum(1) for x in (torch.log(v), error2 / v)
        )
        s = torch.exp(shape).repeat_interleave(ROWS)
        # a square without noise is positive, a product of two halves need not be
        left = torch.log((s + square / 2).clamp(min=s / 10))
        loss = log_v / 2 - s * torch.log(s) + (s + n / 2) * left
        loss = loss + torch.lgamma(s) - torch.lgamma(s + n / 2)
        loss = (loss / (1 + n / 2)).mean()
        rate = 0.02 + 0.49 * (1 + math.cos(math.pi * step / STEPS))
        for g in opt.param_groups:
            g["lr"] = g["top"] * min(1, step / 50) * rate
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        for k, x in state.items():
            mean[k].lerp_(x, max(0.01, 1 / (step + 1)))
    print("shapes", " ".join(f"{v:.2f}" for v in torch.exp(mean.pop("shape"))))
    net.load_state_dict(mean)
    torch.save({"hidden": told.shape[1] - NUMBERS, "net": mean}, a.out)
    with torch.no_grad():
        parts = zip(told.split(1 << 18), least.split(1 << 18), strict=True)
        share, after = (
            torch.cat(m)
            for m in zip(*(net(t.float(), v) for t, v in parts), strict=True)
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
