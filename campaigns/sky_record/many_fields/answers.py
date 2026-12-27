"""How wrong the final sky is, as the sky itself tells: how far a sum of its light answers when the data get more of it.

The exposures enter a record through the sums ``D`` and ``W`` alone, and the logarithm of their likelihood is
``<sky, D> - <sky, W sky> / 2``. So for any prior the mean of all skies that fit the exposures is the gradient of a function
of ``D``, and the covariance of these skies is the derivative of their mean by ``D``. The variance of the mean light of a
square is therefore the change of this light, if ``D`` gets a little more in this square. It needs no simulation and no
truth, and no other exposures. It holds as far as the sky is the mean of what fits, and the noise is as stated.

``collect`` lets squares of 1, 2, 4, 8 ... cells answer, many far apart at once. It keeps what is known of each square,
its answer, and what the sky leaves there in two halves of the exposures that it was not given.

usage: answers.py collect FIELDS_DIR RULE.pt SURE.pt OUT.pt SCRATCH_DIR [--draws 400] [--member 0 --of 6] [--names f002]
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import replace
from typing import NamedTuple

import numpy as np
import torch
from networks import load, load_sure, read
from score import Check, only
from sure import draws, options
from torch import Tensor
from torch.nn import functional as F
from torchsky.experimental.learned import (
    Solved,
    Squares,
    Sure,
    _packaged,
    last_solve,
    settle,
    widths,
)
from torchsky.experimental.record import Record, Sky, gather
from train import CLASSES

LEVELS = 9  # squares of 1 to 256 cells along the side
APART = 1.0  # widths of the blur that a square keeps free around itself
PUSH = (
    0.25,
    0.5,
    1.0,
)  # standard deviations by which the light of a square should answer, one of these for a push
MOST = 80  # squares of a size and a filter in one push
TRIES = 100  # places of each class of brightness that it tries
FULL = 0.75  # share of a square that both halves must see
# of the maps that the last solve leaves: the light, and the weight of the exposures within one blur
LIGHT, WEIGHT = 0, 5


class Final(NamedTuple):
    """The final sky of a record, and all that is known of its cells, in units of the noise."""

    sky: Sky
    known: Tensor  # (B, KNOWN, H, W)
    width: Tensor  # (B,) of the blur, in cells
    unit: Tensor  # (B,)


def finish(solved: Solved, sure: Sure) -> Final:
    mean, known = settle(solved, sure)
    sky, width = replace(solved.final, mean=mean), widths(solved.record).to(known)
    return Final(sky, known, width, solved.seen.unit)


class Asked(NamedTuple):
    """Squares that shall answer, all of one push."""

    level: Tensor
    band: Tensor
    row: Tensor  # in squares of its size
    column: Tensor


def peaks(light: Tensor, width: Tensor) -> Tensor:
    """The cells ``(B, H, W)`` that no other within one width of the blur is brighter than."""
    out = []
    for m, w in zip(light, width.tolist(), strict=True):
        half = max(1, round(w))
        out.append(F.max_pool2d(m[None], 2 * half + 1, 1, half)[0] == m)
    return torch.stack(out)


def ask(pooled: list[Tensor], width: Tensor, shape: tuple[int, int], rng) -> Asked:
    """Squares of all sizes far enough apart, spread evenly over the classes of brightness, and half of them with the peak of
    a source. The largest choose first. Every size and every filter gets the same share of the map."""
    busy = np.zeros(shape, dtype=bool)
    found, peak = [], peaks(pooled[0][:, LIGHT], width)
    tops = pyramid(peak.float()[:, None], len(pooled))
    for level in reversed(range(len(pooled))):
        side, known = 2**level, pooled[level]
        light, weight = known[:, LIGHT], known[:, WEIGHT].clamp(min=0)
        snr = light * (weight * side**2).sqrt() / width[:, None, None]
        kind = torch.bucketize(snr.contiguous(), CLASSES.to(snr))
        kind = (2 * kind + (tops[level][:, 0] > 0)).cpu().numpy()
        for b in rng.permutation(len(kind)):
            free = APART * float(width[b])
            room = busy.size / (side + 2 * free) ** 2 / len(pooled) / len(kind)
            most = min(MOST, int(room + rng.random()))
            some = [np.argwhere(kind[b] == k) for k in range(2 * len(CLASSES) + 2)]
            some = [at[rng.permutation(len(at))[:TRIES]] for at in some if len(at)]
            rng.shuffle(some)
            turns = (at[turn] for turn in range(TRIES) for at in some if turn < len(at))
            for r, c in turns:
                if not most:
                    break
                box = tuple(
                    slice(max(0, int(k * side - free)), int((k + 1) * side + free) + 1)
                    for k in (r, c)
                )
                if not busy[box].any():
                    busy[box] = True
                    found.append((level, b, r, c))
                    most -= 1
    return Asked(*torch.tensor(np.array(found)).T)


def pyramid(maps: Tensor, levels: int) -> list[Tensor]:
    """Means over squares of 1, 2, 4 ... cells, all whole."""
    out = [maps]
    while len(out) < levels and min(out[-1].shape[-2:]) >= 2:
        out.append(F.avg_pool2d(out[-1], 2))
    return out


def collect(a: argparse.Namespace) -> None:
    net, sure = load(a.rule, a.device), load_sure(a.sure, a.device)
    squares, rng = _packaged()[2].to(a.device), np.random.default_rng(a.seed + a.member)
    out, start = [], time.time()
    for draw in draws(a, a.hide):
        target, made = draw.target, draw.made
        exposures, records, finals = draw.exposures(), [], []
        for _ in range(2):
            record = gather(exposures, target, sky=finals[-1].sky if finals else None)
            solved = last_solve(read(net, record), record)
            # the second pass is about the last solve, as a user has it
            finals.append(finish(solved, sure))
            records.append(record)
        for number in a.turns:
            record, base = records[number], finals[number]
            entry = push(record, base, net, sure, squares, rng)
            entry |= halves(draw, base, entry)
            out.append(
                entry
                | {
                    "bands": [str(b) for b in base.sky.bands],
                    "given": [len(made[b]) for b in base.sky.bands],
                    "again": number == 1,
                    "field": draw.name,
                    "draw": draw.number,
                    "width": base.width.float().cpu(),
                    "cell": target.header["CDELT2"] * 3600,
                }
            )
        if draw.number % 10 == 9:
            torch.save(out, a.out)
            passed = round(time.time() - start)
            print(draw.number + 1, "draws", sum(map(size, out)), "answers", passed, "s", flush=True)  # fmt: skip
    torch.save(out, a.out)
    print("done", sum(map(size, out)), "answers", round(time.time() - start), "s")


def size(entry: dict) -> int:
    return len(entry["level"])


def push(record: Record, base: Final, net, sure: Sure, squares: Squares, rng) -> dict:
    """What is known of some squares, and how far each answers to more of its own light."""
    shape = record.target.shape
    known = pyramid(base.known, LEVELS)
    asked = ask(known, base.width, shape, rng)
    level, b, r, c = (k.to(base.known.device) for k in asked)
    places = list(zip(*map(Tensor.tolist, asked), strict=True))
    kept = torch.stack([known[k][i, :, y, x] for k, i, y, x in places])
    boxes = [
        (i, slice(y << k, (y + 1) << k), slice(x << k, (x + 1) << k))
        for k, i, y, x in places
    ]
    top = peaks(base.known[:, LIGHT], base.width)
    side, width = 2.0**level, base.width[b]
    now = squares.both(kept, side, width).sum(1)
    sign = torch.tensor(rng.integers(0, 2, len(level)) * 2.0 - 1).to(now)
    strength = float(rng.choice(PUSH))
    # what no exposure shows cannot answer
    size = strength * sign * (kept[:, WEIGHT] > 0) / now.sqrt()
    more = torch.zeros_like(record.data[:, 0])
    for box, s, n in zip(boxes, size.double().tolist(), side.tolist(), strict=True):
        more[box] = s / n**2 / float(base.unit[box[0]])
    data = record.data.clone()
    data[:, 0] += more
    again = replace(record, data=data)
    mean, _ = settle(last_solve(read(net, again), again), sure)
    moved = mean[:, 0].double() - base.sky.mean[:, 0].double()
    answer = torch.stack([moved[box].mean() for box in boxes]) / base.unit[b].double()
    return {
        "level": level.cpu(),
        "band": b.cpu(),
        "row": r.cpu(),
        "column": c.cpu(),
        "kept": kept.cpu(),
        "peaks": torch.stack([top[box].sum() for box in boxes]).cpu(),
        "now": now.cpu(),
        "answer": (answer / size.double()).float().cpu(),
        "sign": sign.cpu(),
        "push": strength,
    }


def halves(draw, base: Final, entry: dict) -> dict:
    """What the sky leaves in the mean over these squares in two halves of the other exposures, and what each half
    knows of it, in units of the noise."""
    count = size(entry)
    left, information = (torch.full((2, count), math.nan) for _ in range(2))
    target, made = draw.target, draw.made
    step, (height, width) = target.header["CDELT2"] * 3600, target.shape
    for b, parts in draw.halves.items():
        if not all(parts):
            continue
        n = base.sky.bands.index(b)
        noise = draw.field[b].one / max(1, len(made[b])) ** 0.5
        check = Check(draw.field[b], parts, target, noise)
        found, by = check.compare(only(base.sky, b)), check.unit / float(base.unit[n])
        y, x = (
            ((m + 0.5) * check.pixel / step).long().cpu()
            for m in (found["bin"] // check.count, found["bin"] % check.count)
        )
        r, noise = found["left"].cpu() * by, by**2 / found["information"].cpu()
        for level in range(LEVELS):
            mine = torch.nonzero((entry["level"] == level) & (entry["band"] == n))[:, 0]
            if not len(mine):
                continue
            side = 2**level
            down, across = -(-height // side), -(-width // side)
            at = y // side * across + x // side
            seen = torch.bincount(at, minlength=down * across)
            total, spread = (
                m.new_zeros(2, down * across).index_add_(1, at, m) for m in (r, noise)
            )
            enough = seen >= FULL * max(1.0, (side * step / check.pixel) ** 2)
            where = entry["row"][mine] * across + entry["column"][mine]
            mean, known = total / seen, seen**2 / spread
            left[:, mine] = torch.where(enough, mean, math.nan)[:, where].float()
            information[:, mine] = torch.where(enough, known, math.nan)[
                :, where
            ].float()
    return {"halves": left, "information": information}


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    what = p.add_subparsers(required=True)
    q = what.add_parser("collect")
    q.set_defaults(run=collect)
    options(q, "fields", "rule", "sure", "out", "scratch")
    q.add_argument("--hide", action="store_true", help="some filters get no exposure")
    q.add_argument(
        "--turns",
        type=int,
        nargs="+",
        default=[1, 1, 1, 0],
        help="the passes that answer",
    )
    a = p.parse_args()
    if "scratch" in a:
        a.scratch.mkdir(parents=True, exist_ok=True)
    a.run(a)


if __name__ == "__main__":
    main()
