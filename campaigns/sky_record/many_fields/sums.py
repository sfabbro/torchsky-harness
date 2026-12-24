"""The error of anything that is summed up from the final sky.

Neighbouring cells of a sky share their errors, so the error of a sum does not follow from those of its cells. A small
network, ``Squares``, says how wrong the mean light of a block of 2, 4, 8 ... cells is. It is the same network for blocks of
all sizes, for all filters and telescopes. From its answers for all sizes follows the error of any other sum.

It learns, as ``sure.py`` does, from the product of what a sky leaves in two halves of the exposures that it was not given,
here in the mean over each block. The expectation of this product is the squared error of the mean.

``sure.py collect`` and ``hidden.py collect`` write the examples, and every filter of a draw brings the same blocks. So
they also hold how far the errors of two filters agree.

usage: sums.py learn OUT.pt BLOCKS.pt [BLOCKS.pt ...]
       sums.py judge SQUARES.pt BLOCKS.pt [BLOCKS.pt ...]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import torch
from law import factor, surprise, teach
from networks import load_squares
from score import Check, only
from torch import Tensor
from torch.nn import functional as F
from torchsky.experimental.learned import Solved, Squares
from torchsky.experimental.record import Sky
from train import CLASSES

if TYPE_CHECKING:
    from sure import Drawn

LEVELS = 9  # the blocks have up to so many times twice the side of a cell
MOST = 24  # blocks of a class of brightness that a size gives in a draw
FULL = 0.75  # share of a block that both halves must see
# what an example holds of a block: the means of its cells in the final sky
KEPT = "light", "variance", "weight"
STEPS, ROWS = 3000, 12  # rows that every size and class of brightness gives to a step
EDGES = 0.75, 1.5, 3.0, 6.0, 12.0, 24.0  # sides of blocks in blurs, for ``judge``


def cells(solved: Solved, sky: Sky, b: int) -> Tensor:
    """What ``KEPT`` names, as maps ``(3, H, W)`` of band ``b``, in units of the noise that the rule knows."""
    unit, weight = solved.seen.unit[b], solved.record.weight[b, 0, 0].clamp(min=0)
    maps = sky.mean[b, 0] / unit, sky.variance[b] / unit**2, weight * unit**2
    return torch.stack(maps).float()


def blocks(
    draw: Drawn, solved: Solved, sky: Sky, checks: dict[str, Check]
) -> list[dict]:
    """Examples from one draw: blocks of every size, spread evenly over the classes of brightness in one of the filters.
    For every filter that has a check they hold what is known of a block, and what the final ``sky`` leaves there, as the
    mean over the pixels of each half."""
    names = [b for b in sky.bands if b in checks]
    device, (height, width) = sky.mean.device, sky.target.shape
    step = sky.target.header["CDELT2"] * 3600
    known, left = [], []
    for b in names:
        n, c = sky.bands.index(b), checks[b]
        known.append(cells(solved, sky, n))
        found, by = c.compare(only(sky, b)), c.unit / float(solved.seen.unit[n])
        y, x = (
            ((m + 0.5) * c.pixel / step).long()
            for m in (found["bin"] // c.count, found["bin"] % c.count)
        )
        left.append(
            (y, x, found["left"] * by, by**2 / found["information"], c.pixel / step)
        )
    seen = [k for k, b in enumerate(names) if draw.made[b]]
    if not seen:
        return []
    lead = seen[int(torch.randint(len(seen), ()))]
    out = []
    for level in range(1, LEVELS + 1):
        side = 2**level
        down, across = height // side, width // side
        if not down * across:
            break
        parts = []
        for y, x, r, noise, pixel in left:
            inside = (y < down * side) & (x < across * side)
            at = (y // side * across + x // side)[inside]
            count = torch.bincount(at, minlength=down * across)
            total, spread = (
                m.new_zeros(2, down * across).index_add_(1, at, m[:, inside])
                for m in (r, noise)
            )
            enough = count >= FULL * max(1.0, (side / pixel) ** 2)
            parts.append((total / count, count**2 / spread, enough))
        pooled = [F.avg_pool2d(m[None], side)[0].flatten(1) for m in known]
        light, _, weight = pooled[lead]
        there = torch.stack([p[2] for p in parts]).any(0) & parts[lead][2]
        kind = torch.bucketize(light * (weight * side**2).sqrt(), CLASSES.to(light))
        pick = []
        for k in range(len(CLASSES) + 1):
            all_ = torch.nonzero(there & (kind == k))[:, 0]
            pick.append(all_[torch.randperm(len(all_), device=device)[:MOST]])
        pick = torch.cat(pick)
        if not len(pick):
            continue
        maps = {
            "kept": torch.stack([p[:, pick] for p in pooled]).float(),
            "left": torch.stack([p[0][:, pick] for p in parts]).float(),
            "information": torch.stack([p[1][:, pick] for p in parts]).float(),
            "enough": torch.stack([p[2][pick] for p in parts]),
            "at": pick,  # row by row through the map
        }
        out.append(
            {k: v.cpu() for k, v in maps.items()}
            | {
                "side": side,
                "fwhm": [checks[b].fwhm / step for b in names],
                "bands": [str(b) for b in names],
                "given": [len(draw.made[b]) for b in names],
                "lead": lead,
                "again": solved.record.about is not None,
                "field": draw.name,
                "draw": draw.number,
            }
        )
    return out


class Examples(NamedTuple):
    """Blocks, sorted by their row: one filter, size and class of brightness in one draw."""

    known: tuple[Tensor, ...]  # what ``Squares`` is told
    error2: Tensor
    information: Tensor
    first: Tensor  # of each row
    count: Tensor
    kind: Tensor  # of each row: its size and class of brightness
    about: list[tuple]  # of each row: field, filter, exposures, side over blur, class

    def rows(self) -> Tensor:
        """The row of every block."""
        return torch.repeat_interleave(torch.arange(len(self.count)), self.count)


def examples(paths: list[Path], last: bool = False) -> Examples:
    """All blocks of these files that both halves see, or only those of the last pass."""
    parts, count, kind, about = [], [], [], []
    for entry in (e for p in paths for e in torch.load(p, weights_only=True)):
        if last and not entry["again"]:
            continue
        side, fwhm = entry["side"], torch.tensor(entry["fwhm"])[:, None]
        light, variance, weight = entry["kept"].unbind(1)
        size = (side / fwhm).expand_as(light)
        known = size, light, variance, weight * side**2
        plain = Squares.numbers(*known)[1]
        of = torch.bucketize(light / plain.sqrt(), CLASSES)
        error2 = entry["left"].prod(1)
        for n, band in enumerate(entry["bands"]):
            for k in range(len(CLASSES) + 1):
                on = torch.nonzero(entry["enough"][n] & (of[n] == k))[:, 0]
                if not len(on):
                    continue
                row = [m[n][on] for m in (*known, error2)]
                parts.append([*row, entry["information"][n][:, on]])
                count.append(len(on))
                kind.append((int(math.log2(side)) - 1) * (len(CLASSES) + 1) + k)
                about.append(
                    (entry["field"], band, entry["given"][n], float(size[n, 0]), k)
                )
    *maps, information = zip(*parts, strict=True)
    *known, error2 = (torch.cat(m) for m in maps)
    count = torch.tensor(count)
    return Examples(
        tuple(known),
        error2,
        torch.cat(information, 1),
        count.cumsum(0) - count,
        count,
        torch.tensor(kind),
        about,
    )


def learn(a: argparse.Namespace) -> None:
    """A row of examples is one filter, size and class of brightness in one draw, see ``law.py``."""
    torch.manual_seed(0)
    e, net = examples(a.blocks), Squares()
    told = net.numbers(*e.known)[0]
    net.middle.copy_(told.mean(0))
    net.spread.copy_(told.std(0))
    kinds = [torch.nonzero(e.kind == k)[:, 0] for k in e.kind.unique()]
    kinds = [k for k in kinds if len(k) >= 4 * ROWS]

    def loss(shape: Tensor) -> Tensor:
        line = torch.cat([k[torch.randint(len(k), (ROWS,))] for k in kinds])
        count = e.count[line]
        row = torch.repeat_interleave(torch.arange(len(line)), count)
        pick = (e.first[line] - count.cumsum(0) + count)[row] + torch.arange(len(row))
        return surprise(
            net(*(m[pick] for m in e.known)),
            e.error2[pick],
            e.information[:, pick],
            1.0,
            row,
            shape.repeat_interleave(ROWS),
        )

    shapes = teach(net, len(kinds), a.steps, loss)
    print("shapes", " ".join(f"{v:.2f}" for v in shapes))
    torch.save(net.state_dict(), a.out)


def judge(a: argparse.Namespace) -> None:
    """The factor that the stated variances would need, see ``law.factor``: one is right. For the network, for its plain
    formula, and if the error of all cells of a block were one and the same."""
    net, e = load_squares(a.squares), examples(a.blocks, last=True)
    with torch.no_grad():
        stated = {"network": net(*e.known)}
    stated |= {"plain formula": net.numbers(*e.known)[1], "one error": e.known[2]}
    size, kind = (torch.tensor([row[k] for row in e.about]) for k in (3, 4))
    at, row = torch.bucketize(size, torch.tensor(EDGES)), e.rows()
    print("side in blurs, class of brightness, rows;", *(f"{k}," for k in stated))
    for n in range(len(EDGES) + 1):
        for some in ((0,), (1, 2), (3,), (4, 5)):
            mine = (at == n) & torch.isin(kind, torch.tensor(some))
            if mine.sum() < a.least:
                continue
            on = torch.nonzero(mine[row])[:, 0]
            here = row[on].unique(return_inverse=True)[1]
            found = [
                factor(v[on], e.error2[on], e.information[:, on], here)
                for v in stated.values()
            ]
            low, high = (0.0, *EDGES)[n], (*EDGES, math.inf)[n]
            print(f"{low:5g} to {high:<4g} {some!s:7s} {int(mine.sum()):5d}", end=" ")
            print(*(f"{f:9.2f}" for f in found))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    what = p.add_subparsers(required=True)
    q = what.add_parser("learn")
    q.set_defaults(run=learn)
    q.add_argument("out", type=Path)
    q.add_argument("blocks", type=Path, nargs="+")
    q.add_argument("--steps", type=int, default=STEPS)
    q = what.add_parser("judge")
    q.set_defaults(run=judge)
    q.add_argument("squares", type=Path)
    q.add_argument("blocks", type=Path, nargs="+")
    q.add_argument("--least", type=int, default=60, help="rows that a line needs")
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
