"""The error of anything that is summed up from the final sky.

Neighbouring cells of a sky share their errors, so the error of a sum does not follow from those of its cells. A small
network, ``Squares``, says how wrong the mean light of a square of 1, 2, 4 ... cells is. It is the same network for squares of
all sizes, for all filters and telescopes. From its answers for all sizes follows the error of any other sum.

It learns from the squares that ``answers.py`` has kept, and states two variances. The first is what the noise and the prior
leave open, which is how far the sky answers to a little more light in the square. The second is all that is wrong beside
this. It shows in two halves of the exposures that the sky was not given: the product of what the sky leaves in the means over
both is the squared error of the mean. Most cells of a filter without exposures are far too faint for this test. Their error
is the one that the rule states itself, since it has learned it from very many exposures that it had to predict.

usage: sums.py learn OUT.pt ANSWERS.pt [ANSWERS.pt ...] [--leave-out 5]
       sums.py judge SQUARES.pt ANSWERS.pt [ANSWERS.pt ...] [--leave-out 5]

With ``--leave-out N`` every Nth field does not teach, and ``judge`` reads only these.
"""

from __future__ import annotations

import argparse
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import torch
from law import ratios, surprise, teach
from networks import load_squares
from torch import Tensor
from torchsky.experimental.learned import Squares
from train import CLASSES

STEPS, WIDTH = 7000, 48
ROWS, MOST = (
    24,
    48,
)  # rows that a size and class of brightness gives to a step, and squares of one row
BATCH = 8192  # squares of a step whose answer teaches
FIELDS = 5  # at least, that ``judge`` needs
SIZES = 0.4, 0.8, 1.5, 3.0, 6.0, 12.0  # edges, sides of squares in widths of the blur
CAMERAS = (
    "Euclid VIS",
    "Euclid",
    "NIRCam short",
    "NIRCam long",
    "ACS",
    "UVIS",
    "IR",
    "MegaCam",
    "WISE",
)
LEAST = 0.03  # an answer counts at least as so many times the plain formula


def camera(band: str) -> str:
    """What took the exposures of a filter, as far as the errors differ."""
    if band[0] == "F" and band[1].isdigit():
        return "NIRCam short" if int(band[1:4]) < 220 else "NIRCam long"
    return band if band == "Euclid VIS" else band.split()[0]


class Examples(NamedTuple):
    """Squares of all sizes, in units of the noise that the rule knows."""

    known: Tensor  # (N, 7), see ``torchsky.experimental.learned.settle``
    side: Tensor  # in cells
    width: Tensor  # of the blur
    answer: Tensor  # of the sky to more light, not finite where no exposure is
    error2: Tensor  # the product of what is left in the two halves, not finite where one does not see the square
    information: Tensor  # (N, 2), of both
    peak: Tensor  # whether it holds the peak of a source
    size: Tensor  # which of ``SIZES``
    bright: Tensor  # which of ``CLASSES``
    camera: Tensor  # a number for each of ``CAMERAS``
    field: Tensor  # a number for each

    @property
    def seen(self) -> Tensor:
        return self.known[:, 5] > 0

    def take(self, which: Tensor) -> Examples:
        """Some of them."""
        return Examples(*(m[which] for m in self))


def examples(paths: list[Path], keep: Callable[[str], bool]) -> Examples:
    """From the files of ``answers.py``, of the fields whose name ``keep`` accepts."""
    parts, names = [], {}
    for entry in (e for p in paths for e in torch.load(p, weights_only=True)):
        if not keep(entry["field"]):
            continue
        band, known, side = entry["band"], entry["kept"].float(), 2.0 ** entry["level"]
        width = entry["width"][band].float()
        snr = known[:, 0] * known[:, 5].clamp(min=0).sqrt() * side / width
        cameras = [CAMERAS.index(camera(b)) for b in entry["bands"]]
        e = Examples(
            known,
            side.float(),
            width,
            entry["answer"].float(),
            entry["halves"].prod(0).float(),
            entry["information"].T.float(),
            entry["peaks"] > 0,
            torch.bucketize(side / width, torch.tensor(SIZES)),
            torch.bucketize(snr, CLASSES.to(snr)),
            torch.tensor(cameras)[band],
            torch.full_like(band, names.setdefault(entry["field"], len(names))),
        )
        parts.append(e.take(torch.isfinite(known).all(1) & (entry["now"] > 0)))
    return Examples(*map(torch.cat, zip(*parts, strict=True)))


def rows_of(e: Examples, *more: Tensor) -> Tensor:
    """A number for all squares that agree in all of these."""
    return torch.stack([m.long() for m in (e.seen, *more)]).unique(dim=1, return_inverse=True)[1]  # fmt: skip


def learn(a: argparse.Namespace) -> None:
    e, net = (
        examples(a.answers, lambda field: not left_out(field, a.leave_out)),
        Squares(WIDTH),
    )
    asked, plain = net.numbers(e.known, e.side, e.width)
    net.middle, net.spread = asked.mean(0), asked.std(0) + 1e-3
    net.net[-1].bias.data = torch.tensor([0.0, -2.0])

    def stated(some: Tensor) -> Tensor:
        return net.both(e.known[some], e.side[some], e.width[some])

    # every size, class and telescope has its share of the answers, and peaks of sources theirs
    good = e.seen & torch.isfinite(e.answer)
    pool = torch.nonzero(good)[:, 0]
    group = rows_of(e, e.camera, e.bright, e.size, e.peak)[pool]
    weight = torch.bincount(group).clamp(min=30)[group].float().rsqrt()
    target = torch.maximum(e.answer, LEAST * plain)
    unseen = torch.nonzero(~e.seen)[:, 0]
    # the squares that both halves see, sorted by their row: one telescope, size and class of brightness in one field
    both = torch.nonzero(
        torch.isfinite(e.error2) & torch.isfinite(e.information).all(1)
    )[:, 0]
    row = rows_of(e, e.camera, e.bright, e.size, e.field)[both]
    order = torch.argsort(row, stable=True)
    both, count = both[order], torch.bincount(row)
    first = count.cumsum(0) - count
    group = rows_of(e, e.bright, e.size)[both[first]]
    groups = [torch.nonzero(group == g)[:, 0] for g in group.unique()]
    groups = [g for g in groups if len(g) >= ROWS]

    def loss(log_shapes: Tensor) -> Tensor:
        # the likelihood of an answer whose scatter is as large as the variance itself
        some = pool[torch.multinomial(weight, BATCH, replacement=True)]
        open_ = stated(some)[:, 0]
        first_part = (open_.log() + target[some] / open_).mean()
        # what the halves show beyond that
        line = torch.cat([g[torch.randint(len(g), (ROWS,))] for g in groups])
        number = count[line].clamp(max=MOST)
        of = torch.repeat_interleave(torch.arange(len(line)), number)
        step = torch.arange(len(of)) - (number.cumsum(0) - number)[of]
        many = count[line][of]
        step = torch.where(many > MOST, (torch.rand(len(of)) * many).long(), step)
        some = both[first[line][of] + step]
        known, more = stated(some).T
        variance = torch.where(e.seen[some], known.detach(), known) + more
        shapes = log_shapes.clamp(-2, 4).repeat_interleave(ROWS)
        second = surprise(
            variance, e.error2[some], e.information[some].T, 1.0, of, shapes
        )
        # one cell without exposures: the error that the rule states
        some = unseen[torch.randint(len(unseen), (BATCH // 4,))]
        one = net.both(e.known[some], torch.ones(len(some)), e.width[some]).sum(1)
        apart = one.log() - e.known[some, 3].log()
        return first_part + second + apart.square().mean()

    shapes = teach(net, len(groups), a.steps, loss)
    torch.save(net.state_dict(), a.squares)
    print(
        "squares",
        len(e.side),
        "fields",
        len(e.field.unique()),
        "shapes",
        *(f"{s:.2f}" for s in shapes.tolist()),
    )


def judge(a: argparse.Namespace) -> None:
    """The squared error over the stated one, field by field. One is right."""
    net = load_squares(a.squares)
    e = examples(
        a.answers, lambda field: not a.leave_out or left_out(field, a.leave_out)
    )
    with torch.no_grad():
        stated = net.both(e.known, e.side, e.width).sum(1)
    told = torch.isfinite(e.error2) & torch.isfinite(e.information).all(1)
    wide = torch.bucketize(e.side / e.width, torch.tensor([SIZES[1], SIZES[3]]))
    bright = torch.where(e.seen, e.bright, -1)

    def middle(some: Tensor) -> str:
        """How many fields tell it, and what 16%, 50% and 84% of them stay below."""
        if not some.any():
            return " " * 24
        of = e.information[some].T, e.field[some]
        found = ratios(stated[some], e.error2[some], *of)
        if len(found) < FIELDS:
            return " " * 24
        q = found.quantile(torch.tensor([0.16, 0.5, 0.84]))
        return f"{len(found):3d}" + "".join(f"{x:7.2f}" for x in q)

    print("camera, class of brightness; squares of < 0.8, 0.8 to 3 and > 3 blurs")
    for number, name in enumerate(CAMERAS):
        for k in range(-1, len(CLASSES) + 1):  # -1 without exposures
            here = told & (e.camera == number) & (bright == k)
            line = " | ".join(middle(here & (wide == size)) for size in range(3))
            if line.strip(" |"):
                print(f"{name:12s} {k:2d} | {line}")


def left_out(field: str, every: int) -> bool:
    return bool(every) and zlib.crc32(field.encode()) % every == 0


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    what = p.add_subparsers(required=True)
    for name, run in (("learn", learn), ("judge", judge)):
        q = what.add_parser(name)
        q.set_defaults(run=run)
        q.add_argument("squares", type=Path)
        q.add_argument("answers", type=Path, nargs="+")
        q.add_argument("--leave-out", type=int, default=0, help="every so many fields")
        q.add_argument("--steps", type=int, default=STEPS)
    a = p.parse_args()
    torch.manual_seed(0)
    a.run(a)


if __name__ == "__main__":
    main()
