"""The three networks of ``torchsky.experimental.learned``: from the files that the training wrote to the one that comes with
torchsky, and what they make of a record before the final sky.

usage: networks.py OUT.npz RULE.pt SURE.pt SQUARES.pt
"""

from __future__ import annotations

import sys
from collections.abc import Iterator, Sequence
from contextlib import suppress
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torchsky.experimental.learned import (
    FILTERS,
    Learned,
    Rule,
    Seen,
    Solved,
    Squares,
    Sure,
    complete,
    look,
    settle,
)
from torchsky.experimental.record import (
    Exposure,
    Record,
    Sky,
    calibrate,
    gather,
    infer,
    predict,
)
from torchsky.map import Target


# arcsec, about which an archive misplaces an exposure that it has put on the stars
PLACED = 0.01


def load(path: Path, device: str = "cpu") -> Rule:
    """The rule that ``train.py`` wrote: the running mean of its weights, and the range of instruments that it knows."""
    saved = torch.load(path, map_location=device, weights_only=True)
    rule = Rule(saved["width"]).to(device)
    rule.load_state_dict(saved["mean"] | {"known": saved.get("told", rule.known)})
    return rule.eval().requires_grad_(False)


def load_sure(path: Path, device: str = "cpu") -> Sure:
    """The network that ``sure.py`` wrote."""
    saved = torch.load(path, map_location=device, weights_only=True)
    sure = Sure(saved["hidden"]).to(device)
    sure.load_state_dict(saved["net"])
    return sure.eval().requires_grad_(False)


def some(record: Record, *bands: str) -> Record:
    """The record of some of its filters."""
    b = [record.bands.index(band) for band in bands]
    maps = {
        name: None if m is None else m[b]
        for name in ("data", "weight", "kernel", "noise", "about", "misplaced")
        for m in (getattr(record, name),)
    }
    return replace(record, bands=bands, count=tuple(record.count[k] for k in b), **maps)


def read(rule: Rule, record: Record) -> Seen:
    """What the rule makes of a record, in one piece."""
    ((_, seen),) = look(rule, record, FILTERS, max(record.target.shape))
    return seen


def own_sky(seen: Seen, record: Record, *bands: str) -> Sky:
    """The rule's own sky, before the last solve, of all filters of a record or of some."""
    if bands:
        b = [record.bands.index(band) for band in bands]
        seen, record = Seen(*(m[b] for m in seen)), some(record, *bands)
    return complete(seen, record)[0]


def final_sky(solved: Solved, sure: Sure) -> Sky:
    """What the second network makes of the last solve."""
    mean, variance = settle(solved, sure)
    return replace(solved.final, mean=mean, variance=variance)


def level(exposures: Sequence[Exposure], sky: Sky) -> float:
    """The variance of the noise in exposures of one filter over the stated one, from the scatter of the darker half of their
    values about ``sky``.

    ``prepare.py`` measures the noise about a sky that follows the same exposures closely, and so takes up a part of it:
    a quarter where a place has three exposures of Euclid's infrared camera. The learned sky takes up a thirtieth."""
    about = []
    for e in exposures:
        shown, sigma = predict(sky, e), e.variance.sqrt()
        there = e.keep & torch.isfinite(shown)
        z, light = ((m / sigma)[there] for m in (e.data - shown, shown))
        dark = z[light <= light.median()]
        about.append(dark - dark.median() if len(dark) else dark)
    if not sum(map(len, about)):
        return 1.0
    return (1.4826 * float(torch.cat(about).abs().median())) ** 2


def levelled(exposures: Sequence[Exposure], sky: Sky) -> list[Exposure]:
    """The exposures with this noise."""
    more = level(exposures, sky)
    return [replace(e, variance=e.variance * more) for e in exposures]


def fitted(exposures: Sequence[Exposure], sky: Sky) -> list[Exposure]:
    """Exposures of one filter with the pointing, the background and the noise that they show about a first ``sky``."""
    out, known = list(exposures), {"reach_arcsec": 0, "gain_error": 0}
    for k, e in enumerate(out):
        with suppress(ValueError, RuntimeError):  # it has too few values there to tell
            (out[k],), _ = calibrate([e], sky, pointing_error=PLACED, **known)
    return levelled(out, sky)


def passes(
    exposures: Sequence[Exposure], target: Target, prior: Learned, count: int = 2
) -> Iterator[Sky]:
    """The final sky as a user makes it: from the sums alone, and from the exposures gathered about that one."""
    sky = None
    for _ in range(count):
        sky = infer(gather(exposures, target, sky=sky), prior)
        yield sky


def load_squares(path: Path) -> Squares:
    net = Squares()
    net.load_state_dict(torch.load(path, weights_only=True))
    return net.eval()


def pack(out: Path, rule: Path, sure: Path, squares: Path) -> None:
    """The weights of the three networks, by name, as torchsky reads them."""
    nets = {
        "rule": load(rule),
        "sure": load_sure(sure),
        "squares": load_squares(squares),
    }
    weights: dict[str, Tensor] = {
        f"{name}.{k}": v
        for name, net in nets.items()
        for k, v in net.state_dict().items()
    }
    np.savez_compressed(
        out, **{k: v.numpy().astype(np.float32) for k, v in weights.items()}
    )


if __name__ == "__main__":
    pack(*map(Path, sys.argv[1:]))
