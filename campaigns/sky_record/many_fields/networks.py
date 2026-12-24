"""The two networks of ``torchsky.experimental.learned``: from the files that the training wrote to the one that comes with
torchsky, and what they make of a record before the final sky.

usage: networks.py OUT.npz RULE.pt SURE.pt
"""

from __future__ import annotations

import sys
from collections.abc import Iterator, Sequence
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
    Sure,
    complete,
    look,
)
from torchsky.experimental.record import Exposure, Record, Sky, gather, infer
from torchsky.map import Target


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
        for name in ("data", "weight", "kernel", "noise", "about")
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


def passes(
    exposures: Sequence[Exposure], target: Target, prior: Learned, count: int = 2
) -> Iterator[Sky]:
    """The final sky as a user makes it: from the sums alone, and from the exposures gathered about that one."""
    sky = None
    for _ in range(count):
        sky = infer(gather(exposures, target, sky=sky), prior)
        yield sky


def pack(out: Path, rule: Path, sure: Path) -> None:
    """The weights of both networks, by name, as torchsky reads them."""
    nets = {"rule": load(rule), "sure": load_sure(sure)}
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
