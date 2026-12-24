"""What the cameras share: fetching a public file, reading a blur table, and an exposure above its background."""

from __future__ import annotations

import math
import time
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torchfits
from filters import FILTERS
from torch import Tensor
from torch.nn import functional as F
from torchsky.experimental.record import Exposure, Response
from torchsky.experimental.render import PSFModes

BLOCK = 64  # pixels; the background of an exposure is the tenth percentile of the medians of such blocks


@dataclass(frozen=True)
class Opened:
    """An exposure above its background, and the variance that a unit of light adds to a value."""

    exposure: Exposure
    light: float
    level: float
    start: float


def fetch(url: str, path: Path) -> None:
    part = path.with_name(path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "python-client"})
    with urllib.request.urlopen(request, timeout=120) as answer, part.open("wb") as out:
        while chunk := answer.read(1 << 22):
            out.write(chunk)
        size = answer.headers.get("Content-Length")
    if size is not None and part.stat().st_size != int(size):
        raise OSError(f"{path.name}: got {part.stat().st_size} of {size} bytes")
    part.rename(path)


def patiently[T](ask: Callable[[], T], tries: int = 5, wait: float = 10.0) -> T:
    """What ``ask`` returns, asked again after ``wait`` seconds, then twice as many, if a server is busy."""
    for k in range(tries - 1):
        try:
            return ask()
        except OSError as error:
            # it is not there, or not for us; a busy server may well say 400
            if getattr(error, "code", None) in (401, 403, 404, 410):
                raise
            time.sleep(wait * 2**k)
    return ask()


def fetch_first(urls: Sequence[str], path: Path) -> Path:
    """The path of a file, downloaded from the first address that has it if it is not there."""
    errors = []
    for url in [*urls, *urls]:
        if path.exists():
            return path
        try:
            fetch(url, path)
        except OSError as error:
            errors.append(str(error))
    if path.exists():
        return path
    raise OSError(f"{path.name}: {'; '.join(errors)}")


def read_table(url: str, path: Path) -> Tensor:
    """The mean ``(1, H, W)`` over the detector of a public blur table, downloaded if it is not there."""
    if not path.exists():
        fetch(url, path)
    table = torchfits.read(str(path)).float()
    # some tables have lines of -0.1 along the border between two chips, and one of F410M holds a third too much light
    table = torch.where(table < -0.05, 0.0, table)
    return (table / table.sum((-1, -2), keepdim=True)).mean(0, keepdim=True)


def mixed(
    band: str, shares: dict[str, float], read: Callable[[str], Tensor]
) -> Response:
    """The blur of a filter from the public tables of some, each stretched by the ratio of the wavelengths."""
    total = torch.zeros(1)
    for near, share in shares.items():
        table, wider = read(near), FILTERS[band][0] / FILTERS[near][0]
        if wider != 1:
            o = torch.linspace(-1, 1, table.shape[-1]) / wider
            grid = torch.stack(torch.meshgrid(o, o, indexing="ij")[::-1], -1)[None]
            table = F.grid_sample(
                table[None],
                grid,
                mode="bicubic",
                align_corners=True,
                padding_mode="zeros",
            )[0]
        total = total + share * table / table.sum()
    return Response(PSFModes(total, oversample=4, pixel_integrated=True))


def grow(m: Tensor) -> Tensor:
    """The marked values and their neighbours."""
    return F.max_pool2d(m.float()[None, None], 3, 1, 1)[0, 0] > 0


def background(data: Tensor, keep: Tensor) -> float:
    """The level of the darkest parts of an exposure."""
    blocks = (
        torch.where(keep, data, math.nan)
        .unfold(0, BLOCK, BLOCK)
        .unfold(1, BLOCK, BLOCK)
        .flatten(2)
    )
    full = torch.isfinite(blocks).float().mean(-1) > 0.5
    return float(torch.quantile(blocks.nanmedian(-1).values[full], 0.1))
