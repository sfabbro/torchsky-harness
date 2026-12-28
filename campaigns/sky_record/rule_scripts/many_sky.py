"""The rule of many_fields/ on the maps that the scripts of the first rule make."""

import os
import sys

import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/../many_fields")
from filters import FILTERS
from torchsky.experimental import learned
from torchsky.experimental.record import Record
from torchsky.map import Target

CELL = 0.032  # arcsec
TILE = 1024  # cells along the squares in which the fine levels go through a map, which bounds the memory


def look(net, names, maps, light, sig, kernels, one):
    """The rule's sky and its variance ``(B, H, W)``, in the units of the maps.

    ``maps`` holds ``(B, 2, H, W)``, the sums D and W of every band, ``light`` what a unit of light adds to the noise of
    blank sky, ``sig`` that noise in MJy/sr, ``kernels`` the blurs, and ``one`` the W that one exposure gives on average."""
    rows, columns = maps.shape[-2:]
    header = {
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRPIX1": (columns + 1) / 2,
        "CRPIX2": (rows + 1) / 2,
        "CRVAL1": 0.0,
        "CRVAL2": 0.0,
        "CDELT1": -CELL / 3600,
        "CDELT2": CELL / 3600,
    }
    sig, one, light = (torch.as_tensor(v, dtype=maps.dtype) for v in (sig, one, light))
    by = sig[:, None, None, None]
    record = Record(
        Target(header, (rows, columns)),
        tuple(names),
        maps[:, :1] / by,
        maps[:, 1:, None] / by[..., None] ** 2,
        torch.stack(kernels)[:, None].to(maps),
        (1,) * len(names),
        torch.stack([one / sig**2, light / sig], 1),
    )
    sky, variance = torch.empty_like(maps[:, 0]), torch.empty_like(maps[:, 0])
    with torch.no_grad():
        for tile, seen in learned.look(net, record, FILTERS, TILE):
            for whole, own in ((sky, seen.sky), (variance, seen.variance)):
                learned.cut(whole, tile.place).copy_(learned.cut(own, tile.keep))
    return sky / by[:, 0], variance / by[:, 0] ** 2
