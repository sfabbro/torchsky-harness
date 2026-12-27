"""A map in colour, as small pictures at every zoom, for a page in the browser. ``survey.py plane`` writes the maps.

usage: zoom.py MAPS_DIR OUT_DIR BLUE,GREEN,RED --blurs 0.16 0.39 0.50 --white 0.4 0.8 1.0 [--side 2048] [--quality 82]
"""

from __future__ import annotations

import argparse
import math
from itertools import pairwise
from pathlib import Path

import torch
import torchfits
from survey import empty
from torch import Tensor
from torch.nn import functional as F
from torchsky.experimental.learned import FWHM, widen

# cells of a small picture, and those around it that its colours need
SIDE, MARGIN = 2048, 32
# the stretch of a picture: the light where it turns from linear to logarithmic, the brightest, and the grey of no light
SOFT, BRIGHT, DARK = 0.008, 5.0, 0.12
# arcsec, the squares in which the light of the empty sky is taken out
SQUARE = 50.0


def alike(maps: Tensor, blurs: list[float]) -> Tensor:
    """``(3, H, W)`` maps with different ``blurs``, given as widths in cells, all through the widest of them."""
    wide = max(*blurs, 3.0)  # also where the cells are coarse
    more = [(wide**2 - b**2) / FWHM**2 for b in blurs]
    return torch.stack(
        [
            widen(m[None, None], m.new_tensor([[[v]]]))[0, 0, 0]
            for m, v in zip(maps, more, strict=True)
        ]
    )


def coloured(
    maps: Tensor,
    blurs: list[float],
    white: list[float],
    soft: float = SOFT,
    bright: float = BRIGHT,
) -> Tensor:
    """``(3, H, W)`` maps of light, blue first, as a picture ``(H, W, 3)`` from 0 to 1.

    What has ``white`` in the three filters is white, and as bright as 1 where these are the units. The filters have
    different ``blurs``, given as widths in cells. So the colour comes from the light through the widest of them, and only
    the brightness from the maps as they are."""
    maps = maps / maps.new_tensor(white)[:, None, None]
    same = alike(maps, blurs)
    light = torch.asinh((maps.mean(0) / soft).clamp(min=-0.5))
    light = (light + DARK).clamp(min=0) / (math.asinh(bright / soft) + DARK)
    tint = (same + soft).clamp(min=0) / (same.mean(0) + soft).clamp(min=soft / 2)
    picture = light * tint
    # what is too bright keeps its colour at first and then turns white, as the core of a star in a photograph
    over = picture.amax(0).clamp(min=1)
    picture = torch.lerp(
        picture / over, picture.new_ones(()), (2 * over - 2).clamp(max=1)
    )
    return picture.flip(0).permute(1, 2, 0)


def left_over(maps: Tensor, many: int) -> Tensor:
    """The light of the empty sky in ``many`` by ``many`` squares of ``(3, H, W)`` maps. The archive's background leaves it,
    and it changes over a minute of arc. Each square has the median of itself and its neighbours, so that the halo of a
    large galaxy stays in the picture."""
    ends = [round(k * maps.shape[-1] / many) for k in range(many + 1)]
    sky = maps.new_full((len(maps), many + 2, many + 2), math.nan)
    for i, rows in enumerate(pairwise(ends), 1):
        for j, columns in enumerate(pairwise(ends), 1):
            for k, m in enumerate(maps[:, slice(*rows, 2), slice(*columns, 2)]):
                seen = m[m.isfinite()]
                if len(seen) > m.numel() / 4:
                    sky[k, i, j] = empty(seen)
    near = sky.unfold(1, 3, 1).unfold(2, 3, 1).flatten(3)
    return near.nanmedian(-1).values.nan_to_num(0.0)


def between(squares: Tensor, rows: slice, columns: slice, size: int) -> Tensor:
    """The same without steps, in some cells of a map of ``size`` by ``size``."""
    x, y = (torch.arange(k.start, min(k.stop, size)) for k in (columns, rows))
    at = torch.meshgrid((2 * x + 1) / size - 1, (2 * y + 1) / size - 1, indexing="xy")
    how = {"mode": "bicubic", "padding_mode": "border", "align_corners": False}
    return F.grid_sample(squares[None], torch.stack(at, -1)[None], **how)[0]


def pictures(a: argparse.Namespace) -> None:
    from PIL import Image

    a.out.mkdir(parents=True, exist_ok=True)
    paths = [str(a.maps / f"sky_{b}.fits") for b in a.bands.split(",")]
    header, files = torchfits.read_header(paths[0], 0), []
    for p in paths:
        files.append(torchfits.open_subset_reader(p))
    cell, size = header["CDELT2"] * 3600, header["NAXIS1"]

    def finest(rows: slice, columns: slice) -> Tensor:
        """A part of the maps as they are. All of them can have more gigabytes than a machine."""
        ends = [min(k.stop, size) for k in (columns, rows)]
        box = columns.start, rows.start, *ends
        return torch.stack([f.read_subset(*box).float() for f in files])

    def halved(maps: Tensor) -> Tensor:
        return F.avg_pool2d(maps[None], 2, ceil_mode=True, count_include_pad=False)[0]

    maps = torch.empty(len(files), (size + 1) // 2, (size + 1) // 2)
    for v in range(0, size, a.side):  # an even number of rows
        some = halved(finest(slice(v, v + a.side), slice(0, size)))
        maps[:, v // 2 : v // 2 + some.shape[1]] = some
    sky, whole = left_over(maps, max(1, round(size * cell / SQUARE))), maps.shape[-1]
    for v in range(0, whole, a.side):
        some = slice(v, v + a.side)
        maps[:, some] -= between(sky, some, slice(0, whole), whole)
    blurs, level = [b / cell for b in a.blurs], 0
    while True:
        count = 0
        for v in range(0, size, a.side):
            for u in range(0, size, a.side):
                box = [slice(max(0, k - MARGIN), k + a.side + MARGIN) for k in (v, u)]
                part = maps[:, box[0], box[1]]
                if not level:
                    part = finest(*box) - between(sky, *box, size)
                y, x = v - box[0].start, u - box[1].start
                picture = coloured(part.nan_to_num(), blurs, a.white)
                picture = picture[y : y + a.side, x : x + a.side]
                # north is up in the picture, and the first row of a map is the southernmost
                image = (255 * picture.flip(0)).round().to(torch.uint8).numpy()
                name = f"{level}_{u // a.side}_{v // a.side}.{a.files}"
                Image.fromarray(image).save(a.out / name, quality=a.quality)
                count += 1
        print("level", level, size, "cells", count, "pictures", flush=True)
        if size <= a.side:
            break
        maps = halved(maps) if level else maps
        # the mean over cells widens all filters by the same, and only the differences count
        blurs, level, size = [b / 2 for b in blurs], level + 1, maps.shape[-1]


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("maps", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("bands", help="as in the names of the maps")
    p.add_argument("--blurs", type=float, nargs=3, required=True, help="arcsec")
    p.add_argument(
        "--white", type=float, nargs=3, required=True, help="the light that looks white"
    )
    p.add_argument("--side", type=int, default=SIDE, help="cells of a picture")
    p.add_argument("--files", default="webp")
    p.add_argument("--quality", type=int, default=82)
    pictures(p.parse_args())


if __name__ == "__main__":
    main()
