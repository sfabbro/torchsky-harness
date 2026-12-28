"""Would a catalogue do better at stars? The final sky, and the same sky with every star that stands alone replaced by a fit
of one point to the same exposures.

The peaks of the final sky above ten times the noise over one blur are tried, if no other peak with a twentieth of their
height is within 4.5 widths of the blur. The fit has a flux, a place and a flat level free, and takes the pixels within three
widths. A peak that needs a level of more than a tenth of its height is not a star, and stays as it is. The others are sorted
by whether a point explains the given exposures. Where it does not, the source is wide or the blur is wrong. Both skies are
compared with the exposures that were not given, over the same pixels, and the sums are sorted by the height of the star. In
brackets is the median star. The blur is the table that all skies use, so the test also asks how well it is known.

usage: points.py FIELD.pt RULE.pt SURE.pt OUT.json SCRATCH_DIR --bands F115W F444W [--given 3] [--draws 3] [--square 0]
[--size 12]
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import torch
from limits import EDGES, final
from networks import load, load_sure
from prepare import empty
from score import SHARP, Check, Filter, covering, every, only, open_field, split, square
from score import with_photons
from torch import Tensor
from torch.nn import functional as F
from torchsky.experimental.learned import Learned
from torchsky.experimental.record import Exposure, Sky, _pieces, predict

HEIGHT = 10.0  # of the peaks, in units of the noise over one blur
REACH = 3.0  # widths of the blur around a star that the fit takes
STEPS = 6  # of Gauss and Newton
NUDGE = 0.05  # cells by which a star is moved to find the slope
NAMES = ("10 to 50", "50 to 200", "above 200")
KEPT = (
    "heights",
    "explained",
    "pixels",
    "final sky",
    "points",
)  # numbers for every star


def painted(kernel: Tensor, stars: Tensor, shape: tuple[int, int]) -> Tensor:
    """Points with rows (x, y, flux) through the kernels ``(Q, K, K)``: maps ``(Q, H, W)``. Places are in cells."""
    n = kernel.shape[-1] + 9  # odd, so that the middle stays the middle
    wide = F.pad(kernel.double(), (4, 5, 4, 5))
    k = torch.fft.fftfreq(n, dtype=torch.float64) * 2 * math.pi
    waves, middle = torch.fft.fft2(wide), kernel.shape[-1] // 2 + 4
    out = kernel.new_zeros(
        len(kernel), *(s + 2 * n for s in shape), dtype=torch.float64
    )
    for x, y, flux in stars.tolist():
        cx, cy = round(x), round(y)
        turn = torch.exp(-1j * (k[:, None] * (y - cy) + k * (x - cx)))
        a, b = cy - middle + n, cx - middle + n
        out[:, a : a + n, b : b + n] += flux * torch.fft.ifft2(waves * turn).real
    return out[:, n:-n, n:-n]


def alone(image: Tensor, reach: float) -> Tensor:
    """The peaks ``(N, 3)`` of an image in units of the noise that stand alone: x, y and height."""
    top = image == F.max_pool2d(image[None], 5, 1, 2)[0]
    y, x = torch.nonzero(top & (image > HEIGHT / 20), as_tuple=True)
    height, place = image[y, x], torch.stack([x, y], 1).double()
    apart = torch.cdist(place, place).fill_diagonal_(math.inf)
    lonely = ~((apart < 1.5 * reach) & (height > height[:, None] / 20)).any(1)
    size = torch.tensor(image.shape[::-1])
    inside = ((place > reach) & (place < size - 1 - reach)).all(1)
    pick = lonely & inside & (height > HEIGHT)
    return torch.cat([place[pick], height[pick, None].double()], 1)


def fitted(
    exposures: list[Exposure], sky: Sky, peaks: Tensor, reach: float
) -> tuple[Tensor, Tensor, Tensor]:
    """The stars ``(N, 3)`` with their place in cells and their flux, the flat level ``(N,)`` around each, and whether a
    point explains the exposures there: chi-square is at most three standard deviations above the number of pixels."""
    kernel, shape = sky.kernel[0], sky.target.shape
    stars, level = peaks.clone(), torch.zeros(len(peaks), dtype=torch.float64)

    def seen(moved: Tensor) -> list[Tensor]:
        maps = painted(kernel, moved, shape).to(sky.mean)[None]
        there = replace(sky, mean=maps, variance=None)
        return [predict(there, e).double() for e in exposures]

    def around(maps: list[list[Tensor]]) -> Iterator[tuple[Tensor, ...]]:
        """The pixels around the stars: whose they are, their weight, the maps there, and what the first one leaves."""
        for k, e in enumerate(exposures):
            for p in _pieces(e, sky.target, e.keep):
                place = torch.stack([p.x, p.y], 1).double()
                near, who = torch.cdist(place, stars[:, :2]).min(1)
                near = near < reach
                at, who = (p.v[near], p.u[near]), who[near]
                there = [m[k][at] for m in maps]
                rest = e.data[at].double() - there[0] - level[who]
                yield who, 1 / e.variance[at].double(), torch.stack(there), rest

    for _ in range(STEPS):
        nudges = [
            stars + torch.tensor(d, dtype=torch.float64) * NUDGE
            for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))
        ]
        now, *moved = (seen(s) for s in (stars, *nudges))
        normal = torch.zeros(len(stars), 4, 4, dtype=torch.float64)
        right = torch.zeros(len(stars), 4, dtype=torch.float64)
        for who, weight, (here, right_, left_, up, down), rest in around([now, *moved]):
            slopes = [(right_ - left_) / (2 * NUDGE), (up - down) / (2 * NUDGE)]
            slopes += [here / stars[who, 2], torch.ones_like(here)]
            slope = torch.stack(slopes, 1)
            both = slope[:, :, None] * slope[:, None] * weight[:, None, None]
            normal.index_add_(0, who, both)
            right.index_add_(0, who, slope * (weight * rest)[:, None])
        step = (torch.linalg.pinv(normal, hermitian=True) @ right[..., None])[..., 0]
        step[:, :2] = step[:, :2].clamp(-0.7, 0.7)
        stars, level = stars + step[:, :3], level + step[:, 3]
    chi2, count = torch.zeros(2, len(stars), dtype=torch.float64)
    for who, weight, _, rest in around([seen(stars)]):
        chi2.index_add_(0, who, weight * rest**2)
        count.index_add_(0, who, torch.ones_like(rest))
    return stars, level, chi2 < count + 3 * (2 * count).sqrt()


def exchanged(
    exposures: list[Exposure], sky: Sky, unit: float, reach: float
) -> tuple[Sky, Tensor, dict[str, list]]:
    """The sky of one band with its lonely stars as points. Which star is in each cell, or -1. Their heights, and whether a
    point explains the exposures."""
    peaks = alone(sky.mean[0, 0] / unit, reach)
    top, shape = float(sky.kernel[0, 0].max()), sky.target.shape
    if not len(peaks):
        return sky, torch.full(shape, -1), {}
    guess = torch.cat([peaks[:, :2], peaks[:, 2:] * unit / top], 1)
    bright = [with_photons(e, sky) for e in exposures]
    stars, level, explained = fitted(bright, sky, guess, reach)
    good = (level < stars[:, 2] * top / 10) & (stars[:, 2] > 0)
    stars, level, explained = stars[good], level[good], explained[good]
    if not len(stars):
        return sky, torch.full(shape, -1), {}
    y, x = torch.meshgrid(*(torch.arange(n).double() for n in shape), indexing="ij")
    place = torch.stack([x.flatten(), y.flatten()], 1)
    far, who = (m.view(shape) for m in torch.cdist(place, stars[:, :2]).min(1))
    share = ((reach - far) / 3).clamp(0, 1)
    points = painted(sky.kernel[0], stars, shape)
    points[0] += level[who]
    mean = sky.mean.double() * (1 - share) + points * share
    heights = [round(h, 1) for h in (stars[:, 2] * top / unit).tolist()]
    there = torch.where(share > 0.5, who, -1)
    about = {"heights": heights, "explained": explained.tolist()}
    return replace(sky, mean=mean.to(sky.mean)), there, about


def compared(
    check: Check, skies: dict[str, Sky], who: Tensor, count: int, cell: float
) -> dict[str, list[float]]:
    """For each star, how many pixels of the check lie around it, and the sum of the squared error of each sky there."""
    out: dict[str, list[float]] = {}
    for name, sky in skies.items():
        found = check.compare(sky)
        rows, columns = found["bin"] // check.count, found["bin"] % check.count
        at = tuple(
            ((m + 0.5) * check.pixel / cell).long().clamp(0, n - 1)
            for m, n in zip((rows, columns), who.shape, strict=True)
        )
        star = who[at]
        near, star = star >= 0, star[star >= 0]
        out["pixels"] = torch.bincount(star, minlength=count).tolist()
        error = found["error2"][near].double()
        out[name] = torch.bincount(star, error, minlength=count).tolist()
    return out


def tried(
    field: dict[str, Filter],
    made: dict[str, list[int]],
    halves: dict[str, tuple[list[int], list[int]]],
    target: object,
    prior: Learned,
) -> dict[str, dict]:
    """For every filter, what the final sky and the points leave at its lonely stars."""
    some = {b: [field[b].exposures[k] for k in ks] for b, ks in made.items()}
    blur = {b: [empty(e) for e in field[b].exposures] for b in made}
    sky, out = final(every(made, some, blur), target, prior), {}
    for b, ks in made.items():
        f, mine = field[b], only(sky, b)
        cell = abs(target.header["CDELT1"]) * 3600
        unit, reach = f.one / len(ks) ** 0.5, REACH * f.fwhm / cell
        new, who, stars = exchanged(some[b], mine, unit, reach)
        if not (stars and all(halves[b])):
            continue
        check = Check(f, halves[b], target, unit)
        skies = {"final sky": mine, "points": new}
        count = len(stars["heights"])
        out[b] = stars | compared(check, skies, who, count, cell)
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("field", "rule", "sure", "out", "scratch"):
        p.add_argument(name, type=Path)
    p.add_argument("--bands", nargs="+", required=True)
    p.add_argument("--given", type=int, default=3)
    p.add_argument("--draws", type=int, default=3, help="of the given exposures")
    p.add_argument("--square", type=int, nargs="+", default=[0], help="of the four")
    p.add_argument("--size", type=float, default=12.0, help="its side, arcsec")
    a = p.parse_args()
    prior = Learned(rule=load(a.rule, "cpu"), sure=load_sure(a.sure, "cpu"))
    about, field = open_field(a.field, a.scratch, "cpu")
    field = {b: field[b] for b in a.bands}
    cell, step, rows = min(f.fwhm for f in field.values()) / SHARP, a.size * 0.75, []
    for q in a.square:
        middle = step * (q % 2 * 2 - 1), step * (q // 2 % 2 * 2 - 1)
        target = square(about, cell, a.size, middle)
        there = {b: covering(f, target) for b, f in field.items()}
        for draw in range(a.draws):
            count = dict.fromkeys(field, a.given)
            made, halves = split(there, count, field, target, draw)
            for b, row in tried(field, made, halves, target, prior).items():
                about_it = {"field": a.field.stem, "band": b, "given": a.given}
                rows.append(about_it | {"square": q, "draw": draw} | row)
        a.out.write_text(json.dumps(rows))
    print("sum of the squared error around one star, by its height:", ", ".join(NAMES))
    for b in field:
        mine = [r for r in rows if r["band"] == b]
        if not mine:
            print(b, "no stars")
            continue
        stack = {k: torch.tensor([v for r in mine for v in r[k]]) for k in KEPT}
        full = stack["pixels"] > 0.8 * stack["pixels"].max()
        kind = torch.bucketize(stack["heights"], EDGES[-2:])
        for word, some in (("explains", True), ("does not explain", False)):
            these = [
                full & (stack["explained"] == some) & (kind == k) for k in range(3)
            ]
            print(f"{b}: a point {word} {[int(m.sum()) for m in these]} stars")
            for name in KEPT[3:]:
                sums = [stack[name][m] for m in these]
                shown = (
                    f"{float(v.mean()):8.3g} ({float(v.median()):.3g})"
                    if len(v)
                    else " " * 8 + "-"
                    for v in sums
                )
                print("  ", name.ljust(10), *shown)


if __name__ == "__main__":
    main()
