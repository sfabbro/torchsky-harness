"""The rule against classical skies, on fields that it never saw.

The exposures of a filter are split into those that make the sky and two halves that check it. The product of the mean
residuals of the halves over one pixel has the squared error of the sky as its expectation, without noise. Its mean is
taken in classes of brightness: light over one blur, in units of the noise of the exposures that made the sky.

There are two ways to sort the pixels. The first goes by the light there is, as all exposures together tell it. It asks
how well a sky does at things of a given brightness, and there the best possible rule can lose: where faint stars are
rare, a spot is more often noise than a star, and what is right on average is too low at the stars. The second goes by
the light that the exposures which made the sky show. It is all that a user can know, and the best rule wins everywhere.

An error that neighbouring pixels share is small in each of them and large in their sum. So the mean light over squares of
1 to 30 widths of the blur is checked in the same way, without the pixels where something bright is shown.

The skies: the rule with one filter alone and with all of them; the solve about the latter from the sums alone, and the
last one, for which the exposures are gathered about the result of the first; coadds smoothed with a Gaussian, and the
classical fit of a positive sky. The fit is made in three ways: on the cells of the coadds; there in a second pass, for
which the exposures are gathered about the longest fit of the first; and on cells half as wide, for filters whose blur is
narrow on the others, because a star between two wide cells asks for negative values. The width of the coadds, and the kind
and the length of the fits, are chosen afterwards, for every class by itself, which favours them.

Every filter is also predicted from the others alone: by the rule; by a power law through the nearest filter and the next
one that does not overlap it; and by the nearest filter times a constant, for constants of 0, 1 and 2, which give the
error for any other. If there is more than one telescope, all filters of each are predicted from those of the others too.

With --before, the skies of the rule with all filters are also made from the same exposures as they were before pattern.py
took out what stays on the detectors, and are checked by the same exposures without it.

usage: score.py FIELDS_DIR RULE.pt OUT.json SCRATCH_DIR [--sure SURE.pt] [--before FIELDS_DIR] [--given 1 3] [--size 20]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from collections.abc import Container, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from batches import POINTS, SIDE, UNUSED, corners_of, read_field, within
from cameras import own_blurs
from filters import FILTERS, PIXEL, camera, telescope
from megacam import blurred_by
from networks import load, load_sure, own_sky, passes, read, some
from prepare import empty, grid
from torch import Tensor
from torch.nn import functional as F
from torchsky.experimental.learned import FWHM, Learned, Rule, widen
from torchsky.experimental.record import (
    Exposure,
    Positive,
    Record,
    Response,
    Sky,
    _Blur,
    _kernel,
    _knots,
    _maps,
    _pieces,
    _read,
    _spline,
    _taps,
    gather,
    predict,
)
from torchsky.map import Target
from torchsky.wcs import WCS
from train import CLASSES, smooth

SHARP = 3.3  # cells per full width of the sharpest blur
EDGE, WIDE = (
    1.0,
    1.5,
)  # what is not scored along the border of a square: arcsec, or widths of the blur if that is more
WIDTHS = (0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6)  # cells
ITERATIONS = tuple(5 * 2**k for k in range(10))  # up to 2,560: bright stars take long
SHOWN = ", by what is shown"  # ends the names of the sums that sort the pixels so
SQUARES = (
    1,
    3,
    10,
    30,
)  # sides, in widths of the blur, of squares whose mean light is checked
FAINT = 3  # the first class that is too bright to count in them
# Exposures of one detector share a pattern on its pixels (see pattern.py). What it adds to a sky must not look right in a
# check, nor in both halves of it. So an exposure that sees the same place with nearly the same pixel does not check it:
APART = 1.5  # widths of the blur, at least, between what a pixel sees in a given and in a checking exposure
SHIFTED = 1.5  # pixels, at least, between what it sees in the two halves
TURNS = 100  # orders of the exposures to try, until every filter has two halves
WHOLE = "rule", "rule, first solve", "rule, last solve"  # skies of all filters
BEFORE = ", with the pattern"  # ends the names of those from the exposures as they were
MOST = 40.0  # log of the light that a power law may give: its square still has a value in single precision


@dataclass(frozen=True)
class Lattice:
    """The pointing of an exposure: positions at the corners of its blocks, straight lines between them."""

    place: Tensor  # (2, V + 1, U + 1) arcsec from the middle of the field
    plane: WCS  # the tangent plane there, one arcsec per cell

    def positions(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        rows, columns = (n - 1 for n in self.place.shape[1:])
        v, u = (y + 0.5) / SIDE, (x + 0.5) / SIDE
        i, j = (
            v.floor().clamp(0, rows - 1).long(),
            u.floor().clamp(0, columns - 1).long(),
        )
        v, u = v - i, u - j
        p = self.place
        top = p[:, i, j] * (1 - u) + p[:, i, j + 1] * u
        low = p[:, i + 1, j] * (1 - u) + p[:, i + 1, j + 1] * u
        return tuple(top * (1 - v) + low * v)

    def pixel_to_world(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        return self.plane.pixel_to_world(*self.positions(x, y))


@dataclass
class Filter:
    """The exposures of one filter of a prepared field."""

    exposures: list[Exposure]
    everything: list[
        Tensor
    ]  # what the common sky of all exposures predicts at their values
    light: float
    one: float  # noise of one exposure over one blur
    fwhm: float
    # (E, 3) a number for the detector, and the row and column of blocks where the cutout begins on it; -1 if unknown
    spots: Tensor | None = None


def open_field(
    path: Path, scratch: Path, device: str
) -> tuple[dict, dict[str, Filter]]:
    d = read_field(path)
    about, out = d["about"] | {"size": d["size"]}, {}
    header = grid(about["ra"], about["dec"], 1.0, 2.0).header | {
        "CRPIX1": 1.0,
        "CRPIX2": 1.0,
    }
    for name, b in d["bands"].items():
        if "table" in b:
            own = [blurred_by(b["table"])]
        else:
            starts = b["start"].tolist() if "start" in b else ()
            own = own_blurs(name, b["files"], about["detector"], scratch, starts)
        if len(own) not in (1, len(b["data"])):
            raise ValueError(f"{path.name} does not hold the files of {name}")
        # exposures with one blur share one object, which saves work
        there = {
            id(r): Response(replace(r.psf, modes=r.psf.modes.to(device))) for r in own
        }
        sigma, exposures, everything = b["sigma"], [], []
        light = float(b["light"].mean()) / sigma
        for k in range(len(b["data"])):
            ok = torch.isfinite(b["place"][k, 0])
            rows, columns = int(ok.any(1).sum()) - 1, int(ok.any(0).sum()) - 1

            def image(m: Tensor, k=k, rows=rows, columns=columns) -> Tensor:
                m = m[k, :rows, :columns].permute(0, 2, 1, 3)
                return m.reshape(rows * SIDE, columns * SIDE).to(device).float()

            weight = image(b["weight"])
            place = b["place"][k, :, : rows + 1, : columns + 1].double().to(device)
            variance = sigma**2 / (weight.clamp(min=1) * b["scale"][k].item())
            exposures.append(
                Exposure(
                    image(b["data"]) * sigma,
                    variance,
                    Lattice(place, WCS(header)),
                    there[id(own[k % len(own)])],
                    name,
                    (weight > 0) & (weight < UNUSED),
                    time_mjd=float(b["start"][k]) if "start" in b else None,
                    photon=variance * light,
                )
            )
            everything.append(image(b["sky"]) * sigma)
        depth = 0.8 * (UNUSED - 1) * float(b["scale"].mean()) / sigma**2
        out[name] = Filter(
            exposures,
            everything,
            light,
            PIXEL[camera(name)] / (depth**0.5 * b["width_arcsec"]),
            b["width_arcsec"],
            b.get("spot"),
        )
    return about, dict(sorted(out.items(), key=lambda i: FILTERS[i[0]][0]))


def square(
    about: dict, cell: float, size: float, middle: tuple[float, float]
) -> Target:
    """A square of the field's tangent plane around ``middle``, in arcsec from the middle of the field."""
    header = dict(grid(about["ra"], about["dec"], cell, size).header)
    step = size / header["NAXIS1"]
    header["CRPIX1"] -= middle[0] / step
    header["CRPIX2"] -= middle[1] / step
    return Target(header)


def _step(target: Target) -> float:
    return target.header["CDELT2"] * 3600


def wanted(band: str, which: str | None) -> bool:
    """Whether a filter is among those that ``which`` names, by the telescope or one by one."""
    names = (which or telescope(band)).split(",")
    return telescope(band) in names or band.replace(" ", "_") in names


def covering(f: Filter, target: Target, least: float = 0.6) -> list[int]:
    """The exposures that see so much of a square. One of Hubble's chips sees half of a field."""
    side = _step(target) * target.shape[1]
    low = [(0.5 - target.header[k]) * _step(target) for k in ("CRPIX1", "CRPIX2")]
    points = ((POINTS + 1) / 2 * side + low).T
    out = []
    for k, e in enumerate(f.exposures):
        blocks = e.keep.unfold(0, SIDE, SIDE).unfold(1, SIDE, SIDE)
        used = blocks.float().mean((-1, -2)) > 0.1
        corners = corners_of(e.wcs.place.cpu().numpy())[used.cpu().numpy()]
        if within(corners, points).sum() > least * len(POINTS):
            out.append(k)
    return out


def gap(a: Filter, i: int, b: Filter, k: int, target: Target) -> float:
    """How far apart on the sky, in arcsec, the pixels of a detector look in two exposures: where that is least in a square.
    Infinite if nothing says that both come from one detector."""
    if a.spots is None or b.spots is None:
        return math.inf
    one, other = a.spots[i], b.spots[k]
    if one[0] < 0 or one[0] != other[0]:
        return math.inf
    down, right = (one - other)[1:].tolist()
    p, q = a.exposures[i].wcs.place, b.exposures[k].wcs.place
    rows = slice(max(0, -down), max(0, min(p.shape[1], q.shape[1] - down)))
    columns = slice(max(0, -right), max(0, min(p.shape[2], q.shape[2] - right)))
    p = p[:, rows, columns]
    q = q[:, rows.start + down :, columns.start + right :]
    q = q[:, : p.shape[1], : p.shape[2]]
    middle = [
        ((target.shape[1] + 1) / 2 - target.header[k]) for k in ("CRPIX1", "CRPIX2")
    ]
    middle = p.new_tensor(middle)[:, None, None] * _step(target)
    half = _step(target) * target.shape[1] / 2
    here = torch.stack([(m - middle).abs().amax(0) < half for m in (p, q)]).any(0)
    far = (p - q).norm(dim=0)[here]
    far = far[torch.isfinite(far)]
    return float(far.min()) if far.numel() else math.inf


def split(
    there: dict[str, list[int]],
    given: dict[str, int],
    field: dict[str, Filter],
    target: Target,
    number: int,
) -> tuple[dict[str, list[int]], dict[str, tuple[list[int], list[int]]]]:
    """For every filter the exposures that make the sky, drawn at random, and the two halves that check it. A half is empty
    if too many exposures see the same places with the same pixels."""
    gaps: dict[tuple, float] = {}

    def close(b: str, k: int, c: str, i: int, least: float) -> bool:
        pair = (b, k, c, i) if (b, k) < (c, i) else (c, i, b, k)
        if pair not in gaps:
            gaps[pair] = gap(field[pair[0]], pair[1], field[pair[2]], pair[3], target)
        return gaps[pair] < least

    def dealt(b: str, ks: list[int]) -> tuple[list[int], list[int]]:
        halves: tuple[list[int], list[int]] = [], []
        while ks:
            group, ks = [ks[0]], ks[1:]
            for k in group:  # it grows on the way
                more = [i for i in ks if close(b, k, b, i, SHIFTED * PIXEL[camera(b)])]
                group += more
                ks = [i for i in ks if i not in more]
            halves[len(halves[0]) > len(halves[1])].extend(group)
        return halves

    best, found = -1, ({}, {})
    for turn in range(TURNS):
        order = {}
        for b, ks in there.items():
            chance = torch.Generator().manual_seed(number + 1000 * turn)
            order[b] = [ks[k] for k in torch.randperm(len(ks), generator=chance)]
        made, halves = {b: ks[: given[b]] for b, ks in order.items()}, {}
        for b, ks in order.items():
            free = [
                k
                for k in ks[given[b] :]
                if not any(
                    close(b, k, c, i, APART * max(field[b].fwhm, field[c].fwhm))
                    for c, kept in made.items()
                    for i in kept
                )
            ]
            halves[b] = dealt(b, free)
        checked = sum(all(h) for h in halves.values())
        if checked > best:
            best, found = checked, (made, halves)
        if checked == len(there):
            break
    return found


# ------------------------------------------------------------------ the check


def between(maps: Tensor, place: Tensor) -> Tensor:
    """The values ``(N,)`` of ``maps`` ``(1, H, W)`` at ``place`` ``(N, 2)``, x and y from -1 to 1, linearly between the
    cells. The curve through the cells that serves the sky swings below zero beside a peak, which no variance may."""
    grid = place[None, None].to(maps)
    return (
        F.grid_sample(maps[None], grid, padding_mode="border", align_corners=False)
        .view(-1)
        .double()
    )


class Reader:
    """What an exposure would show of a sky at some of its pixels: the values of ``predict``. Many skies are read at the same
    pixels, so where these lie among the cells is computed once."""

    def __init__(self, e: Exposure, pixels: Tensor) -> None:
        self.e, self.pixels, self.count = e, pixels, int(pixels.sum())
        self.places: dict[tuple[int, int], tuple[Tensor, list]] = {}

    def __call__(self, knots: Sky) -> Tensor:
        """``knots`` is a sky whose maps are the coefficients of the splines through them."""
        target = knots.target
        if (
            target.shape not in self.places
        ):  # the skies of a square differ in cells alone
            found = [
                (_taps(p.x, p.y, target.shape[1], _spline, p.c), p.c)
                for p in _pieces(self.e, target, self.pixels)
            ]
            self.places[target.shape] = _kernel(self.e, target), found
        kernel, found = self.places[target.shape]
        maps = _maps(knots, target, self.e.band, kernel)
        values = torch.cat([(_read(maps, taps) * c).sum(0) for taps, c in found])
        if len(values) != self.count:
            raise ValueError("a pixel that checks the sky lies outside of it")
        return values


class Check:
    """The exposures of one filter that check a sky, to be summed over the pixels of a square."""

    def __init__(
        self, f: Filter, halves: Sequence[list[int]], target: Target, unit: float
    ) -> None:
        self.unit, self.parts, self.read, self.shown = unit, [], [], None
        self.fwhm = f.fwhm
        side = self.side = _step(target) * target.shape[1]
        edge = max(EDGE, WIDE * f.fwhm)
        self.pixel = pixel = PIXEL[camera(f.exposures[0].band)]
        corner = [
            (0.5 - target.header[k]) * _step(target) for k in ("CRPIX1", "CRPIX2")
        ]
        self.count = int(side / pixel) + 1
        for half, k in [(half, k) for half, ks in enumerate(halves) for k in ks]:
            e, everything = f.exposures[k], f.everything[k]
            rows, columns = (
                torch.arange(n, dtype=torch.float64, device=e.data.device)
                for n in e.data.shape
            )
            v, u = torch.meshgrid(rows, columns, indexing="ij")
            x, y = (p - c for p, c in zip(e.wcs.positions(u, v), corner, strict=True))
            inside = (
                e.keep
                & (torch.minimum(x, y) > edge)
                & (torch.maximum(x, y) < side - edge)
            )
            bins = (y[inside] / pixel).long() * self.count + (x[inside] / pixel).long()
            blank = e.variance * (1 + f.light * everything.clamp(min=0))
            self.parts.append(
                (
                    half,
                    bins,
                    1 / blank[inside].double(),
                    e.data[inside],
                    everything[inside],
                    torch.stack([x[inside], y[inside]], -1),
                )
            )
            self.read.append(Reader(e, inside))

    def compare(self, sky: Sky) -> dict[str, Tensor]:
        """The pixels of the square that both halves see: which ones; what the sky leaves in each half; its squared error,
        without noise; its stated variance; the light, what the sky has of it, what each half sees of it, and its square,
        without noise; the class of brightness; and the information of each half. In units of the noise."""
        n, device = self.count**2, sky.mean.device
        w, r, seen = (
            torch.zeros(2, n, dtype=torch.float64, device=device) for _ in range(3)
        )
        light, stated = (
            torch.zeros(n, dtype=torch.float64, device=device) for _ in range(2)
        )
        knots = replace(sky, mean=_knots(sky.mean[0])[None])
        for part, reader in zip(self.parts, self.read, strict=True):
            half, bins, weight, data, everything, place = part
            w[half].index_add_(0, bins, weight)
            r[half].index_add_(0, bins, weight * (data - reader(knots)))
            seen[half].index_add_(0, bins, weight * data)
            light.index_add_(0, bins, weight * everything)
            if sky.variance is not None:
                spread = between(sky.variance, 2 * place / self.side - 1)
                stated.index_add_(0, bins, weight * spread)
        both = torch.nonzero((w > 0).all(0))[:, 0]
        w, square = w[:, both], self.unit**2
        total, left = w.sum(0), r[:, both] / w / self.unit
        value = seen[:, both].sum(0) / total / self.unit
        return {
            "bin": both,
            "left": left,
            "error2": left.prod(0),
            "stated": stated[both] / total / square,
            "light": value,
            "kept": value - r[:, both].sum(0) / total / self.unit,
            "seen": seen[:, both] / w / self.unit,
            "light2": (seen[:, both] / w).prod(0) / square,
            "class": torch.bucketize(
                light[both] / total / self.unit, CLASSES.to(total)
            ),
            "information": w * square,
        }

    def show(self, sky: Sky) -> None:
        """Sort the pixels also by what this sky has there."""
        found = self.compare(sky)
        self.shown = found["class"].new_zeros(self.count**2)
        self.shown[found["bin"]] = torch.bucketize(
            found["kept"], CLASSES.to(found["kept"])
        )

    def __call__(self, sky: Sky) -> dict[str, list[float]]:
        """Per class of brightness: the pixels of the square, and the sums over them of the squared error of the sky, of
        its stated variance, of the light and what the sky has of it, and of the squared light. The same again by what
        the exposures show, if there is a sky that says so."""
        found = self.compare(sky)
        sums = torch.zeros(
            len(CLASSES) + 1, dtype=torch.float64, device=sky.mean.device
        )
        names = "error2", "stated", "light", "kept", "light2"
        rows = {k: found[k] for k in names}
        rows["pixels"] = torch.ones_like(found["error2"])
        ways = {"": found["class"]}
        if self.shown is not None:
            ways[SHOWN] = self.shown[found["bin"]]
        out: dict = {
            k + way: sums.index_add(0, which, v).tolist()
            for way, which in ways.items()
            for k, v in rows.items()
        }
        if self.shown is not None:
            out["squares"] = self.over_squares(found)
        return out

    def over_squares(self, found: dict[str, Tensor]) -> dict[str, list[float]]:
        """Errors that neighbouring pixels share: for squares of each of the widths ``SQUARES``, their number, and the
        sums over them of the squared error of their mean light and of the squared light, without noise. Pixels where the
        exposures show something bright do not count."""
        faint = self.shown[found["bin"]] < FAINT
        bins, left, light = (found[k][..., faint] for k in ("bin", "left", "seen"))
        out: dict[str, list[float]] = {"number": [], "error2": [], "light2": []}
        for blurs in SQUARES:
            side = max(1, round(blurs * self.fwhm / self.pixel))
            across = self.count // side + 1
            which = bins // self.count // side * across + bins % self.count // side
            pixels = torch.bincount(which, minlength=across**2)
            enough = pixels >= side**2 / 2
            for name, values in (("error2", left), ("light2", light)):
                mean = values.new_zeros(2, across**2).index_add_(1, which, values)
                mean = mean[:, enough] / pixels[enough]
                out[name].append(float(mean.prod(0).sum()))
            out["number"].append(int(enough.sum()))
        return out


# ------------------------------------------------------------------ the skies
def coadd(record: Record, width: float) -> Sky:
    d, w = (
        smooth(m[None], width)[0] for m in (record.data[:, 0], record.weight[:, 0, 0])
    )
    enough = w > 1e-3 * w.amax((-1, -2), keepdim=True)
    mean = torch.zeros_like(record.data)
    mean[:, 0] = torch.where(enough, d / w.where(enough, 1.0), 0.0)
    return Sky(record.target, record.bands, mean, None, record.kernel)


def positive(record: Record) -> Iterator[tuple[int, Sky]]:
    """The classical fit after each of ``ITERATIONS``. The longest one passes through all others."""
    blur = _Blur(record.kernel, record.target.shape)
    for k, image in enumerate(Positive(max(ITERATIONS))._images(record), 1):
        if k in ITERATIONS:
            sky = Sky(record.target, record.bands, blur(image), None, record.kernel)
            yield k, sky


def coarser(target: Target, times: float) -> Target:
    """The same square in cells so many times as wide. It can reach over the border by a part of one."""
    header = dict(target.header)
    for k in (1, 2):
        header[f"NAXIS{k}"] = math.ceil(header[f"NAXIS{k}"] / times)
        header[f"CRPIX{k}"] = (header[f"CRPIX{k}"] - 0.5) / times + 0.5
        header[f"CDELT{k}"] *= times
    return Target(header)


def grids(target: Target, field: dict[str, Filter]) -> list[tuple[Target, list[str]]]:
    """The cells on which classical skies are made, and the filters of each. A filter whose blur is four times as wide as
    these cells are made for, or more, has cells of its own. There such a sky is as good, and far cheaper."""
    found: dict[int, list[str]] = {}
    for b, f in field.items():
        times = 2 ** int(math.log2(max(1.0, f.fwhm / (SHARP * _step(target)))))
        found.setdefault(times if times >= 4 else 1, []).append(b)
    return [(coarser(target, times), bands) for times, bands in found.items()]


def shown(record: Record, field: dict[str, Filter]) -> Sky:
    """What the exposures show over one blur, filter by filter: the coadd weighted with a Gaussian as wide as the blur."""
    cell = record.target.header["CDELT2"] * 3600
    parts = [
        coadd(some(record, b), field[b].fwhm / FWHM / cell).mean for b in record.bands
    ]
    return Sky(record.target, record.bands, torch.cat(parts), None, record.kernel)


def only(sky: Sky, *bands: str) -> Sky:
    """Some filters of a sky."""
    b = [sky.bands.index(band) for band in bands]
    variance = None if sky.variance is None else sky.variance[b]
    return Sky(sky.target, bands, sky.mean[b], variance, sky.kernel[b])


def without(record: Record, *bands: str) -> Record:
    """The record with nothing of some filters but their blur."""
    data, weight = record.data.clone(), record.weight.clone()
    b = [record.bands.index(band) for band in bands]
    data[b] = weight[b] = 0
    return replace(record, data=data, weight=weight)


def laws(
    sky: Sky, band: str, fwhm: dict[str, float], faint: float
) -> Iterator[tuple[str, Tensor]]:
    """Simple guesses ``(H, W)`` of one filter from the others: from the nearest in wavelength, times a constant, and from
    a power law through it and the next one that lets through other light.

    ``faint`` is the light below which a power law has no meaning."""
    cell = sky.target.header["CDELT2"] * 3600
    others = [b for b in sky.bands if b != band]

    def far(b: str) -> float:
        return math.log(FILTERS[b][0] / FILTERS[band][0])

    def seen(b: str) -> Tensor:
        """The sky of a filter through the blur of the target, if that is the wider one."""
        spread = max(0.0, fwhm[band] ** 2 - fwhm[b] ** 2) / (FWHM * cell) ** 2
        return widen(sky[b][None, :1], sky.mean.new_tensor([[[spread]]]))[0, 0, 0]

    def overlap(a: str, b: str) -> bool:
        """Whether two filters let through some of the same light. Their ratio is mostly noise, so it gives no slope."""
        (one, width), (other, wide) = FILTERS[a], FILTERS[b]
        return abs(one - other) < (width + wide) / 2

    near = sorted(others, key=lambda b: abs(far(b)))
    for constant in (0, 1, 2):
        yield f"constant {constant}", constant * seen(near[0])
    if apart := [b for b in near if not overlap(near[0], b)]:
        x, y = far(near[0]), far(apart[0])
        p, q = (seen(b).clamp(min=faint).log() for b in (near[0], apart[0]))
        guess = (p * y - q * x) / (y - x)
        yield "power law", guess.clamp(max=MOST).exp()


def every(bands: Iterable[str], *sets: dict[str, list[Exposure]]) -> list[Exposure]:
    """The exposures of some filters, from each of these sets."""
    return [e for exposures in sets for b in bands for e in exposures[b]]


def with_photons(e: Exposure, sky: Sky) -> Exposure:
    """The exposure with the photon noise of ``sky`` in its variance."""
    bright = torch.nan_to_num(predict(sky, e)).clamp(min=0)
    return replace(e, variance=e.variance + e.photon * bright, photon=0.0)


def absent(
    record: Record, rule: Rule, field: dict[str, Filter], hidden: list[str]
) -> Iterator[tuple[str, Sky]]:
    """Some filters from all others: by the rule, and by simple laws."""
    record = without(record, *hidden)
    seen = read(rule, record)
    yield "rule", own_sky(seen, record, *hidden)
    mean = torch.zeros_like(record.data)
    mean[:, 0] = seen.sky
    sky = Sky(record.target, record.bands, mean, None, record.kernel)
    rest = [b for b in record.bands if b not in hidden]
    for b in hidden:
        mine = only(sky, *rest, b)
        fwhm = {k: field[k].fwhm for k in mine.bands}
        for name, image in laws(mine, b, fwhm, 0.3 * field[b].one):
            mean = torch.zeros_like(only(sky, b).mean)
            mean[0, 0] = image
            yield name, replace(only(sky, b), mean=mean)


def skies(
    prior: Learned,
    field: dict[str, Filter],
    made: dict[str, list[int]],
    target: Target,
    which: str = "all",
    counted: Container[str] | None = None,
) -> Iterator[tuple[str, Sky]]:
    """Every sky, by name, from the exposures ``made`` of each filter. The first is what they show. ``which`` can leave it
    at those of the "rule" with all filters, at those of the rule with "fewer", or at the "classical" ones. These are made
    only for the filters ``counted``."""
    given = {b: [field[b].exposures[k] for k in ks] for b, ks in made.items()}
    # a sky can only predict exposures whose blur went into its record
    blur = {b: [empty(e) for e in field[b].exposures] for b in made}
    classical = []
    for cells, bands in grids(target, field):
        if bands := [b for b in bands if counted is None or b in counted]:
            classical.append((cells, bands))
    for cells, bands in classical:
        yield "shown", shown(gather(every(bands, given, blur), cells), field)
    record, rule = gather(every(made, given, blur), target), prior.rule

    def alone(*bands: str) -> Sky:
        part = some(record, *bands)
        return own_sky(read(rule, part), part)

    first = alone(*made)
    yield WHOLE[0], first
    if which in ("all", "rule"):
        yield from zip(WHOLE[1:], passes(every(made, given, blur), target, prior))
    if which == "rule":
        return
    fewer = made if which in ("all", "fewer") else {}
    telescopes: dict[str, list[str]] = {}
    for b in fewer:
        telescopes.setdefault(telescope(b), []).append(b)
    for mine in telescopes.values() if len(telescopes) > 1 else ():
        yield "rule, one telescope", alone(*mine)
        for name, sky in absent(record, rule, field, mine):
            yield f"{name}, telescope not given", sky
    for b in fewer if len(fewer) > 1 else ():
        yield "rule, one filter", alone(b)
        for name, sky in absent(record, rule, field, [b]):
            yield f"{name}, filter not given", sky
    if which == "fewer":
        return
    bright = {b: [with_photons(e, first) for e in es] for b, es in given.items()}
    for cells, bands in classical:
        exposures = every(bands, bright, blur)
        record = gather(exposures, cells)
        for width in WIDTHS:
            yield f"coadd {width}", coadd(record, width)
        for iterations, sky in positive(record):
            yield f"positive {iterations}", sky
        for iterations, again in positive(gather(exposures, cells, sky=sky)):
            yield f"positive {iterations}, second pass", again
        if narrow := [b for b in bands if field[b].fwhm < 2 * SHARP * _step(cells)]:
            record = gather(every(narrow, bright, blur), coarser(cells, 0.5))
            for iterations, sky in positive(record):
                yield f"positive {iterations}, fine cells", sky


# ------------------------------------------------------------------ all of it
def choose(names: list[str], most: int) -> list[str]:
    """Up to ``most`` filters, evenly spread over those there are."""
    if len(names) <= most:
        return names
    return [names[round(k * (len(names) - 1) / (most - 1))] for k in range(most)]


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("fields", type=Path)
    p.add_argument("rule", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("scratch", type=Path)
    p.add_argument(
        "--sure", type=Path, help="from sure.py: states the error of the last solve"
    )
    p.add_argument("--before", type=Path, help="the fields as they were")
    p.add_argument("--given", type=int, nargs="+", default=[1, 3])
    p.add_argument("--bands", type=int, default=5)
    p.add_argument(
        "--size",
        type=float,
        help="side of a square, arcsec; if not given, 20 in a field of 72, and more in a larger one",
    )
    p.add_argument("--squares", type=int, default=4, help="per field")
    p.add_argument(
        "--names",
        default="",
        help="fields, separated by commas; all test fields if empty",
    )
    p.add_argument(
        "--skies",
        choices=("all", "rule", "fewer", "classical"),
        default="all",
        help="only those of the rule with all filters, those of the rule with fewer, or the classical ones",
    )
    p.add_argument(
        "--telescope",
        help="score the filters of this one alone, or only those named here, such as Euclid_Y,Euclid_H; "
        "the others still help the rule",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    a.scratch.mkdir(parents=True, exist_ok=True)
    names = [n for n in a.names.split(",") if n] or [
        q.stem
        for q in sorted(a.fields.glob("*.json"))
        if json.loads(q.read_text())["test"]
    ]
    sure = load_sure(a.sure, a.device) if a.sure else None
    prior, rows = Learned(rule=load(a.rule, a.device), sure=sure), []
    for name in names:
        start = time.time()
        about, field = open_field(a.fields / f"{name}.pt", a.scratch, a.device)
        before = {}
        if a.before:
            before = open_field(a.before / f"{name}.pt", a.scratch, a.device)[1]
        cell = min(f.fwhm for f in field.values()) / SHARP
        size = a.size or 20 / 72 * about["size"]
        step, used = size * 0.75, set()
        for number in range(a.squares):
            middle = step * (number % 2 * 2 - 1), step * (number // 2 % 2 * 2 - 1)
            target = square(about, cell, size, middle)
            there = {b: covering(f, target) for b, f in field.items()}
            for given in a.given:
                enough = [b for b, ks in there.items() if len(ks) >= given + 2]
                if not enough:
                    continue
                bands = choose(enough, a.bands)
                used |= set(bands)
                part = {b: field[b] for b in bands}
                seen, count = {b: there[b] for b in bands}, dict.fromkeys(bands, given)
                made, halves = split(seen, count, field, target, number)
                checks = {
                    b: Check(field[b], halves[b], target, field[b].one / given**0.5)
                    for b in bands
                    if all(halves[b]) and wanted(b, a.telescope)
                }
                if not checks:
                    continue
                every_sky = skies(prior, part, made, target, a.skies, checks)
                if before:
                    old = {b: before[b] for b in bands}
                    old = skies(prior, old, made, target, "rule")
                    old = ((k + BEFORE, sky) for k, sky in old if k in WHOLE)
                    every_sky = itertools.chain(every_sky, old)
                for kind, sky in every_sky:
                    for b in [b for b in sky.bands if b in checks]:
                        if kind == "shown":
                            checks[b].show(only(sky, b))
                        where = {
                            "field": name,
                            "kind": about["kind"],
                            "square": number,
                            "given": given,
                        }
                        rows.append(
                            where | {"band": b, "sky": kind} | checks[b](only(sky, b))
                        )
        print(
            name,
            about["kind"],
            ", ".join(b for b in field if b in used)
            or "no filter with enough exposures",
            round(time.time() - start),
            "s",
            flush=True,
        )
        a.out.write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
