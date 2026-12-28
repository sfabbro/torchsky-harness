"""One public field, ready to train on: exposures on one frame, without backgrounds, stripes and cosmic rays.

Everything is done against a sky made from the exposures themselves, with ``torchsky.experimental.record``:

1. the exposures of a filter are registered to the best-covered one, and then all of them to their common sky;
2. stripes are taken out, the values that no sky explains are marked, and the noise is scaled to what is seen;
3. the filters are put on the frame of one of them, from the shifts of small tiles.

The result holds, for every exposure, the values in units of the filter's noise, their weights, what the common sky
predicts there, and a lattice of positions. It holds no grid: training chooses its own cells.

usage: prepare.py FIELDS.json NAME OUT_DIR SCRATCH_DIR [--threads 4] [--bands 6] [--size 72] [--files DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import cycle, pairwise
from pathlib import Path

import torch
from archive import Opened, grow
from batches import SIDE, UNUSED
from cameras import exposure_file, open_exposure, own_blurs, visit
from filters import (
    FILTERS,
    PIXEL,
    camera,
    is_ground,
    is_hubble,
    is_long,
    is_placed,
    telescope,
)
from megacam import open_band
from torch import Tensor
from torch.nn import functional as F
from torchsky.experimental.learned import FWHM
from torchsky.experimental.record import (
    Around,
    Exposure,
    Positive,
    Record,
    Response,
    Sky,
    calibrate,
    gather,
    infer,
    predict,
)
from torchsky.map import Target
from torchsky.wcs import WCS
from train import smooth

SHARP = 3.3  # cells per full width of the blur in the common sky, unless that takes more than two cells per pixel
LOOSE = 0.3  # share of its light that the classic sky may be off; anything from 0.1 to 1 gives nearly the same
FRAME = 0.032  # arcsec; the cells on which the filters are registered to each other
TILE = 256  # of these cells
FINE_FRAME = 5  # cells per full width of the wider of two blurs that differ much
AROUND = 41  # of them, the surroundings that a peak of the correlation of two filters stands out from
FULL = UNUSED - 1  # the weight of the best values of an exposure, as it is stored
ROLLS = 3  # visits of a filter with blurs of their own
REACH = 1.2  # arcsec; how far an exposure may lie from where its header has it
ROUNDS = (
    5  # of placing all exposures from the ground on the sky that they show together
)
PATCH = 16  # pixels; the cells on which stray light is looked for
JITTER = 0.06  # of a pixel; by how much the pointings and blurs of exposures seem to differ at stars
UNLIKE = 1.5  # ratio of the noise of a detector to that of the others from which on it is left out


def grid(ra: float, dec: float, cell: float, size: float) -> Target:
    n = 2 * round(size / cell / 2)
    return Target(
        {
            "NAXIS": 2,
            "NAXIS1": n,
            "NAXIS2": n,
            "CTYPE1": "RA---TAN",
            "CTYPE2": "DEC--TAN",
            "CRPIX1": (n + 1) / 2,
            "CRPIX2": (n + 1) / 2,
            "CRVAL1": ra,
            "CRVAL2": dec,
            "CDELT1": -size / n / 3600,
            "CDELT2": size / n / 3600,
            "CUNIT1": "deg",
            "CUNIT2": "deg",
        }
    )


def choose(bands: dict, most: int) -> list[str]:
    """Up to ``most`` filters, half of each channel, as far apart in wavelength as they can be."""
    out = []
    for long in (False, True):
        names = sorted(
            (b for b in bands if is_long(b) == long), key=lambda b: FILTERS[b][0]
        )
        while len(names) > most // 2:  # drop the one closest to its neighbours
            waves = [math.log(FILTERS[b][0]) for b in names]
            gaps = [waves[i + 1] - waves[i - 1] for i in range(1, len(names) - 1)]
            names.pop(1 + gaps.index(min(gaps)) if gaps else 0)
        out += names
    return out


def width_of(table: Tensor, oversample: int) -> float:
    """Full width, in pixels, of the Gaussian that has the same noise-equivalent area as a blur."""
    t = table[0].double()
    return (
        math.sqrt(float(t.sum() ** 2 / (t**2).sum()) / (4 * math.pi) * 8 * math.log(2))
        / oversample
    )


# ------------------------------------------------------------------ positions
def lattice(e: Exposure, target: Target, size: float) -> Tensor:
    """Positions ``(2, V, U)`` in arcsec from the middle of the field, at the corners of blocks of pixels."""
    nodes = (
        torch.arange(0, n + 1, SIDE, dtype=torch.float64) - 0.5 for n in e.data.shape
    )
    v, u = torch.meshgrid(*nodes, indexing="ij")
    wcs = e.wcs if isinstance(e.wcs, WCS) else WCS(dict(e.wcs))
    x, y = target.wcs.world_to_pixel(*wcs.pixel_to_world(u, v))
    cells = target.shape[1]
    return (torch.stack([x, y]) - (cells - 1) / 2) * size / cells


def touched(place: Tensor, size: float) -> Tensor:
    """The blocks ``(V, U)`` with a corner on the field."""
    inside = (place.abs() < size / 2).all(0)
    return F.max_pool2d(inside.double()[None, None], 2, 1)[0, 0] > 0


def on_pixels(on: Tensor, e: Exposure) -> Tensor:
    """The values of an exposure that count and lie on the blocks ``on`` of the field."""
    return on.repeat_interleave(SIDE, 0).repeat_interleave(SIDE, 1) & e.keep


# ------------------------------------------------------------------ registration
def informative(e: Exposure, on: Tensor, most: int) -> Exposure:
    """The exposure with only the values that a registration needs: near what stands out of the noise, and some others."""
    here = on_pixels(on, e)
    z = torch.where(here, e.data / e.variance.sqrt(), 0.0)[None, None]
    near = here & (
        F.max_pool2d((F.avg_pool2d(z, 3, 1, 1) > 1.5).float(), 5, 1, 2)[0, 0] > 0
    )
    share = torch.where(
        near,
        most / max(1, int(near.sum())),
        0.2 * most / max(1, int((here & ~near).sum())),
    )
    chance = torch.rand(here.shape, generator=torch.Generator().manual_seed(0))
    return replace(e, mask=here & (chance < share))


def empty(e: Exposure) -> Exposure:
    """An exposure that adds its blur to a record and no value."""
    return replace(e, mask=torch.zeros_like(e.keep))


def moved(e: Exposure, dx: float, dy: float) -> Exposure:
    """The exposure with its pointing moved along the axes of the field, in arcsec."""
    tables, header = {}, e.wcs
    if isinstance(e.wcs, WCS):  # Hubble's distortion has tables beside the header
        names = ("cpdis1", "cpdis2", "det2im1", "det2im2")
        tables, header = {k: getattr(e.wcs, k) for k in names}, e.wcs.to_header()
    header = dict(header)
    header["CRVAL1"] -= dx / 3600 / math.cos(math.radians(header["CRVAL2"]))
    header["CRVAL2"] += dy / 3600
    return replace(e, wcs=WCS(header, **tables) if tables else header)


@dataclass
class Shift:
    dx: float
    dy: float
    background: float


def shift_of(
    e: Exposure, on: Tensor, sky: Sky, error: float, most: int = 150_000
) -> Shift | None:
    """The shift, in arcsec, that puts an exposure on the frame of ``sky``, or ``None`` if the sky cannot tell. ``error``
    is the one its pointing is known with."""
    try:
        _, row = calibrate(
            [informative(e, on, most)], sky, pointing_error=error, gain_error=0.0
        )
    except (ValueError, RuntimeError):
        return None
    if (
        math.hypot(float(row["dx_arcsec_error"][0]), float(row["dy_arcsec_error"][0]))
        > 0.1 * PIXEL[camera(e.band)]
    ):
        return None
    return Shift(*(float(row[k][0]) for k in ("dx_arcsec", "dy_arcsec", "background")))


def settled(record: Record, sky: Sky) -> Sky:
    """The sky that ``record`` tells exactly, near ``sky``.

    The steps of ``Positive`` are as short as they have to be where the noise is lowest. So where a bright star adds its
    own noise they have not come far after thirty of them, and two exposures of it differ by more than the sky says."""
    off = LOOSE * sky.mean[:, 0]
    least = 1e-3 * min(record.read_error(band) for band in record.bands)
    near = replace(sky, variance=off**2 + least**2)
    return replace(infer(record, Around(near, iterations=20)), variance=None)


def on_the_sky(e: Exposure, target: Target) -> Response:
    """The blur of an exposure as it lies on ``target``. A sky that knows it can predict the exposure wherever it moves."""
    return Response(gather([empty(e)], target).kernel[0])


def one_blur_per_visit(
    exposures: dict[str, Exposure], first: str, target: Target
) -> tuple[dict[str, Exposure], list[Exposure]]:
    """The exposures, and one without values of every visit but the first: the telescope rolls between visits, and a sky
    only predicts exposures whose blur went into it. The two chips of one of Hubble's cameras count as one blur.

    With more than ``ROLLS`` visits all take the blur of the first, to bound the cost. The common sky then misses how
    the spikes of bright stars turn, which matters little for what it is used for."""
    visits = {visit(f): f for f in exposures} | {visit(first): first}
    if len(visits) > ROLLS:
        one = on_the_sky(exposures[first], target)
        return {f: replace(e, response=one) for f, e in exposures.items()}, []
    if is_hubble(exposures[first].band):
        blurs = {v: on_the_sky(exposures[f], target) for v, f in visits.items()}
        exposures = {
            f: replace(e, response=blurs[visit(f)]) for f, e in exposures.items()
        }
    others = [exposures[f] for v, f in visits.items() if v != visit(first)]
    return exposures, [replace(e, mask=torch.zeros_like(e.keep)) for e in others]


def register(
    exposures: dict[str, Exposure], on: dict[str, Tensor], first: list[str], sky: Sky
) -> dict[str, Exposure]:
    """The exposures that ``sky``, made of those named ``first`` of one visit, can place. The pointing of a visit holds
    to a few thousandths of an arcsec from one exposure to the next, so only one of every visit is searched for."""
    known = {visit(first[0]): Shift(0.0, 0.0, 0.0)}
    out = {f: exposures[f] for f in first}
    for name, e in exposures.items():
        if name in out:
            continue
        before = known.get(visit(name))
        start = moved(e, before.dx, before.dy) if before else e
        s = shift_of(start, on[name], sky, 0.02 if before else REACH / 3)
        if s is None and before is None:
            continue
        s = s or Shift(0.0, 0.0, 0.0)
        out[name] = replace(moved(start, s.dx, s.dy), data=e.data - s.background)
        if before is None:
            known[visit(name)] = s
    return out


def settle(
    exposures: dict[str, Exposure],
    on: dict[str, Tensor],
    blurs: Sequence[Exposure],
    target: Target,
    ground: bool,
) -> tuple[dict[str, Exposure], Sky, dict[str, float]]:
    """The exposures on the frame of the sky that they show together, that sky, and how far each has moved, in arcsec.

    From the ground each comes where its own stars have it, which can be a few tenths of an arcsec off where a detector
    has few of them. There the sky is made again until nothing moves by more than a tenth of a pixel. The exposures of
    WISE and Euclid stay where their archives have them, to a hundredth of the width of the blur: some filters see too few
    stars to tell that better, so only their backgrounds are brought together."""
    out = dict(exposures)
    for k in range(ROUNDS if ground else 1):
        sky, far = infer(gather([*blurs, *out.values()], target), Positive(25)), {}
        for f, e in out.items():
            if is_placed(e.band):
                miss = (e.data - predict(sky, e))[on_pixels(on[f], e)]
                out[f] = replace(e, data=e.data - miss.nanmedian())
                continue
            s = shift_of(e, on[f], sky, REACH / 3 if ground and k == 0 else 0.1)
            if s is not None:
                far[f] = math.hypot(s.dx, s.dy)
                out[f] = replace(moved(e, s.dx, s.dy), data=e.data - s.background)
        if max(far.values(), default=0.0) < 0.1 * PIXEL["MegaCam"]:
            break
    return out, sky, far


def outvoted(
    exposures: dict[str, Exposure], sky: Sky, target: Target, size: float
) -> dict[str, Exposure]:
    """The exposures without the regions where one shows light, spread over many pixels, that most others do not.

    A star that is far too bright for VIS leaves a strip of false light beside it, which no flag of the archive tells.
    So every exposure is averaged over cells of ``PATCH`` pixels, after the sky is taken off. A cell is left out where it
    misses the median of the exposures by five times the usual difference, and so are the cells beside it.
    Of two exposures the one with less light is right, because stray light only adds to it."""
    n = round(size / (PATCH * PIXEL[camera(next(iter(exposures.values())).band)]))
    where, maps, light = {}, [], []
    for f, e in exposures.items():
        v, u = e.data.shape
        corners = lattice(e, target, size)[None]
        places = F.interpolate(
            corners, size=(v + 1, u + 1), mode="bilinear", align_corners=True
        )
        x, y = ((F.avg_pool2d(places, 2, 1)[0] / size + 0.5) * n).floor().long()
        on = (x >= 0) & (x < n) & (y >= 0) & (y < n)
        where[f] = torch.where(on, y * n + x, -1)
        model = predict(sky, e)
        ok = on & e.keep & torch.isfinite(model)
        # a cosmic ray may not speak for its cell, but a cell where every value is far off should
        far = (25 * (e.variance + (0.05 * model) ** 2) + slope(model) ** 2).sqrt()
        miss = torch.minimum(torch.maximum(e.data - model, -far), far)
        sums = miss.new_zeros(3, n * n, dtype=torch.float64)
        for one, value in zip(sums, (miss, model, torch.ones_like(miss)), strict=True):
            one.index_add_(0, where[f][ok], value[ok].double())
        sums = torch.where(sums[2] > PATCH**2 / 2, sums, math.nan)
        maps.append(sums[0] / sums[2])
        light.append(sums[1] / sums[2])
    maps, light = torch.stack(maps), torch.stack(light)
    more = maps - maps.nanmedian(0).values  # the lower one of the middle two
    usual = 1.4826 * more[more != 0].abs().nanmedian()
    z = (more / (usual**2 + (0.05 * light) ** 2).sqrt()).nan_to_num().view(-1, n, n)
    wrong = [grow(m > 5).flatten() for m in z.abs()]
    return {
        f: replace(e, mask=e.keep & ~((where[f] >= 0) & w[where[f]]))
        for (f, e), w in zip(exposures.items(), wrong, strict=True)
    }


# ------------------------------------------------------------------ cleaning
def slope(image: Tensor) -> Tensor:
    """The largest difference between a value and its neighbours."""
    x, y = (torch.nan_to_num(image.diff(dim=d)).abs() for d in (1, 0))
    across = torch.maximum(F.pad(x, (0, 1)), F.pad(x, (1, 0)))
    return torch.maximum(
        across, torch.maximum(F.pad(y, (0, 0, 0, 1)), F.pad(y, (0, 0, 1, 0)))
    )


def confirmed(
    opened: dict[str, Opened], exposures: dict[str, Exposure], target: Target
) -> dict[str, Exposure]:
    """The exposures of Hubble's CCDs with only the values that others of the same visit confirm.

    A cosmic ray hits one value in fifty, and the pipeline leaves it in. The exposures of a visit lie on each other to a
    few thousandths of an arcsec, so the lower median of their coadds is a sky without cosmic rays, a little too smooth:
    a value may miss it by the slope there as well as by its noise."""
    out, band = {}, next(iter(exposures.values())).band
    width = 0.4 * PIXEL[camera(band)] / (target.header["CDELT2"] * 3600)

    def read(image: Tensor, e: Exposure) -> Tensor:
        return predict(Sky(target, (band,), image[None, None], None, None), e)

    for v in dict.fromkeys(visit(f) for f in exposures):
        names, coadds = [f for f in exposures if visit(f) == v], []
        for f in names:
            record = gather([exposures[f]], target)
            maps = torch.stack([record.data[0, 0], record.weight[0, 0, 0]])
            d, w = smooth(maps[None], width)[0]
            enough = 0.1 * record.weight[record.weight > 0].median()
            coadds.append(torch.where(w > enough, d / w, math.nan))
        coadds = torch.stack(coadds)
        twice = torch.isfinite(coadds).sum(0) > 1
        sky = torch.where(twice, coadds.nanmedian(0).values, 0.0)
        for f in names:
            e = exposures[f]
            model, sure = read(sky, e), read(twice.float(), e) > 0.99
            noise = (e.variance + opened[f].light * model.clamp(min=0)).sqrt()
            miss, steep = (e.data - model).abs(), slope(model)
            wrong = e.keep & sure & (miss > 4 * noise + steep)
            wrong |= grow(wrong) & (miss > 2.5 * noise + 0.7 * steep)
            out[f] = replace(e, mask=e.keep & sure & ~wrong)
    return out


def contradicted(
    exposures: dict[str, Exposure], light: dict[str, float], sky: Sky
) -> dict[str, Exposure]:
    """The exposures without the values that the others at the same place contradict, such as a cosmic ray that no flag
    of the archive tells.

    ``clean`` compares an exposure with a sky that was fitted to it, too. Where few exposures see a place that sky shows
    a cosmic ray as a star, and the room that a star needs hides it. So here what the sky leaves in an exposure is
    compared with the mean of what it leaves in all others. An error of the sky is the same in all of them and falls out.
    What is left at a star comes from the pointings and the blurs, and is ``JITTER`` of a pixel times the slope there.

    A wrong value also moves the mean that the others are compared with. So a value has to be the one of its place that
    is furthest off. Of two exposures both are equally far, and the one with more light is wrong, since a cosmic ray only
    adds light. The next round begins without the values found."""
    target, band = sky.target, next(iter(exposures.values())).band
    width = 0.5 * PIXEL[camera(band)] / (target.header["CDELT2"] * 3600)
    # the square of a Gaussian is a narrower one, and this is its integral
    share = 1 / (4 * math.pi * width**2)

    def read(image: Tensor, e: Exposure) -> Tensor:
        return predict(Sky(target, (band,), image[None, None], None, None), e)

    def sums(e: Exposure) -> Tensor:
        record = gather([e], target)
        maps = torch.stack([record.data[0, 0], record.weight[0, 0, 0]])
        return smooth(maps[None], width)[0]

    left, seen = {}, {}
    for f, e in exposures.items():
        model = predict(sky, e)
        seen[f] = torch.isfinite(model)
        noise = e.variance + light[f] * torch.nan_to_num(model).clamp(min=0)
        noise = noise + (JITTER * slope(model)) ** 2
        there = e.keep & seen[f]
        data = torch.where(there, e.data - model, 0.0)
        left[f] = replace(e, data=data, variance=noise, photon=0.0, mask=there)
    parts = {f: sums(e) for f, e in left.items()}
    usual = torch.stack([w[w > 0].median() for _, w in parts.values()]).median()
    least = 0.1 * usual

    for _ in range(3):
        total = torch.stack(list(parts.values())).sum(0)

        def far(f: str) -> Tensor:
            """By how many standard deviations the mean of an exposure differs from that of the others, on the cells."""
            (d, w), (others, weight) = parts[f], total - parts[f]
            both = (w > least) & (weight > least)
            w, weight = w.where(both, 1.0), weight.where(both, 1.0)
            z = (d / w - others / weight) / (share / w + share / weight).sqrt()
            return torch.where(both, z.abs(), 0.0)

        furthest, found = torch.zeros_like(total[0]), {}
        for f in left:
            furthest = torch.maximum(furthest, far(f))
        for f, e in left.items():
            others, weight = (read(m, e) for m in total - parts[f])
            there = e.keep & (weight > least)
            weight = weight.where(there, 1.0)
            z = (e.data - others / weight) / (e.variance + share / weight).sqrt()
            z = torch.where(there, z, 0.0)
            z = torch.where((z < 0) & (weight < 1.5 * usual), 0.0, z.abs())
            first = read((far(f) > 0.99 * furthest).to(total), e) > 0.5
            wrong = (z > 5) & first
            if bool(wrong.any()):
                found[f] = wrong | (grow(wrong) & (z > 3))
        for f, wrong in found.items():
            left[f] = replace(left[f], mask=left[f].keep & ~wrong)
            parts[f] = sums(left[f])
        if not found:
            break
    return {
        f: replace(e, mask=e.keep & (left[f].keep | ~seen[f]))
        for f, e in exposures.items()
    }


@dataclass
class Cleaned:
    exposure: Exposure
    model: Tensor  # what the sky predicts, NaN off the field
    noise: float  # seen over stated
    lost: float  # share of the values marked


def passing(miss: Tensor, variance: Tensor, more: Tensor, width: float) -> Tensor:
    """What passed in front of the sky, such as an asteroid or a satellite: where the mean over one blur, with a standard
    deviation of ``width`` pixels, misses the sky by five times its error, and around it by two.

    ``miss`` is NaN where there is no value, ``variance`` that of its noise, and ``more`` that of what the sky may be
    wrong by, which is the same over one blur."""
    there = torch.isfinite(miss)
    maps = torch.stack([torch.where(there, miss, 0.0), more * there, there.double()])
    mean, more, share = smooth(maps[None].double(), width)[0]
    # the square of a Gaussian is a narrower one
    noise = smooth((variance * there)[None, None].double(), width / math.sqrt(2))[0, 0]
    noise = noise / (4 * math.pi * width**2)
    z2 = mean**2 / (noise + share * more).clamp(min=1e-30)
    far = 2 * math.ceil(2 * width) + 1
    near = F.max_pool2d((there & (z2 > 25)).float()[None, None], far, 1, far // 2)
    return there & (near[0, 0] > 0) & (z2 > 4)


def clean(e: Exposure, light: float, sky: Sky, width: float | None = None) -> Cleaned:
    """Take out the stripes, mark the values that the sky does not explain, and scale the noise to what is seen.

    With the ``width`` of the blur, the standard deviation in pixels, also what passed in front of the sky is marked."""
    model = predict(sky, e)
    ok = e.keep & torch.isfinite(model)
    bright, steep = torch.nan_to_num(model).clamp(min=0), slope(model)
    variance = e.variance + light * bright
    data = e.data
    # the sky is known to 5% or half a pixel's slope: neither may count as a cosmic ray or as noise
    room = variance + (0.05 * bright) ** 2 + (0.5 * steep) ** 2
    calm = ok & (room < 1.5 * variance)
    calmest = ok & (
        room / variance
        < min(1.5, float(torch.quantile((room / variance)[ok][::37], 0.2)))
    )
    for axis in (1, 0):
        left = torch.where(
            calm & ((data - model) ** 2 < 25 * variance), data - model, math.nan
        )
        enough = torch.isfinite(left).sum(axis) >= 128
        level = torch.where(enough, left.nanmedian(axis).values.nan_to_num(), 0.0)
        data = data - level.unsqueeze(axis)
    z = ((data - model) / variance.sqrt())[calmest]
    noise = float(1.4826 * (z - z.median()).abs().median()) if z.numel() > 1000 else 1.0
    z2 = torch.nan_to_num((data - model) ** 2 / (room + (noise**2 - 1) * variance))

    wrong = ok & (z2 > 25)
    wrong |= ok & grow(wrong) & (z2 > 9)
    if width is not None:
        miss = torch.where(ok & ~wrong, data - model, math.nan)
        # over the detector of WISE the blur differs by up to a tenth from its mean, so the sky may be wrong by twice as much
        wrong |= passing(miss, variance * noise**2, 4 * (room - variance), width)
    new = replace(e, data=data, variance=e.variance * noise**2, mask=e.keep & ~wrong)
    return Cleaned(new, model, noise, float(wrong.sum() / ok.sum().clamp(min=1)))


# ------------------------------------------------------------------ one filter
@dataclass
class Prepared:
    sky: Sky
    raw: dict[str, Exposure]  # with every value that the detector vouches for
    clean: dict[str, Exposure]
    light: dict[str, float]
    start: dict[str, float]
    fwhm: float  # arcsec
    report: dict
    table: Tensor | None = None  # the blur, where no public table tells it


def open_space(
    name: str, field: dict, options: argparse.Namespace
) -> tuple[dict[str, Opened], Response, float, dict]:
    """The exposures of a filter of a camera in space, with its public blur table, and the width of that in arcsec."""
    source = options.files or options.scratch
    files = field["bands"][name]["files"]
    known = name, files, field.get("detector", ""), options.scratch
    response = own_blurs(*known)[0]
    fwhm = width_of(response.psf.modes, response.psf.oversample) * PIXEL[camera(name)]
    with ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(lambda f: exposure_file(f, source), files))
    every = [open_exposure(p, name, response) for p in paths]
    starts = [next(iter(some.values())).start for some in every]
    opened: dict[str, Opened] = {}
    for some, blur in zip(every, cycle(own_blurs(*known, starts)), strict=False):
        for f, o in some.items():
            opened[f] = replace(o, exposure=replace(o.exposure, response=blur))
    if not options.files:
        for p in paths:
            p.unlink(missing_ok=True)
    return opened, response, fwhm, {}


def one_band(name: str, field: dict, options: argparse.Namespace) -> Prepared:
    clock, ground = [time.time()], is_ground(name)
    opened, response, fwhm, seen = (
        open_band(name, field, options.scratch)
        if ground
        else open_space(name, field, options)
    )
    cell = max(fwhm / SHARP, PIXEL[camera(name)] / 2)
    target = grid(field["ra"], field["dec"], cell, options.size)
    clock.append(time.time())

    exposures = {f: o.exposure for f, o in opened.items()}
    on = {
        f: touched(lattice(e, target, options.size), options.size)
        for f, e in exposures.items()
    }
    seen_there = {f: int(m.sum()) for f, m in on.items()}
    # large parts of a detector on the ground may see nothing: its edges, and what is too bright
    if ground:
        seen_there = {f: int(on_pixels(on[f], e).sum()) for f, e in exposures.items()}
    first = max(seen_there, key=seen_there.get)
    exposures = {
        f: e for f, e in exposures.items() if seen_there[f] > 0.05 * seen_there[first]
    }
    # register to the exposure with most values on the field, then to all of them together
    # from the ground each has a blur of its own. In the end all get the mean of these on their own pixels, which lie a
    # little differently on the sky from detector to detector. The common sky has to know all of these blurs
    mean: dict[str, Response] = {}
    if ground:
        order = [first, *(f for f in exposures if f != first)]
        mean = {
            f: on_the_sky(replace(exposures[f], response=response), target)
            for f in order
        }
        exposures = {
            f: replace(e, response=on_the_sky(e, target)) for f, e in exposures.items()
        }
        blurs = [empty(replace(exposures[f], response=r)) for f, r in mean.items()]
        blurs += [empty(e) for e in exposures.values()]
    else:
        exposures, blurs = one_blur_per_visit(exposures, first, target)
    start, least = [first], 5
    everything = {f: e.keep for f, e in exposures.items()}
    # one chip may see half of the field, so the visit goes first
    if is_hubble(name) or ground:
        start, least = [f for f in exposures if visit(f) == visit(first)], 3
        if is_hubble(name) and camera(name) != "IR":
            exposures = confirmed(opened, exposures, target)
    # from the ground the stars have placed each already, and those of WISE and Euclid were placed so by the archive
    placed = exposures
    if is_placed(name):
        least = 3
    elif not ground:
        values = [*(exposures[f] for f in start), *blurs]
        sky = infer(gather(values, target), Positive(10))
        placed = register(exposures, on, start, sky)
    if len({visit(f) for f in placed} if ground else placed) < least:
        raise ValueError(f"{len(placed)} exposures of {name} could be registered")
    clock.append(time.time())
    first_of_all = blurs if ground else []
    placed, sky, again = settle(placed, on, first_of_all, target, ground)
    if telescope(name) == "Euclid":
        placed = outvoted(placed, sky, target, options.size)
        before = {f: int(e.keep.sum()) for f, e in placed.items()}
        placed = contradicted(placed, {f: opened[f].light for f in placed}, sky)
        seen["contradicted"] = [
            n - int(placed[f].keep.sum()) for f, n in before.items()
        ]
        placed, sky, again = settle(placed, on, first_of_all, target, ground)
    clock.append(time.time())
    # a survey sees asteroids and satellites, which shine in the long filters of WISE
    width = fwhm / FWHM / PIXEL[camera(name)] if is_placed(name) else None
    cleaned = {f: clean(e, opened[f].light, sky, width) for f, e in placed.items()}
    # the corner of a detector may lie where nothing else tells what is there
    if ground:
        usual = float(torch.tensor([c.noise for c in cleaned.values()]).median())
        cleaned = {
            f: c
            for f, c in cleaned.items()
            if usual / UNLIKE < c.noise < usual * UNLIKE
        }
        placed = {f: placed[f] for f in cleaned}
    # the weights of the last sky hold the light of the sources
    lit = (
        replace(
            c.exposure,
            variance=c.exposure.variance
            + opened[f].light * torch.nan_to_num(c.model).clamp(min=0),
        )
        for f, c in cleaned.items()
    )
    record = gather([*first_of_all, *lit], target)
    sky = infer(record, Positive(30))
    if ground:
        sky = settled(record, sky)
    # as if each had the mean blur: only the difference is taken from the common sky
    if ground:
        for f, c in cleaned.items():
            one = replace(c.exposure, response=mean[f])
            more = predict(sky, one) - predict(sky, c.exposure)
            c.exposure = replace(one, data=c.exposure.data + more.nan_to_num())
    clock.append(time.time())
    report = {
        "files": list(placed),
        "fwhm_arcsec": round(fwhm, 4),
        "cells": target.shape[0],
        "blurs": record.kernel.shape[1],
        "moved_arcsec": [round(_distance(exposures[f], placed[f]), 4) for f in placed],
        "moved_again_arcsec": {f: round(m, 4) for f, m in again.items()},
        "noise": [round(c.noise, 3) for c in cleaned.values()],
        "lost": [round(c.lost, 5) for c in cleaned.values()],
        "level": [round(opened[f].level, 4) for f in placed],
        "read_error": round(record.read_error(name), 5),
        "seconds": [round(b - a, 1) for a, b in pairwise(clock)],
    } | seen
    return Prepared(
        sky=sky,
        raw={f: replace(c.exposure, mask=everything[f]) for f, c in cleaned.items()},
        clean={f: c.exposure for f, c in cleaned.items()},
        light={f: opened[f].light for f in cleaned},
        start={f: opened[f].start for f in cleaned},
        fwhm=fwhm,
        table=response.psf.modes[0] if ground else None,
        report=report,
    )


def _distance(a: Exposure, b: Exposure) -> float:
    """How far apart two pointings of one exposure are, in arcsec."""
    (x, y), (u, v) = (
        e.wcs.crval.tolist()
        if isinstance(e.wcs, WCS)
        else (e.wcs["CRVAL1"], e.wcs["CRVAL2"])
        for e in (a, b)
    )
    return math.hypot((x - u) * math.cos(math.radians(y)), y - v) * 3600


# ------------------------------------------------------------------ one frame for all filters
def look(
    sky: Sky, size: float, cells: int, spread: float = 0.0, side: float | None = None
) -> Tensor:
    """The sky of a filter on ``cells`` by ``cells`` common cells, in units of its scatter and with its bright parts held
    down. ``spread`` is the standard deviation of a Gaussian, in cells, that blurs it first. ``side`` is that of the
    sky, if it is more than the ``size`` of the field."""
    more = round(cells * ((side or size) / size - 1) / 2)
    n = cells + 2 * more
    image = F.interpolate(
        sky.mean[:1, :1],
        size=(n, n),
        mode="bicubic",
        antialias=True,
        align_corners=False,
    )[0, 0, more : n - more, more : n - more]
    if spread > 0:
        level = image.median()
        image = smooth((image - level)[None, None], spread)[0, 0] + level
    level = image.median()
    return torch.asinh(
        (image - level) / (1.4826 * (image - level).abs().median()).clamp(min=1e-9) / 2
    )


def common_shift(a: Tensor, b: Tensor, reach: int | None = None) -> tuple[int, int]:
    """The shift of ``b`` from ``a`` in whole cells, however large, or of at most ``reach`` cells: where their correlation
    stands out the most from its surroundings, which a slope in both images fills too."""
    n = 2 * a.shape[-1]
    p, q = (torch.fft.rfft2(m - m.mean(), s=(n, n)) for m in (a, b))
    c = torch.fft.fftshift(torch.fft.irfft2(p.conj() * q, s=(n, n)))
    c = c - F.avg_pool2d(c[None], AROUND, 1, AROUND // 2)[0]
    if reach is not None:
        cells = (torch.arange(n) - n // 2).abs() <= reach
        c = c.masked_fill(~(cells & cells[:, None]), -math.inf)
    v, u = divmod(int(c.argmax()), n)
    return u - n // 2, v - n // 2


def tile_shifts(
    a: Tensor, b: Tensor, about: tuple[int, int], tile: int = TILE
) -> Tensor:
    """Rows ``(x, y, dx, dy, height)``: the shift of ``b`` from ``a`` in tiles, by the peak of their correlation."""
    window = torch.hann_window(tile, periodic=False)
    window, last, rows = window[:, None] * window, a.shape[-1] - tile, []
    x0, y0 = about
    for y in range(max(0, y0), last + min(0, y0) + 1, tile // 2):
        for x in range(max(0, x0), last + min(0, x0) + 1, tile // 2):
            p, q = (
                a[y - y0 : y - y0 + tile, x - x0 : x - x0 + tile],
                b[y : y + tile, x : x + tile],
            )
            p, q = (window * (m - m.mean()) for m in (p, q))
            c = torch.fft.irfft2(
                torch.fft.rfft2(p).conj() * torch.fft.rfft2(q), s=(tile, tile)
            )
            c = torch.fft.fftshift(c) / ((p**2).sum() * (q**2).sum()).sqrt().clamp(
                min=1e-12
            )
            v, u = divmod(int(c.argmax()), tile)
            if not (0 < u < tile - 1 and 0 < v < tile - 1):
                continue
            top = []
            for low, high in ((c[v, u - 1], c[v, u + 1]), (c[v - 1, u], c[v + 1, u])):
                top.append(float((low - high) / (2 * (low - 2 * c[v, u] + high))))
            place = (x + tile / 2, y + tile / 2)
            rows.append(
                (
                    *place,
                    u - tile // 2 + top[0] + x0,
                    v - tile // 2 + top[1] + y0,
                    float(c[v, u]),
                )
            )
    return torch.tensor(rows, dtype=torch.float64).view(-1, 5)


def between(
    a: Sky,
    b: Sky,
    size: float,
    widths: tuple[float, float] | None = None,
    side: float | None = None,
    reach: float | None = None,
) -> tuple[Tensor, dict]:
    """The linear map that puts filter ``b`` on the frame of ``a``: shifts in arcsec per ``(1, x, y)`` in arcsec.

    With the ``widths`` of their blurs in arcsec, the sharper one is blurred to the width of the other, on cells that fit
    that width. ``side`` is that of the sky of ``b``, if it is more than the ``size`` of the field, and ``reach`` how far in
    arcsec the filters may be from each other, if that is known."""
    cells, tile, spread = round(size / FRAME), TILE, (0.0, 0.0)
    if widths is not None:
        wide = max(widths)
        cells, tile = 2 * round(size / wide * FINE_FRAME / 2), TILE // 4
        spread = tuple(math.sqrt(wide**2 - w**2) / FWHM / size * cells for w in widths)
    cell = size / cells
    p = look(a, size, cells, spread[0])
    q = look(b, size, cells, spread[1], side)
    x0, y0 = common_shift(p, q, None if reach is None else math.ceil(reach / cell))
    rows = tile_shifts(p, q, (x0, y0), tile)
    rows = rows[
        (rows[:, 4] > 0.3)
        & ((rows[:, 2] - x0).abs() < 4)
        & ((rows[:, 3] - y0).abs() < 4)
    ]
    if len(rows) < 8:
        raise ValueError(f"only {len(rows)} tiles agree")
    place = (rows[:, :2] - p.shape[-1] / 2) * cell
    half = size / 2
    design = torch.cat([torch.ones(len(rows), 1, dtype=torch.float64), place / half], 1)
    ridge = torch.diag(
        torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64)
    )  # a turn needs more than a few tiles
    trust = torch.ones(len(rows), dtype=torch.float64)
    for _ in range(30):
        aw = design * trust[:, None]
        fit = torch.linalg.solve(aw.T @ design + ridge, aw.T @ rows[:, 2:4])
        miss = (rows[:, 2:4] - design @ fit).norm(dim=1)
        scale = float(miss.median()) + 1e-3
        trust = 1 / (1 + (miss / (2 * scale)) ** 2)
    fit = fit * cell
    fit[1:] /= half
    shift = [round(s, 5) for s in fit[0].tolist()]
    report = {
        "tiles": len(rows),
        "scatter_arcsec": round(scale * cell, 5),
        "shift_arcsec": shift,
    }
    return fit, report


# ------------------------------------------------------------------ what is kept
def inner_part(p: Prepared, size: float, inner: float) -> Prepared:
    """A filter with only the exposures that lie on the ``inner`` part of its field."""
    on = [
        bool(touched(lattice(e, p.sky.target, size), inner).any())
        for e in p.clean.values()
    ]
    names = [f for f, here in zip(p.clean, on, strict=True) if here]
    each = {
        k: [v for v, here in zip(p.report[k], on, strict=True) if here]
        for k in ("files", "moved_arcsec", "noise", "lost", "level")
    }
    parts = {k: getattr(p, k) for k in ("raw", "clean", "light", "start")}
    parts = {k: {f: v[f] for f in names} for k, v in parts.items()}
    return replace(p, **parts, report=p.report | each)


def pack(p: Prepared, turn: Tensor, size: float, inner: float | None = None) -> dict:
    """The small arrays of one filter, in units of its noise: of the whole field, or only of its ``inner`` part."""
    names = list(p.clean)
    sigma = (
        float(
            torch.stack(
                [p.clean[f].variance[p.clean[f].keep][::97].median() for f in names]
            ).median()
        )
        ** 0.5
    )
    places, windows = [], []
    for f in names:
        place = lattice(p.clean[f], p.sky.target, size)
        on = touched(place, inner or size)
        spans = [torch.nonzero(on.any(axis))[:, 0] for axis in (1, 0)]
        windows.append([(int(s[0]), int(s[-1]) + 1) for s in spans])
        x, y = place
        places.append(
            place
            - torch.einsum("khw,kd->dhw", torch.stack([torch.ones_like(x), x, y]), turn)
        )
    rows, columns = (max(w[k][1] - w[k][0] for w in windows) for k in (0, 1))
    shape = len(names), rows, columns, SIDE, SIDE
    out = {
        "data": torch.zeros(shape, dtype=torch.float16),
        "weight": torch.zeros(shape, dtype=torch.uint8),
        "sky": torch.zeros(shape, dtype=torch.float16),
        "place": torch.full((len(names), 2, rows + 1, columns + 1), math.nan),
        "scale": torch.zeros(len(names)),
        "light": torch.tensor([p.light[f] / sigma for f in names]),
        "start": torch.tensor([p.start[f] for f in names], dtype=torch.float64),
        "sigma": sigma,
        "width_arcsec": p.fwhm,
    }
    if p.table is not None:
        out["table"] = p.table

    def blocks(image: Tensor, window: list[tuple[int, int]]) -> Tensor:
        (v0, v1), (u0, u1) = window
        part = image[v0 * SIDE : v1 * SIDE, u0 * SIDE : u1 * SIDE]
        return part.unfold(0, SIDE, SIDE).unfold(1, SIDE, SIDE)

    for k, (f, w) in enumerate(zip(names, windows, strict=True)):
        e, everything = p.clean[f], p.raw[f].keep
        model = predict(p.sky, e) / sigma
        value = e.data / sigma
        good = (
            everything
            & torch.isfinite(model)
            & (value.abs() < 6e4)
            & (model.abs() < 6e4)
        )
        weight = torch.where(good, sigma**2 / e.variance, 0.0)
        best = float(torch.quantile(weight[good][::101], 0.99))
        coded = (weight / best * FULL).round().clamp(1, FULL) + UNUSED * ~e.keep
        (v0, v1), (u0, u1) = w
        at = k, slice(0, v1 - v0), slice(0, u1 - u0)
        out["data"][at] = blocks(torch.where(good, value, 0.0), w).half()
        out["weight"][at] = blocks(torch.where(good, coded, 0.0), w).to(torch.uint8)
        out["sky"][at] = blocks(torch.where(good, model, 0.0), w).half()
        out["place"][k, :, : v1 - v0 + 1, : u1 - u0 + 1] = places[k][
            :, v0 : v1 + 1, u0 : u1 + 1
        ].float()
        out["scale"][k] = best / FULL
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("fields", type=Path)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bands", type=int, default=6)
    parser.add_argument(
        "--size", type=float, default=72.0, help="side of the field, arcsec"
    )
    parser.add_argument(
        "--files",
        type=Path,
        default=None,
        help="read the exposures from here, and keep them",
    )
    options = parser.parse_args()
    torch.set_num_threads(options.threads)
    field = next(
        f for f in json.loads(options.fields.read_text()) if f["name"] == options.name
    )
    options.scratch.mkdir(parents=True, exist_ok=True)
    options.out.mkdir(parents=True, exist_ok=True)
    start, bands, report = time.time(), {}, {}
    for name in choose(field["bands"], options.bands):
        try:
            bands[name] = one_band(name, field, options)
            report[name] = bands[name].report
        except (ValueError, RuntimeError, OSError) as error:
            report[name] = {"failed": str(error)}
        print(field["name"], name, json.dumps(report[name]), flush=True)
    if not bands:
        raise SystemExit("no filter could be prepared")
    # one frame for all filters: that of the long-wave filter with the most light. Each of the others is put on the one
    # nearest in wavelength that is already there, because the sky changes least between the two
    first = min(bands, key=lambda b: (not is_long(b), -FILTERS[b][1]))
    turns, packed = {first: torch.zeros(3, 2, dtype=torch.float64)}, {}

    def apart(a: str, b: str) -> float:
        return abs(math.log(FILTERS[a][0] / FILTERS[b][0]))

    for name in sorted(bands, key=lambda b: apart(b, first)):
        # stars have placed all filters of one of these telescopes
        placed = is_ground(name) or is_placed(name)
        if placed and telescope(name) == telescope(first):
            turns[name] = turns[first]
        elif name != first:
            near = min(turns, key=lambda b: apart(b, name))
            try:
                turn, frame = between(bands[near].sky, bands[name].sky, options.size)
            except ValueError as error:
                report[name]["failed"] = str(error)
                print(field["name"], name, "on", near, "failed:", error, flush=True)
                continue
            turns[name], report[name]["frame"] = (
                turn + turns[near],
                {"on": near} | frame,
            )
            print(field["name"], name, report[name]["frame"], flush=True)
        packed[name] = pack(bands[name], turns[name], options.size)
    about = {
        k: field[k]
        for k in ("name", "kind", "test", "target", "ra", "dec", "programs", "detector")
    }
    part, whole = (options.out / f"{field['name']}{end}" for end in (".part", ".pt"))
    torch.save({"about": about, "size": options.size, "bands": packed}, part)
    (options.out / f"{field['name']}.json").write_text(
        json.dumps(about | {"report": report}, indent=1)
    )
    part.rename(whole)
    print(
        field["name"],
        "done in",
        round(time.time() - start),
        "s,",
        round(whole.stat().st_size / 1e6),
        "MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
