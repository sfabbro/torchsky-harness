"""A survey as one map: Euclid's exposures of a square degree or more, in the tiles of a HEALPix grid.

The sky of a tile depends only on the exposures that show it. So every tile is made alone, by public functions of torchsky:
``Tiles`` for its grid, ``open_exposures``, ``gather`` and ``infer`` with ``Learned`` for a first sky, ``calibrate`` for the
pointing, the gain and the false light of every exposure about it, ``whiten`` for the noise that its pixels share, and
``gather`` and ``infer`` twice more for the final sky. No field has to be prepared, and no weights are needed but those that come
with torchsky. Every position belongs to one tile, so maps and lists of sources join without gaps or doubles.

A detector shows many tiles, so the work is shared in blocks of 64 tiles, which are the pixels of a coarser HEALPix grid. The
files of a block are fetched once. The blur of the visible camera is not the same over its field of 0.7 degrees, nor on every
visit, so it is measured from the stars of each block on each visit. A block that a visit shows only in part takes the blur
of the nearest one that it shows as a whole.

usage: survey.py plan OUT.json RA DEC SIDE VISIT [VISIT ...]
           the detectors that show each block of a square of SIDE degrees, in these observations of Euclid
       survey.py tiles PLAN.json OUT_DIR SCRATCH_DIR [--blocks 1234,1235] [--most 8] [--device cuda [--share 4]]
                       [--halves | --lights SOURCES.fits]
           the final sky of every tile and its sources; several sessions can share the work. Two tests of what
           motions.py finds: with ``--halves`` every other exposure counts as one of another date, so that whatever moves
           or changes between the two is false. With ``--lights`` one of the two dates gets points of known light, most of
           them beside the sources of that list
       survey.py report OUT_DIR OUT.json [--gaia GAIA.csv [--plan PLAN.json]]
           all tiles together: how deep the map is, whether neighbours agree along their borders, and what it took; how
           far stars are from their places in Gaia; all sources go into OUT.fits
       survey.py compare OUT_DIR OTHER_DIR OUT.json [--gaia GAIA.csv [--plan PLAN.json]]
           two maps of the same tiles from different exposures: whether they differ as much as both state, which
           sources only one of them has, and which have changed
       survey.py plane OUT_DIR MAPS_DIR RA DEC SIDE [--cell 0.2] [--bands Euclid_VIS,Euclid_H]
           all tiles on one flat grid of SIDE degrees, in larger cells, from which zoom.py makes pictures
"""

from __future__ import annotations

import argparse
import ctypes
import itertools
import json
import math
import random
import shutil
import sys
import time
import traceback
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch
import torchfits
from torch import Tensor
from torch.nn import functional as F
from torchsky.catalogs import crossmatch_sky
from torchsky.experimental.learned import Learned
from torchsky.experimental.psf import MeasuredPSF, StarField, measure_psf
from torchsky.experimental.record import (
    Exposure,
    Record,
    Response,
    Sky,
    _kernel,
    calibrate,
    gather,
    infer,
    predict,
    whiten,
)
from torchsky.experimental.render import PSFModes
from torchsky.experimental.telescopes import blur_files, open_exposures
from torchsky.experimental.tiles import Tiles
from torchsky.map import Target
from torchsky.sphere.healpix import boundaries, lonlat_to_xyz, xyz_to_lonlat

import euclid
from archive import fetch
from motions import (
    APART,
    BAND,
    LIGHTS,
    NANOJANSKY,
    angles_of,
    between,
    cleaned,
    gaia_shifts,
    in_the_way,
    nearest,
    plain,
    seen_by,
)
from points import painted

# The tiles are 0.86 arcmin wide. The blur of the visible camera smooths noise as a Gaussian of 0.22 arcsec would, and the
# networks were taught on cells of a third of that.
ORDER, CELL = 12, 1 / 15
BLOCK = 9  # order of the blocks, 6.9 arcmin wide
MARGIN = 75  # cells around a tile that its sky needs
KEPT = 15  # of them that its file keeps
PIXEL = {"VIS": 0.1, "Y": 0.3, "J": 0.3, "H": 0.3}  # arcsec
# A visit shows a block as a whole with this share of the most detectors that it has on any.
WHOLE = 0.8
STARS = 0.08  # arcsec, cells of the grid on which stars are looked for
# The window that tells stars from galaxies and cosmic rays: its full width at half maximum in arcsec, and how closely
# stars agree in the share of their light that it holds.
WINDOW, SAME = 0.59, 0.04
BRIGHT = 100.0  # standard deviations of a star in all exposures; each of its images needs half as many
REACH = 11  # pixels from the middle of the blur to the end of its table
ERROR = 0.011  # share of a star's light that this blur gets wrong on one date, see blur_error.py
# The same sources on different raw exposures show that the gains of the archive hold to one percent. A fit would be worse:
# the faintest light is too faint in a first sky, which looks like a gain where a tile has few bright sources.
# The archive's pointing holds to 2 milliarcsec in the visible and 6 in the near infrared, but some detectors are off by
# 30 to 60. Every patch of the sky votes with a shift of its own. Else one star of magnitude 12 at the edge of a tile
# would move the exposures there by up to 100.
KNOWN = {
    "pointing_error": 0.01,
    "gain_error": 0,
    "motion_error": 0.01,
    "reject": 5,
}
FOUND = 5.0  # standard deviations of a source
NEAR = 0.3  # arcsec between two sources in different filters that are one
WIDE = 0.5  # arcsec, the radius of the aperture in the list of sources
LEAST = 100.0  # arcsec squared that an exposure has to show of a tile
DAY = 0.5  # days without an exposure between two days of a date, for the light curve of a change
MORE = 40  # points of known light in a tile, for the test of what a survey finds
STOPPED = 2.0  # hours after which a tile that has no result is taken anew
ALONG = 0.25  # arcsec between the places along the border of a tile where neighbours are compared
FINE = 16  # steps of a map in its file per standard deviation
SHARP = 2**20  # steps of a blur in its file up to its peak
# Standard deviations of sources in a list, and of the light of cells or sources in two maps together.
CLASSES = {
    "5 to 7": (0, 7),
    "7 to 10": (7, 10),
    "10 to 30": (10, 30),
    "above 30": (30, math.inf),
}
BRIGHTER = (1, 3, 10, 50, 200)
MAGNITUDES = (
    17,
    18,
    19,
    20,
    21,
)  # Gaia's G; brighter stars saturate the visible camera
ZERO = 23.9 - 2.5 * math.log10(23.504)  # AB magnitude of 1 MJy/sr times arcsec squared


def tiles() -> Tiles:
    return Tiles(ORDER, CELL, MARGIN)


def blocks() -> Tiles:
    """The blocks, with a margin as wide as that of a tile."""
    return Tiles(BLOCK, 1.0, math.ceil(MARGIN * CELL) + 1)


def in_order(bands: Iterable[str]) -> list[str]:
    """Filters, each once, from blue to red."""
    return sorted(set(bands), key=[f"Euclid {b}" for b in PIXEL].index)


def of_block(block: int) -> range:
    """The tiles of a block."""
    many = 4 ** (ORDER - BLOCK)
    return range(block * many, (block + 1) * many)


# ------------------------------------------------------------------ which files show what
def hollow(header: dict, band: str) -> Exposure:
    """An exposure that has its place on the sky and no values."""
    empty = torch.empty(header["NAXIS2"], header["NAXIS1"], device="meta")
    return Exposure(empty, empty, header, Response(PSFModes.gaussian(1.0)), band)


def closest(block: int, others: list[int]) -> int:
    """The nearest of some blocks, itself if it is one of them."""
    at = [blocks().target(n).header for n in (block, *others)]
    ra, dec = (torch.tensor([h[k] for h in at]) for k in ("CRVAL1", "CRVAL2"))
    return others[int(nearest(ra[:1], dec[:1], {"ra": ra[1:], "dec": dec[1:]})[0])]


def plan(a: argparse.Namespace) -> None:
    square = {"NAXIS": 2, "NAXIS1": 1, "NAXIS2": 1, "CRPIX1": 1.0, "CRPIX2": 1.0}
    square |= {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN"}
    square |= {"CRVAL1": a.ra, "CRVAL2": a.dec, "CDELT1": -1.0, "CDELT2": 1.0}
    images: dict = {}  # of each detector: its visit, its filter and detector, its header
    angles: dict = {}  # of the telescope on each visit, and where it looked
    for number in a.visits:
        listed = [
            (band, file)
            for camera in ("VIS", "NIR")
            for band, files in euclid.files(number, camera).items()
            for file in files
        ]
        first = euclid.first_header(listed[0][1])[1]
        angles[number] = [first[k] for k in ("PA", "RA", "DEC")]
        with ThreadPoolExecutor(4) as pool:
            headers = list(pool.map(euclid.detector_headers, (f for _, f in listed)))
        for (band, file), detectors in zip(listed, headers, strict=True):
            for k, header in enumerate(detectors):
                name = f"{file}[{k}][0:{header['NAXIS2']}]"
                images[name] = number, (band, k), header
    wrong = euclid.misplaced({name: image[1:] for name, image in images.items()})
    print("not used, for a wrong place on the sky:", *(wrong or ["none"]))
    seen: dict = defaultdict(lambda: defaultdict(list))  # by block and filter
    visible: dict = defaultdict(lambda: defaultdict(list))  # by visit and block
    for name, (number, (band, _), header) in images.items():
        if name in wrong:
            continue
        for n in blocks().seen_by([hollow(header, band)]):
            seen[n][band].append(name)
            if band == "VIS":
                visible[number][n].append(name)
    whole = {}
    for number, there in visible.items():
        most = max(map(len, there.values()))
        whole[number] = {n: p for n, p in there.items() if len(p) >= WHOLE * most}
        print(number, len(there), "blocks,", len(whole[number]), "whole", flush=True)
    out: dict = {"blocks": [], "stars": defaultdict(dict), "angles": angles}
    for n, bands in sorted(seen.items()):
        header = blocks().target(n).header
        ra, dec = header["CRVAL1"], header["CRVAL2"]
        x, y = Target(square).wcs.world_to_pixel(ra, dec)
        if max(abs(float(x)), abs(float(y))) > a.side / 2:
            continue
        blurs = {}
        for number in sorted({euclid.observation(f) for f in bands["VIS"]}):
            blurs[number] = home = closest(n, list(whole[number]))
            out["stars"][number][home] = whole[number][home]
        out["blocks"].append(
            {"block": n, "ra": ra, "dec": dec, "bands": bands, "blurs": blurs}
        )
    a.out.write_text(json.dumps(out, indent=1))
    print(len(out["blocks"]), "blocks in the square")


# ------------------------------------------------------------------ the blur of the visible camera
def held(record: Record) -> float:
    """The share of the light of a star that the window holds, by the blur of a record."""
    kernel, header = record.kernel[0, 0].double(), record.target.header
    cell = 3600 * math.hypot(header["CD1_1"], header["CD2_1"])
    off = cell * (torch.arange(len(kernel)).double() - len(kernel) // 2)
    window = torch.exp(-((off * 2.3548 / WINDOW) ** 2) / 2)
    return float(window @ kernel @ window / kernel.sum())


def stars_of(record: Record, found: dict[str, Tensor]) -> Tensor:
    """Which sources are bright stars. The window tells the light of a star, and so does a fit of the blur. The public blur
    is not exact, but how far the two differ is the same for all stars. For a galaxy the fit finds less, and for a cosmic
    ray more."""
    ra, dec = found["ra_deg"], found["dec_deg"]
    fit = record.measure(BAND, ra, dec).flux.double()
    wide = record.coadd(BAND, WINDOW)[0].double()
    x, y = record.target.wcs.world_to_pixel(ra, dec)
    row, column = (
        p.round().long().clamp(0, n - 1)
        for p, n in zip((y, x), wide.shape, strict=True)
    )
    inside = wide[row, column] * 2 * math.pi * (WINDOW / 2.3548) ** 2
    ratio = (fit / inside * held(record)).log()
    bright = (found["snr"] > BRIGHT) & (ratio.abs() < 0.25)
    if not bool(bright.any()):
        return bright
    alike = (ratio[bright][:, None] - ratio[bright]).abs() < SAME
    middle = ratio[bright][alike[int(alike.sum(1).argmax())]].median()
    return bright & ((ratio - middle).abs() < 1.5 * SAME)


def star_images(exposures: list[Exposure], target: Target) -> list[StarField]:
    """A small image of every star on every exposure of a grid, with a list of the sources on it."""
    record = gather(exposures, target)
    found = record.detect(BAND, 8.0)
    star = stars_of(record, found)
    half, out = 2 * REACH + 3, []  # as far as the light of a neighbour can reach
    side = 2 * half + 1
    for e in exposures:
        height, width = e.data.shape
        x, y = e.wcs.world_to_pixel(found["ra_deg"], found["dec_deg"])
        on = star & (x > 0) & (x < width - 1) & (y > 0) & (y < height - 1)
        photon = float(torch.as_tensor(e.photon).double().median())
        for i in torch.nonzero(on)[:, 0]:
            left, low = (int(p[i].round()) - half for p in (x, y))
            rows, columns = (slice(max(k, 0), k + side) for k in (low, left))
            over = (-left, left + side - width, -low, low + side - height)
            data, variance, good = (
                F.pad(m[rows, columns], [max(k, 0) for k in over])
                for m in (e.data.double(), e.variance.double(), e.keep)
            )
            near = ((x - x[i]).abs() < 2 * half) & ((y - y[i]).abs() < 2 * half)
            it = (torch.arange(len(x)) == i)[near]
            at = x[near] - left, y[near] - low
            out.append(StarField(data, variance, *at, good, photon, it))
    return out


def response(path: Path) -> Response:
    modes, times = torch.load(path, weights_only=True)
    return Response(
        PSFModes(modes, oversample=times, pixel_integrated=True), error=ERROR
    )


def measured_blur(images: list[StarField]) -> MeasuredPSF:
    least = {"min_snr": BRIGHT / 2, "max_stars": 2000}
    return measure_psf(images, REACH, max_order=0, background=False, **least)


def keep(what: object, path: Path) -> None:
    """Write a file that is there as a whole or not at all, also when several sessions write it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{time.time_ns()}")
    torch.save(what, part)
    part.rename(path)


def give_back() -> None:
    """Return freed memory to the machine. canfar.sh lets a process keep it, which saves time within a tile, but over
    many tiles it doubles what a process holds."""
    if sys.platform == "linux":
        ctypes.CDLL(None).malloc_trim(0)


def fetched(names: list[str], folder: Path) -> list[Path]:
    """Parts of exposures as small files, by the names that ``euclid.parts`` gives them."""
    folder.mkdir(parents=True, exist_ok=True)

    def one(name: str) -> Path:
        for turn in range(4):
            try:
                return euclid.exposure_file(name, folder)
            except OSError:
                if turn == 3:
                    raise
                time.sleep(5 * (turn + 1))
        raise AssertionError

    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(one, names))


def blurs_of(
    block: dict, stars: dict, out: Path, folder: Path, tables: Path
) -> dict[int, Response]:
    """The blur of the visible camera on every visit to a block."""
    blurs = {}
    for number, home in block["blurs"].items():
        path = out / f"{number}.{home}.pt"
        if not path.exists():
            paths, grid = (
                fetched(stars[number][str(home)], folder),
                Tiles(BLOCK, STARS, 0).target(home),
            )
            images = star_images(open_exposures(paths, tables, target=grid), grid)
            found = measured_blur(images)
            print(
                f"blur of visit {number} in block {home}: {int(found.stars.used.sum())} images of stars, "
                f"error {found.error:.4f}",
                flush=True,
            )
            keep((found.response.psf.modes.float(), found.oversample), path)
            give_back()
        blurs[int(number)] = response(path)
    return blurs


# ------------------------------------------------------------------ one tile
def opened(
    paths: list[Path],
    blurs: dict[int, Response],
    tables: Path,
    target: Target,
    device: str,
) -> dict[str, Exposure]:
    """The exposures that show enough of a tile, by the names of their files. Those of the visible camera come first."""
    out = {}
    for p in sorted(paths, key=lambda p: not p.name.startswith("EUC_VIS")):
        visible = p.name.startswith("EUC_VIS")
        blur = blurs[euclid.observation(p.name)] if visible else tables
        for e in open_exposures(p, blur, target=target, device=device):
            if shown(e, target) > LEAST:
                out[p.stem] = e
    return out


def shown(e: Exposure, target: Target) -> float:
    """How much of a grid an exposure shows, in arcsec squared, by one of 64 pixels."""
    y, x = torch.meshgrid(*(torch.arange(4, n, 8) for n in e.data.shape), indexing="ij")
    u, v = target.wcs.world_to_pixel(*e.wcs.pixel_to_world(x.double(), y.double()))
    height, width = target.shape
    on = (u > -0.5) & (u < width - 0.5) & (v > -0.5) & (v < height - 0.5)
    pixel = PIXEL[e.band.removeprefix("Euclid ")]
    return float((on.cpu() & e.keep.cpu()[y, x]).sum()) * (8 * pixel) ** 2


def disc(east: Tensor, north: Tensor) -> Tensor:
    return (torch.hypot(east, north) < WIDE).double()


def in_aperture(blur: Tensor) -> float:
    """The share of the light of a point that the aperture around it holds."""
    off = CELL * (torch.arange(len(blur)).double() - len(blur) // 2)
    return float((blur * disc(off, off[:, None])).sum())


def shown_by(exposures: list[Exposure], ra: Tensor, dec: Tensor) -> Tensor:
    """How many exposures show the middle of each source. None does so for a star that is too bright, or in a gap."""
    out = torch.zeros(len(ra), dtype=torch.int32)
    for e in exposures:
        height, width = e.data.shape
        x, y = (p.cpu().round().long() for p in e.wcs.world_to_pixel(ra, dec))
        on = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        out[on] += e.keep.cpu()[y[on], x[on]].int()
    return out


def sources(
    exposures: list[Exposure], record: Record, sky: Sky, tile: int
) -> dict[str, Tensor]:
    """Every source of a tile that the light in any filter needs, and its light in all of them, in MJy/sr times arcsec
    squared: that of a point on a level of its own, and that within an aperture. Those in the margin belong to a neighbour.
    They are listed too, to see whether it has found them."""
    at = torch.zeros(2, 0, dtype=torch.float64)
    for band in record.bands:
        found = record.detect(band, FOUND, beside=True, background="own")
        new = torch.stack([found[k].double().cpu() for k in ("ra_deg", "dec_deg")])
        if at.shape[1]:
            new = new[:, nearest(*new, {"ra": at[0], "dec": at[1]})[1] > NEAR]
        at = torch.cat([at, new], 1)
    owner = tiles().at(*at)
    mine = owner == tile
    out = {"ra": at[0], "dec": at[1], "tile": owner}
    for band in record.bands:
        point = record.measure(band, *at, about=sky, background="own")
        light = torch.full((2, len(owner)), math.nan)
        if bool(mine.any()):
            inside = torch.stack(sky.sum(band, *at[:, mine], disc, WIDE))
            light[:, mine] = inside.float().cpu()
        out |= {
            f"{band} point": point.flux.float().cpu(),
            f"{band} point error": point.error.float().cpu(),
            f"{band} aperture": light[0],
            f"{band} aperture error": light[1],
            f"{band} exposures": shown_by(
                [e for e in exposures if e.band == band], *at
            ),
        }
    return out


def border(tile: int) -> tuple[Tensor, Tensor]:
    """Places along the four sides of a tile. Its neighbours have the same there."""
    side = 3600 * math.degrees(math.sqrt(math.pi / 3) / 2**ORDER)
    steps = max(1, round(side / ALONG))
    at = boundaries(2**ORDER, torch.tensor([tile]), step=steps, nest=True)[0]
    return xyz_to_lonlat(*at)


def read(
    light: Tensor, error: Tensor, target: Target, ra: Tensor, dec: Tensor
) -> Tensor:
    """The light in ``(B, H, W)`` maps at some places, by cubic interpolation, and then its error, by linear, which gives
    none below zero."""
    height, width = target.shape
    x, y = target.wcs.world_to_pixel(ra, dec)
    at = torch.stack([(2 * x + 1) / width - 1, (2 * y + 1) / height - 1], -1)
    at = at.to(light.device, light.dtype)[None, None]
    return torch.cat(
        [
            F.grid_sample(maps[None], at, mode=mode, align_corners=False)[0, :, 0]
            for maps, mode in ((light, "bicubic"), (error, "bilinear"))
        ]
    )


def write_maps(path: Path, sky: Sky, tile: int) -> None:
    """The light and its error in every filter, in MJy/sr, as compressed images in one FITS file, and with them the blur
    that this light has: which share of the light of a point each cell around it gets. All are whole numbers of steps, a
    small part of the least error, so that rounding adds nothing that counts."""
    target = Tiles(ORDER, CELL, KEPT).target(tile)
    inner = tuple(slice(MARGIN - KEPT, MARGIN - KEPT + n) for n in target.shape)
    cards = {k: v for k, v in target.header.items() if not k.startswith("NAXIS")}
    images = []
    for band in sky.bands:
        light, variance = (m[inner].double().cpu() for m in sky.image(band))
        error = variance.sqrt()
        step = float(error.amin()) / FINE
        if not float(light.abs().amax()) < 2**31 * step:
            raise ValueError(
                f"the light in {band} spans too many steps of {step} MJy/sr"
            )
        for name, image in ((band, light), (f"{band} error", error)):
            about = {"EXTNAME": name, "BSCALE": step, "BZERO": 0.0, "BUNIT": "MJy/sr"}
            whole = (image / step).round().to(torch.int32)
            images.append(torchfits.TensorHDU(whole, header=cards | about))
        blur = sky.kernel[sky.bands.index(band), 0].double().cpu()
        step = float(blur.abs().amax()) / SHARP
        about = {"EXTNAME": f"{band} blur", "BSCALE": step, "BZERO": 0.0}
        whole = (blur / step).round().to(torch.int32)
        images.append(torchfits.TensorHDU(whole, header=about))
    part = path.with_name(f"{path.name}.{time.time_ns()}")
    torchfits.write(str(part), torchfits.HDUList(images), compress="RICE_1")
    part.rename(path)


def refused(e: Exposure, sky: Sky) -> str:
    """Why ``calibrate`` cannot fit an exposure, or nothing."""
    try:
        calibrate([e], sky, **KNOWN)
    except (RuntimeError, ValueError) as error:
        return str(error)
    return ""


def fitted(
    named: dict[str, Exposure], sky: Sky
) -> tuple[dict[str, Exposure], dict[str, Tensor], dict[str, str]]:
    """The exposures of a tile as ``calibrate`` corrects them, its table, and why it refused some. These are left out, and so
    is one with too few good values left to be fitted again: an exposure less is a little depth, and a tile less is a hole
    in the map."""
    try:
        exposures, table = calibrate(named.values(), sky, **KNOWN)
    except (RuntimeError, ValueError):
        lost = {n: why for n, e in named.items() if (why := refused(e, sky))}
        if not lost:
            raise
    else:
        done = dict(zip(named, exposures, strict=True))
        few = [n for n in done if 2 * done[n].keep.sum() < named[n].keep.sum()]
        lost = {n: why for n in few if (why := refused(done[n], sky))}
        if not lost:
            return done, table, {}
    rest = {n: e for n, e in named.items() if n not in lost}
    done, table, more = fitted(rest, sky) if rest else ({}, {}, {})
    return done, table, lost | more


def dates(named: dict[str, Exposure], apart: float = APART) -> list[dict]:
    """The exposures of a tile, date by date."""
    days = sorted({e.time_mjd for e in named.values()})
    begin = [b for a, b in itertools.pairwise([-math.inf, *days]) if b - a > apart]
    return [
        {n: e for n, e in named.items() if start <= e.time_mjd < end}
        for start, end in itertools.pairwise([*begin, math.inf])
    ]


def in_halves(named: dict[str, Exposure]) -> dict[str, Exposure]:
    """The same exposures, as if every other one of each filter were from another date. Nothing in the sky changes between
    them, so this shows what a survey takes for a change by mistake."""
    days: dict[str, list[float]] = defaultdict(list)
    for e in named.values():
        days[e.band] = sorted({*days[e.band], e.time_mjd})
    return {
        n: replace(
            e,
            time_mjd=days[e.band][0] + 2 * APART * (days[e.band].index(e.time_mjd) % 2),
        )
        for n, e in named.items()
    }


def with_lights(
    named: dict[str, Exposure], tile: int, table: dict[str, Tensor], path: Path
) -> dict[str, Exposure]:
    """The same exposures with more points of light, each on one of the two dates, to see how faint a change a survey still
    finds. Two thirds of them lie beside a source of ``table``, as supernovae do. ``path`` gets their places and light."""
    target, draw = tiles().target(tile), torch.Generator().manual_seed(tile)
    rand = partial(torch.rand, generator=draw, dtype=torch.float64)
    here = table["VIS_APERTURE"] > 10 * table["VIS_APERTURE_ERROR"]
    here &= table["TILE"].double() == tile
    known = [table[k][here].double() for k in ("RA", "DEC")]
    hosts = torch.stack(target.wcs.world_to_pixel(*known), 1)

    # more places than needed: those stay that lie in the tile and 4 arcsec from the ones before them
    many = 50 * MORE
    place = rand(many, 2) * torch.tensor(target.shape[::-1])
    if len(hosts):
        far, turn = -0.25 / CELL * rand(many).log(), 2 * math.pi * rand(many)
        beside = hosts[(rand(many) * len(hosts)).long()]
        beside = beside + far[:, None] * torch.stack([turn.cos(), turn.sin()], 1)
        place = torch.where(rand(many, 1) < 2 / 3, beside, place)
    place = place[tiles().at(*target.wcs.pixel_to_world(*place.T)) == tile]
    apart, some = torch.cdist(place, place) > 4 / CELL, []
    for i in range(len(place)):
        if len(some) < MORE and bool(apart[i, some].all()):
            some.append(i)
    place, later = place[some], rand(len(some)) < 0.5
    light = LIGHTS[0] * (LIGHTS[-1] / LIGHTS[0]) ** rand(len(some))
    stars = torch.cat([place, light[:, None] / NANOJANSKY / CELL**2], 1)

    out, count = {}, []
    ra, dec = target.wcs.pixel_to_world(*place.T)
    for new, date in zip((~later, later), dates(named), strict=True):
        count.append(seen_by([e for e in date.values() if e.band == BAND], ra, dec))
        for n, e in date.items():
            kernel = _kernel(e, target)
            maps = painted(kernel.cpu(), stars[new], target.shape).to(kernel)
            shown = predict(Sky(target, (e.band,), maps[None]), e).nan_to_num()
            out[n] = replace(e, data=e.data + shown.to(e.data))
    about = {"ra": ra, "dec": dec, "nanojansky": light, "later": later}
    path.parent.mkdir(exist_ok=True)
    keep(about | {"exposures": torch.stack(count, 1)}, path)
    return {n: out[n] for n in named}


def one_tile(named: dict[str, Exposure], tile: int, path: Path) -> dict:
    """Make the sky of a tile, write its maps, and return its sources and what the report needs. With more than one date,
    what the first and the last say about this sky goes into the folder ``dates``, for ``motions.py``."""
    target, prior = tiles().target(tile), Learned()
    marks = {n: {"mask": e.mask, "doubt": e.doubt} for n, e in named.items()}
    first = infer(gather(named.values(), target), prior)
    # The exposures of a date judge each other. A supernova that only one date has must not look like false light.
    fits = [fitted(some, first) for some in dates(named)]
    moved = {n: e for some, _, _ in fits for n, e in some.items()}
    lost = {n: why for _, _, some in fits for n, why in some.items()}
    named = {n: moved[n] for n in named if n in moved}
    tables, rows = [t for _, t, _ in fits if t], [list(moved).index(n) for n in named]
    table = {k: torch.cat([t[k] for t in tables])[rows] for k in tables[0]}
    exposures, _ = whiten(named.values(), first)
    whole = {n: replace(e, **marks[n]) for n, e in zip(named, exposures, strict=True)}
    # The first sky holds a part of every cosmic ray, and a record about it keeps 2% of that. This can be a false source.
    again = infer(gather(exposures, target), prior)
    # Beside a trail that the archive did not mark, the first sky hid the hits of other rays. The next sky shows them.
    clean = {}
    for some in dates(dict(zip(named, exposures, strict=True))):
        clean |= dict(zip(some, cleaned(list(some.values()), again), strict=True))
    for k, (e, now) in enumerate(zip(exposures, map(clean.get, named), strict=True)):
        table["rejected"][k] += int((e.keep & ~now.keep).sum())
    exposures = [clean[n] for n in named]
    record = gather(exposures, target, sky=again)
    sky = infer(record, prior)
    write_maps(path, sky, tile)
    found = sources(exposures, record, sky, tile)
    each = dates(dict(zip(named, exposures, strict=True)))
    old, new = (list(date.values()) for date in (each[0], each[-1]))
    if len(each) > 1 and all(any(e.band == BAND for e in d) for d in (old, new)):
        where = {"tile": tile, "order": ORDER, "block": tile // 4 ** (ORDER - BLOCK)}
        where |= {k: target.header[f"CRVAL{n}"] for n, k in ((1, "ra"), (2, "dec"))}
        kept = path.parents[1] / "dates" / f"{tile}.pt"
        days = [list(day.values()) for day in dates(whole, DAY)]
        keep(between(old, new, table, found, sky, days) | where, kept)
    light, variance = map(torch.stack, zip(*map(sky.image, sky.bands)))
    about = {
        "name": list(named),
        "band": [e.band for e in exposures],
        "mjd": [e.time_mjd for e in exposures],
    }
    return {
        "tile": tile,
        "bands": list(sky.bands),
        "exposures": dict(Counter(e.band for e in exposures)),
        "sources": found,
        "border": read(light, variance.sqrt(), target, *border(tile)).float().cpu(),
        "calibration": {k: v.cpu() for k, v in table.items()} | about,
        "lost": lost,
    }


# ------------------------------------------------------------------ all tiles
def taken(path: Path) -> bool:
    """Whether it is ours: nobody had it yet."""
    try:
        path.mkdir(parents=True)
    except FileExistsError:
        return False
    return True


def left_of(folder: Path, tile: int, since: float) -> bool:
    """Whether a tile is still to be made: no session has it, or it failed before this time, or a session took it hours
    ago and must have been stopped."""
    if (folder / f"{tile}.pt").exists():
        return False
    failed, mark = folder / f"{tile}.failed", folder / f"{tile}.taken"
    try:
        return failed.stat().st_mtime < since
    except FileNotFoundError:
        pass
    try:
        return mark.stat().st_mtime < time.time() - 3600 * STOPPED
    except FileNotFoundError:
        return True


def take(folder: Path, tile: int, since: float) -> bool:
    """Whether a tile is ours now. What another session has left behind of it goes away first."""
    if not left_of(folder, tile, since):
        return False
    mark = folder / f"{tile}.taken"
    if mark.exists():
        (folder / f"{tile}.failed").unlink(missing_ok=True)
        shutil.rmtree(mark, ignore_errors=True)
    return taken(mark)


def in_turn(
    listed: list[dict], out: Path, most: int | None, since: float
) -> Iterator[tuple[dict, list[int]]]:
    """Every block with the tiles that are left of it. First come those that no session has begun, then the others, from
    their last tile on, to help. Helpers go to different blocks, for each has to fetch the files first. If only so many
    tiles of each block are wanted, nobody helps."""
    for begun in (False, True) if most is None else (False,):
        for block in random.sample(listed, len(listed)) if begun else listed:
            folder = out / str(block["block"])
            if not begun and not taken(folder):
                continue
            left = [t for t in of_block(block["block"]) if left_of(folder, t, since)]
            if left:
                yield block, left[::-1] if begun else left[:most]


def make(a: argparse.Namespace) -> None:
    if a.device != "cpu":
        torch.cuda.set_per_process_memory_fraction(1 / a.share)
    listed = json.loads(a.plan.read_text())
    some = [b for b in listed["blocks"] if not a.blocks or b["block"] in a.blocks]
    failed, since = [], time.time()
    (a.scratch / "tables").mkdir(parents=True, exist_ok=True)
    for block, left in in_turn(some, a.out, a.most, since):
        try:
            failed += make_block(block, left, listed["stars"], since, a)
        except Exception:  # nor must one block stop the others
            failed.append(block["block"])
            print(block["block"], traceback.format_exc(), sep="\n", flush=True)
        finally:
            shutil.rmtree(a.scratch / str(block["block"]), ignore_errors=True)
    if failed:
        raise SystemExit(f"these tiles or blocks failed: {' '.join(map(str, failed))}")


def make_block(
    block: dict, left: list[int], stars: dict, since: float, a: argparse.Namespace
) -> list[int]:
    """Fetch the files of a block and make those of its tiles that nobody else takes. The ones that failed are returned."""
    start, number, failed = time.time(), block["block"], []
    folder, out, tables = (
        a.scratch / str(number),
        a.out / str(number),
        a.scratch / "tables",
    )
    paths = fetched([n for files in block["bands"].values() for n in files], folder)
    for name, url in blur_files(paths).items():
        if not (tables / name).exists():
            fetch(url, tables / name)
    blurs = blurs_of(block, stars, a.out / "blurs", folder, tables)
    files = defaultdict(list)
    for p in paths:
        for t in tiles().seen_by(open_exposures(p, tables, device="meta")):
            files[t].append(p)
    print(number, len(paths), "files", f"{time.time() - start:.0f} s", flush=True)
    for t in left:
        if not take(out, t, since):
            continue
        give_back()
        start = time.time()
        try:
            exposures = opened(files[t], blurs, tables, tiles().target(t), a.device)
            exposures = in_halves(exposures) if a.halves else exposures
            if a.lights and len(dates(exposures)) == 2:
                table = torchfits.read(str(a.lights), hdu=1)
                path = a.out / "lights" / f"{t}.pt"
                exposures = with_lights(exposures, t, table, path)
            if exposures:
                about = one_tile(exposures, t, out / f"{t}.fits")
                about["seconds"] = time.time() - start
                keep(about, out / f"{t}.pt")
        except Exception:  # one tile must not stop the others
            failed.append(t)
            (out / f"{t}.failed").write_text(traceback.format_exc())
            print(t, traceback.format_exc(), sep="\n", flush=True)
            continue
        took = f"{time.time() - start:.0f} s"
        print(t, len(exposures), "exposures", took, flush=True)
    return failed


# ------------------------------------------------------------------ all tiles together
def spread(values: Tensor) -> dict[str, float | int]:
    """Of errors in units of what is stated: how many there are, their rms, and the size that 68% and 99.7% stay below."""
    values = values[values.isfinite()].abs().double()
    if not len(values):
        return {"number": 0}
    ordered = values.sort().values
    return {
        "number": len(values),
        "rms": float(values.square().mean().sqrt()),
        **{
            f"{q:.1%}": float(ordered[int(q * (len(values) - 1))])
            for q in (0.683, 0.997)
        },
    }


def along_borders(made: list[dict], bands: list[str]) -> dict[str, dict]:
    """How far the skies of neighbours differ along the border between them, in units of the error that they state there.
    They saw the same exposures, so they should agree much better than that."""
    at = torch.cat([torch.stack(lonlat_to_xyz(*border(t["tile"])), 1) for t in made])
    _, place, many = torch.unique(
        (at * 1e8).round().long(), dim=0, return_inverse=True, return_counts=True
    )
    order = place.argsort(stable=True)  # both tiles of a place come together
    pair = order[many[place[order]] == 2].view(-1, 2)
    out = {}
    for band in bands:
        none = torch.full((2, made[0]["border"].shape[1]), math.nan)
        light, error = torch.cat(
            [
                t["border"].unflatten(0, (2, -1))[:, t["bands"].index(band)]
                if band in t["bands"]
                else none
                for t in made
            ],
            1,
        ).double()
        usual = error[pair].square().mean(1).sqrt()
        out[band] = spread(light[pair].diff(dim=1)[:, 0] / usual)
    return out


def of_neighbours(made: list[dict], bands: list[str]) -> dict:
    """The sources in the margin of each tile against those that the tile in which they lie sees: whether it has found
    them, and how far the light that both measure differs, in units of the larger error."""
    lists = {t["tile"]: t["sources"] for t in made}
    classes = {name: [0, 0] for name in CLASSES}
    apart: dict[str, list[Tensor]] = {b: [] for b in bands}
    for n, s in lists.items():
        target = tiles().target(n)
        x, y = target.wcs.world_to_pixel(s["ra"], s["dec"])
        height, width = target.shape
        # the outermost arcsec of a target is not certain
        rim = 1.0 / CELL
        well = (x > rim) & (x < width - rim) & (y > rim) & (y < height - rim)
        for other in s["tile"][well & (s["tile"] != n)].unique().tolist():
            if other not in lists:
                continue
            some = well & (s["tile"] == other)
            snr = torch.stack(
                [
                    s[f"{b} point"][some] / s[f"{b} point error"][some]
                    for b in bands
                    if f"{b} point" in s
                ]
            ).nan_to_num(0.0)
            snr = snr.amax(0)
            there = lists[other]
            if len(there["ra"]):
                which, away = nearest(s["ra"][some], s["dec"][some], there)
            else:
                which, away = (
                    torch.zeros(0, dtype=torch.long),
                    snr.new_full(snr.shape, math.inf),
                )
            for name, (low, high) in CLASSES.items():
                it = (snr >= low) & (snr < high)
                classes[name][0] += int(it.sum())
                classes[name][1] += int((it & (away < NEAR)).sum())
            same = away < NEAR / 2
            for b in bands:
                if f"{b} point" in s and f"{b} point" in there and bool(same.any()):
                    pairs = [
                        (s[f"{b} {k}"][some][same], there[f"{b} {k}"][which[same]])
                        for k in ("point", "point error")
                    ]
                    (one, two), errors = pairs
                    apart[b].append((one - two) / torch.maximum(*errors))
    return {
        "found by both": {k: {"number": n, "both": m} for k, (n, m) in classes.items()},
        "light": {b: spread(torch.cat(v)) for b, v in apart.items() if v},
    }


def pointing(made: list[dict]) -> dict[str, dict]:
    """Every tile places each detector of an exposure anew. How far do these places differ from one tile to the next, in
    milliarcsec and in units of their errors?"""
    groups: dict[tuple[str, str], list[Tensor]] = defaultdict(list)
    for t in made:
        c, header = t["calibration"], tiles().target(t["tile"]).header
        # along the axes of the tile, which are turned to the east and north here
        turn = [[header[f"CD{i}_{j}"] * 3600 / CELL for j in "12"] for i in "12"]
        turn = torch.tensor(turn, dtype=torch.float64)
        shift, error = (
            torch.stack([c[f"d{x}_arcsec{of}"] for x in "xy"]).double()
            for of in ("", "_error")
        )
        rows = torch.cat([turn @ shift, (turn**2 @ error**2).sqrt()]).T
        for band, name, row in zip(c["band"], c["name"], rows, strict=True):
            groups[band, name].append(row)
    out: dict[str, list[Tensor]] = defaultdict(list)
    for (band, _), rows in groups.items():
        place, error = torch.stack(rows).unflatten(1, (2, 2)).unbind(1)
        if len(rows) > 4:
            weight = error**-2
            off = place - (weight * place).sum(0) / weight.sum(0)
            out[band].append(torch.stack([off, off / error], 2).flatten(0, 1))
    return {
        band: {
            "detectors": len(v),
            "mas": 1000 * float(torch.cat(v)[:, 0].abs().median()) * 1.4826,
            "over the error": float(torch.cat(v)[:, 1].abs().median()) * 1.4826,
        }
        for band, v in sorted(out.items())
    }


def depth(everything: dict[str, Tensor], bands: list[str]) -> dict[str, list[dict]]:
    """The faintest point source of five standard deviations, by the number of exposures that show a place, in AB."""
    out = {}
    for band in bands:
        shown, error = (everything[f"{band} {k}"] for k in ("exposures", "point error"))
        good, out[band] = error.isfinite() & (error > 0), []
        for n in shown[good].unique().tolist():
            # the light of a source adds to its own error, but not to those of the faint ones
            usual = error[good & (shown == n)].double().quantile(0.25)
            out[band].append(
                {
                    "exposures": n,
                    "sources": int((good & (shown == n)).sum()),
                    "magnitude": ZERO - 2.5 * math.log10(5 * float(usual)),
                }
            )
    return out


def beside_gaia(everything: dict[str, Tensor], stars: dict[str, Tensor]) -> dict:
    """How far stars are from where Gaia has them, in milliarcsec to the east and north, by their magnitude: the median,
    and the scatter about it. Only stars whose proper motion Gaia knows are counted."""
    out = {}
    stars = {k: stars[k][stars["east"].isfinite()] for k in ("ra", "dec", "G")}
    lists = (s[k] for s in (stars, everything) for k in ("ra", "dec"))
    pair = crossmatch_sky(*lists, radius_arcsec=NEAR)
    ra, dec, g = (v[pair.left_index] for v in stars.values())
    east = everything["ra"][pair.right_index] - ra
    east = ((east + 180) % 360 - 180) * dec.deg2rad().cos()
    off = torch.stack([east, everything["dec"][pair.right_index] - dec]) * 3.6e6
    for low, high in itertools.pairwise(MAGNITUDES):
        some = off[:, (g >= low) & (g < high)]
        if some.shape[1]:
            middle = some.median(1).values
            scatter = 1.4826 * (some - middle[:, None]).abs().median(1).values
            out[f"{low} to {high}"] = {
                "stars": some.shape[1],
                "median": middle.tolist(),
                "scatter": scatter.tolist(),
            }
    return out


def listed(made: list[dict]) -> tuple[Tensor, ...]:
    """Which sources of each tile the list of the map holds: those that lie in the tile. If its neighbour puts a source on
    the other side of their border, both would list it, or neither. Then the one of them with the lowest number does."""
    lists = [t["sources"] for t in made]
    ra, dec, place = (torch.cat([s[k] for s in lists]) for k in ("ra", "dec", "tile"))
    count = [len(s["tile"]) for s in lists]
    tile = torch.cat([place.new_full((n,), t["tile"]) for n, t in zip(count, made)])
    # No two sources so close to each other could be told apart, so these are one that several tiles see.
    pair = crossmatch_sky(ra, dec, ra, dec, radius_arcsec=NEAR / 2, find="all")
    one, two = pair.left_index, pair.right_index
    none = torch.iinfo(tile.dtype).max

    def lowest(values: Tensor) -> Tensor:
        return torch.full_like(tile, none).scatter_reduce(0, one, values[two], "amin")

    owner = lowest(tile.where(place == tile, none))
    there = torch.zeros_like(tile).index_add(0, one, (tile[two] == place[one]).long())
    owner = owner.where((owner < none) | (there == 0), lowest(tile))
    return (owner == tile).split(count)


def joined(made: list[dict], bands: list[str], *more: str) -> dict[str, Tensor]:
    """All sources of the map, each from the tile that it belongs to. Their light is not a number in a filter that no
    exposure of the tile has, and as a point also where the exposures cannot tell a source from another."""
    mine = listed(made)
    kinds = "point", "point error", "aperture", "aperture error", "exposures", *more
    out = {}
    for key in ("tile", "ra", "dec", *(f"{b} {k}" for b in bands for k in kinds)):
        counts = key.endswith(("exposures", "seen"))
        none = torch.tensor(0 if counts else math.nan)
        out[key] = torch.cat(
            [
                t["sources"][key][m]
                if key in t["sources"]
                else none.expand(int(m.sum()))
                for t, m in zip(made, mine, strict=True)
            ]
        )
    for b in bands:
        known = out[f"{b} point error"].isfinite()
        out[f"{b} point"] = out[f"{b} point"].where(known, math.nan)
    return out


def empty(light: Tensor) -> float:
    """The light of the empty sky in a map: the median of its cells but for those that sources make brighter. These are more
    than twice as far above the median as a sixth of all cells is below it."""
    some = light.double().flatten().sort().values
    while True:
        middle, low = some[len(some) // 2], some[int(0.1587 * len(some))]
        rest = some[some < middle + 2 * (middle - low)]
        if len(rest) in (0, len(some)):
            return float(middle)
        some = rest


def corrected(t: dict, path: Path) -> None:
    """Correct the light in the aperture of every source of a tile for two faults of its sky, and keep how much each took.

    ``level`` is the light of the empty sky, in MJy/sr. It is what the archive's background leaves, mostly in the infrared.
    ``calibrate`` cannot tell it from light that is everywhere, and it changes from tile to tile by about as much as the
    noise of a faint source.

    ``beyond`` is what the exposures show beyond the sky, as a point. The rule takes a part of faint light for noise, and
    this gives it back. The error is that of both: what the sky holds in the aperture, and the light of the point."""
    s, grid = t["sources"], Tiles(ORDER, CELL, KEPT).target(t["tile"])
    for band in t["bands"]:
        image, blur = (
            torchfits.read(str(path.with_suffix(".fits")), hdu=name).double()
            for name in (band, f"{band} blur")
        )
        level, alike = empty(image), torch.ones_like(image)[None, None, None]
        one = Record(grid, (band,), image[None, None], alike, blur[None, None], (1,))
        there = one.measure(band, s["ra"], s["dec"], background="own").flux
        known, inside = s[f"{band} point error"].isfinite(), in_aperture(blur)
        beyond = inside * (s[f"{band} point"] - there).where(known, 0.0)
        more = inside * s[f"{band} point error"].where(known, 0.0)
        s[f"{band} level"] = torch.full_like(more, level)
        s[f"{band} beyond"] = beyond.float()
        s[f"{band} aperture"] += (beyond - level * math.pi * WIDE**2).float()
        s[f"{band} aperture error"] = torch.hypot(s[f"{band} aperture error"], more)


def write_sources(path: Path, everything: dict[str, Tensor]) -> None:
    """The list of all sources as a table."""
    columns = {
        k.upper().removeprefix("EUCLID ").replace(" ", "_"): v
        for k, v in everything.items()
    }
    cards = {"EXTNAME": "SOURCES", "MAGZERO": (ZERO, "AB magnitude of a flux of one")}
    for i, name in enumerate(columns):
        if not name.endswith(("TILE", "EXPOSURES", "GLARE")):
            unit = "MJy/sr" if name.endswith("LEVEL") else "MJy/sr arcsec2"
            cards[f"TUNIT{i + 1}"] = "deg" if name in ("RA", "DEC") else unit
    table = torchfits.TableHDU(columns, header=cards)
    torchfits.write(str(path), torchfits.HDUList([table]), overwrite=True)


def when(made: Iterable[dict]) -> float:
    """The middle of the dates of all exposures in some tiles."""
    dates = [m for t in made for m in t["calibration"]["mjd"]]
    return float(torch.tensor(dates, dtype=torch.float64).median())


def report(a: argparse.Namespace) -> None:
    folders = [f for f in sorted(a.out.iterdir()) if f.name.isdigit()]
    paths = [p for f in folders for p in sorted(f.glob("*.pt"))]
    made = [torch.load(p, weights_only=True) for p in paths]
    begun = [p.stem for f in folders for p in f.glob("*.taken")]
    failed = sorted(p.stem for f in folders for p in f.glob("*.failed"))
    done = {p.stem for p in paths}
    bands = in_order(b for t in made for b in t["bands"])
    seconds = torch.tensor([t["seconds"] for t in made])
    many = torch.get_num_threads()
    torch.set_num_threads(1)
    with ThreadPoolExecutor(many) as pool:
        list(pool.map(corrected, made, paths))
    torch.set_num_threads(many)
    everything = joined(made, bands, "level", "beyond")
    out = {
        "tiles": len(made),
        "square degrees": len(made) * 41252.96 / (12 * 4**ORDER),
        "failed": failed,
        "without an exposure or not finished": len(set(begun) - done - set(failed)),
        "tiles without an exposure that could not be fitted": dict(
            Counter(name for t in made for name in t["lost"]).most_common()
        ),
        "hours": float(seconds.sum()) / 3600,
        "seconds of a tile": float(seconds.median()),
        "sources": len(everything["tile"]),
        "along the borders": along_borders(made, bands),
        "sources in the margins": of_neighbours(made, bands),
        "pointing": pointing(made),
        "depth": depth(everything, bands),
    }
    if a.gaia:
        stars = gaia_shifts(a.gaia, *2 * [when(made)])
        out["beside Gaia"] = beside_gaia(everything, stars)
        # How far the star that does most harm there is away, in units of its reach. Below one, a source can be a piece of
        # its spikes or ghosts.
        at = everything["ra"], everything["dec"]
        everything["glare"] = in_the_way(*at, stars, angles_of(a.plan))[1].float()
        out["in the glare of a star"] = int((everything["glare"] < 1).sum())
    a.report.write_text(json.dumps(plain(out), indent=1))
    write_sources(a.report.with_suffix(".fits"), everything)
    print(json.dumps(plain(out), indent=1))


def plane(a: argparse.Namespace) -> None:
    """All tiles on one flat grid with north up, in larger cells: a file for each filter, for zoom.py."""
    many, size = max(1, int(a.cell / CELL + 0.01)), round(3600 * a.side / a.cell)
    header = {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN"}
    header |= {"CRVAL1": a.ra, "CRVAL2": a.dec, "CUNIT1": "deg", "CUNIT2": "deg"}
    header |= {"CRPIX1": (size + 1) / 2, "CRPIX2": (size + 1) / 2}
    header |= {"CDELT1": -a.cell / 3600, "CDELT2": a.cell / 3600}
    whole = Target({"NAXIS": 2, "NAXIS1": size, "NAXIS2": size} | header).wcs
    owner, paths = tiles(), sorted(a.out.glob("[0-9]*/*.fits"))

    def add(path: Path, band: str, light: Tensor) -> None:
        tile = int(path.stem)
        fine = Tiles(ORDER, CELL, KEPT).target(tile)
        ends = [torch.tensor([0.0, n - 1.0]).double() for n in fine.shape]
        corners = torch.cartesian_prod(*ends).T.flip(0)
        x, y = whole.world_to_pixel(*fine.wcs.pixel_to_world(*corners))
        box = [
            torch.arange(size)[max(int(p.min()), 0) : max(int(p.max()) + 2, 0)]
            for p in (y, x)
        ]
        y, x = (p.flatten() for p in torch.meshgrid(*box, indexing="ij"))
        ra, dec = whole.pixel_to_world(x.double(), y.double())
        mine = owner.at(ra, dec) == tile
        if not mine.any():
            return  # the tile lies outside of the square
        at = torch.stack(fine.wcs.world_to_pixel(ra[mine], dec[mine]), -1)
        try:
            coarse = torchfits.read(str(path), hdu=band).double()[None, None]
        except torchfits.HDUNotFoundError:
            return  # no exposure of the tile has this filter
        coarse = F.avg_pool2d(coarse, many)  # the last rows can be left out
        at = (at + 0.5) / many * 2 / at.new_tensor(coarse.shape[:1:-1]) - 1
        how = {"mode": "bilinear", "padding_mode": "border", "align_corners": False}
        values = F.grid_sample(coarse, at[None, None], **how)
        light[y[mine], x[mine]] = values.flatten().float()

    a.maps.mkdir(parents=True, exist_ok=True)
    workers = torch.get_num_threads()
    torch.set_num_threads(1)
    for name in dict.fromkeys(a.bands.split(",")):
        light = torch.full((size, size), math.nan)
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(lambda p: add(p, name.replace("_", " "), light), paths))
        path = a.maps / f"sky_{name}.fits"
        torchfits.write(str(path), light, header=header, overwrite=True)
        seen = int(light.isfinite().sum()) / light.numel()
        print(path.name, f"{seen:.1%} of the square", flush=True)
    torch.set_num_threads(workers)


# ------------------------------------------------------------------ two maps of the same place
def within(light: Tensor, grid: Target, ra: Tensor, dec: Tensor) -> Tensor:
    """The light of a map in the apertures around some places."""
    none = torch.zeros_like(light[None])
    sky = Sky(grid, ("",), light[None, None], none, shared=(none[:, ::2, ::2],))
    return sky.sum("", ra, dec, disc, WIDE)[0]


def of_one_zero(light: Tensor) -> Tensor:
    """Two maps ``(2, H, W)``, the second one moved by a constant so that half of its cells are brighter than in the first."""
    return torch.stack([light[0], light[1] + (light[0] - light[1]).median()])


def alike(light: Tensor, blurs: list[Tensor]) -> Tensor:
    """Two maps ``(2, H, W)``, each with the blur of the other on top of its own, so that both have the same, and one zero.

    The blur of a filter turns with the telescope. If it is not the same on both sides, that alone moves some light of a
    galaxy to its other side. The maps are scaled so that an aperture holds as much of the light of a point as before."""
    (h, w), half = light.shape[1:], [len(b) // 2 for b in blurs]
    size = [n + 2 * sum(half) for n in (h, w)]
    waves = [torch.fft.rfft2(b.double(), s=size) for b in blurs]
    both = torch.fft.irfft2(
        torch.fft.rfft2(light, s=size) * torch.stack(waves[::-1]), s=size
    )
    out = [m[k : k + h, k : k + w] for m, k in zip(both, half[::-1], strict=True)]

    of_both = torch.fft.irfft2(waves[0] * waves[1], s=size)
    side = 2 * sum(half) + 1
    before, after = sum(map(in_aperture, blurs)) / 2, in_aperture(of_both[:side, :side])
    return of_one_zero(torch.stack(out) * before / after)


def of_tile(paths: tuple[Path, Path]) -> tuple[list[dict], dict[str, Tensor]]:
    """A tile in two maps: what was kept of each, with whether the other map sees the places of its sources well and, for
    those of the first map, the light of both maps in the same aperture, with the same blur. And by filter the numbers of
    cells of each brightness with the sums of their squared differences in units of the errors."""
    made, cells = [torch.load(p, weights_only=True) for p in paths], {}
    grid = Tiles(ORDER, CELL, KEPT).target(made[0]["tile"])
    for band in made[0]["bands"]:
        if band not in made[1]["bands"]:
            continue
        light, error = (
            torch.stack(
                [torchfits.read(str(p.with_suffix(".fits")), hdu=name) for p in paths]
            ).double()
            for name in (band, f"{band} error")
        )
        both, level = error.square().sum(0).sqrt(), of_one_zero(light)
        off, bright = ((level[0] - level[1]) / both) ** 2, level.sum(0).abs() / both
        which = torch.bucketize(bright.flatten(), torch.tensor(BRIGHTER).double())
        size = {"minlength": len(BRIGHTER) + 1}
        cells[band] = torch.stack(
            [which.bincount(**size), which.bincount(off.flatten(), **size)]
        )
        for k, t in enumerate(made):
            its, at = 1 - k, (t["sources"]["ra"], t["sources"]["dec"])
            there = read(light[its, None], error[its, None], grid, *at)[1]
            t["sources"][f"{band} seen"] = (there < 2 * error[its].median()).int()
        one = made[0]["sources"]
        mine = one["tile"] == made[0]["tile"]
        blurs = [
            torchfits.read(str(p.with_suffix(".fits")), hdu=f"{band} blur")
            for p in paths
        ]
        for name, m in zip(("here", "there"), alike(light, blurs), strict=True):
            some = torch.full((len(mine),), math.nan)
            some[mine] = within(m, grid, one["ra"][mine], one["dec"][mine]).float()
            one[f"{band} {name}"] = some
    for t, path in zip(made, paths, strict=True):
        corrected(t, path)
    return made, cells


def compare(a: argparse.Namespace) -> None:
    """Two maps from different exposures. Do they differ as much as both state, do they list the same sources, and which
    sources have changed? With the stars of Gaia, what lies in their glare or on their spikes is left out."""
    paths = sorted(a.out.glob("[0-9]*/*.pt"))
    pairs = [(p, a.other / p.relative_to(a.out)) for p in paths]
    pairs = [(one, two) for one, two in pairs if two.exists()]
    many = torch.get_num_threads()
    torch.set_num_threads(1)
    with ThreadPoolExecutor(many) as pool:
        tiles_of_both = list(pool.map(of_tile, pairs))
    bands = in_order(b for _, c in tiles_of_both for b in c)
    names = [f"below {BRIGHTER[0]}"]
    names += [f"{i} to {j}" for i, j in itertools.pairwise(BRIGHTER)]
    names += [f"above {BRIGHTER[-1]}"]
    cells = {b: sum(c[b] for _, c in tiles_of_both if b in c) for b in bands}
    seen = "seen", "beyond", "here", "there"
    lists = [joined([m[0] for m, _ in tiles_of_both], bands, *seen)]
    lists.append(joined([m[1] for m, _ in tiles_of_both], bands, *seen[:2]))
    one, two = lists
    pair = crossmatch_sky(
        *(s[k] for s in lists for k in ("ra", "dec")), radius_arcsec=NEAR, find="mutual"
    )
    i, j = pair.left_index, pair.right_index
    clear = [torch.ones(len(s["ra"]), dtype=torch.bool) for s in lists]
    if a.gaia:  # a piece of a spike or a ghost is not in both
        stars = gaia_shifts(a.gaia, *2 * [when(m[0] for m, _ in tiles_of_both)])
        angles = angles_of(a.plan)
        clear = [in_the_way(s["ra"], s["dec"], stars, angles)[1] > 1 for s in lists]
        clear[1][j] = both = clear[0][i]
        i, j = i[both], j[both]
    north = (one["dec"][i] - two["dec"][j]) * 3.6e6
    east = (one["ra"][i] - two["ra"][j]) * 3.6e6
    east = (east + 6.48e8) % 1.296e9 - 6.48e8  # across the meridian of zero
    away = torch.stack([east * one["dec"][i].deg2rad().cos(), north])
    light: dict = {}
    changes = {}
    for band in bands:
        light[band] = {}
        for kind in ("point", "aperture"):
            f, g = one[f"{band} {kind}"][i].double(), two[f"{band} {kind}"][j].double()
            if kind == "aperture":  # a galaxy with knots has its middle elsewhere
                f, g = (
                    (one[f"{band} {name}"][i] + s[f"{band} beyond"][k]).double()
                    for name, s, k in (("here", one, i), ("there", two, j))
                )
            df, dg = (
                s[f"{band} {kind} error"][k].double() for s, k in ((one, i), (two, j))
            )
            error = torch.hypot(df, dg)
            if kind == "aperture":  # as a point, a galaxy changes with the blur
                changes[band] = ((f - g) / error).nan_to_num(0.0)
            which = torch.bucketize((f + g) / error, torch.tensor(BRIGHTER).double())
            for k, name in enumerate(names[1:], 1):
                it = (which == k) & error.isfinite()
                row = spread(((f - g) / error)[it])
                if row["number"]:
                    row["percent brighter"] = 100 * float(
                        (2 * (f - g) / (f + g))[it].median()
                    )
                    if kind == "point":
                        usual = away[:, it].abs().median()
                        row["apart in mas"] = 1.4826 * float(usual)
                light[band][f"{kind}, {name}"] = row
    most, what = torch.stack(list(changes.values())).abs().max(0)
    changed = torch.nonzero(most > FOUND)[:, 0]
    changed = changed[most[changed].argsort(descending=True)]
    found: list = []
    for s, k, good in ((one, i, clear[0]), (two, j, clear[1])):
        snr = torch.stack([s[f"{b} point"] / s[f"{b} point error"] for b in bands])
        snr, best = snr.nan_to_num(0.0).max(0)
        has = torch.zeros(len(snr), dtype=torch.bool)
        has[k] = True
        seen = torch.stack([s[f"{b} seen"] for b in bands]).gather(0, best[None])[0]
        seen = good & (seen > 0)
        rows = {
            name: {
                "number": int((it & (has | seen)).sum()),
                "in both": int((it & has).sum()),
            }
            for name, it in (
                (name, (snr >= low) & (snr < high))
                for name, (low, high) in CLASSES.items()
            )
        }
        alone = torch.nonzero(~has & seen & (snr >= 10))[:, 0]
        alone = alone[snr[alone].argsort(descending=True)]
        rows["only here"] = [
            {
                "ra": float(s["ra"][n]),
                "dec": float(s["dec"][n]),
                "tile": int(s["tile"][n]),
                "snr": round(float(snr[n]), 1),
                "filter": bands[int(best[n])],
            }
            for n in alone[:1000].tolist()
        ]
        found.append(rows)
    out = {
        "tiles": len(pairs),
        "sources": [len(s["ra"]) for s in lists],
        "cells": {
            b: {
                name: {"number": int(n), "rms": math.sqrt(q / n) if n else None}
                for name, n, q in zip(names, *c.tolist(), strict=True)
            }
            for b, c in cells.items()
        },
        "light of sources": light,
        "changed": [
            {
                "ra": float(one["ra"][i[n]]),
                "dec": float(one["dec"][i[n]]),
                "tile": int(one["tile"][i[n]]),
                "filter": bands[int(what[n])],
                "errors": round(float(list(changes.values())[int(what[n])][n]), 1),
            }
            for n in changed[:1000].tolist()
        ],
        "sources of each": found,
    }
    a.report.write_text(json.dumps(plain(out), indent=1))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    jobs = p.add_subparsers(dest="job", required=True)
    q = jobs.add_parser("plan")
    q.add_argument("out", type=Path)
    for name in ("ra", "dec", "side"):
        q.add_argument(name, type=float)
    q.add_argument("visits", type=int, nargs="+")
    t = jobs.add_parser("tiles")
    for name in ("plan", "out", "scratch"):
        t.add_argument(name, type=Path)
    t.add_argument("--blocks", type=lambda s: {int(n) for n in s.split(",")})
    t.add_argument("--most", type=int, help="tiles of each block")
    test = t.add_mutually_exclusive_group()
    test.add_argument("--halves", action="store_true", help="no true changes")
    test.add_argument("--lights", type=Path, help="more points, on one date only")
    t.add_argument("--device", default="cpu")
    t.add_argument("--share", type=int, default=1, help="processes on this GPU")
    r = jobs.add_parser("report")
    c = jobs.add_parser("compare")
    f = jobs.add_parser("plane")
    named = {r: ("out", "report"), c: ("out", "other", "report"), f: ("out", "maps")}
    for q, names in named.items():
        for name in names:
            q.add_argument(name, type=Path)
    for q in (r, c):
        q.add_argument("--gaia", type=Path, help="stars, as motions.py asks for them")
        q.add_argument("--plan", type=Path, help="tells how the spikes of stars lie")
    for name in ("ra", "dec", "side"):
        f.add_argument(name, type=float)
    f.add_argument("--cell", type=float, default=0.2, help="arcsec")
    f.add_argument("--bands", default=",".join(f"Euclid_{b}" for b in PIXEL))
    a = p.parse_args()
    run = {"plan": plan, "tiles": make, "report": report}
    (run | {"compare": compare, "plane": plane})[a.job](a)


if __name__ == "__main__":
    main()
