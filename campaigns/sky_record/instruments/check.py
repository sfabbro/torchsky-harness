"""Does an entry of torchsky's table of instruments hold on real files?

An entry says how a camera's values become light and noise, and how far off the place, the scale and the blur of an exposure
may be. Every camera so far had something that its documents do not say. So this holds each statement against real exposures:

* noise: how much two values that are close to each other differ away from all sources, and how much the light of points at
  empty places scatters, over what the stated errors make of it;
* place: how far the bright sources lie from their places in a list, and the exposures of a band from each other, in arcsec;
* light: the scale of every exposure against the others of its band, how much the light of a source differs from one to the
  next then, over its noise where it is faint and as a share of it where it is bright, and its light over that of the list. The
  exposures are lined up before, and only sources that two of them show count, as no cosmic ray is;
* blur: what a fit of level, light and place leaves of lone bright stars, as a share of each star.

usage: check.py OUT.json FILES... [--blurs FOLDER [--modes N] | --measure-blur PIXELS] [--list LIST.csv]
                [--instruments MINE.toml] [--at RA DEC] [--side CELLS] [--cell ARCSEC]

``OUT.json`` gets the numbers of every exposure. What is printed is a table with one line for each band. It says how much was
found, with the error of one exposure, "of" how much the entry states, and in brackets from how many sources or stars. The two
scatters of the noise are those of the middle 68% and the root mean square, and right is one, as for the light of faint sources.

``LIST.csv`` holds sources with known places: ``ra`` and ``dec`` in degrees, and if they are there ``pmra`` and ``pmdec`` in
milliarcsec a year from ``ref_epoch`` on, as Gaia calls them, and ``microjansky``. Without it, places are not judged.
``--measure-blur`` measures the blur of every exposure from this list, out to so many pixels, for cameras without a public one.
The list then has to hold stars, and only their light is compared from one exposure to the next, because a galaxy has another
light as a point through every blur. ``--modes`` lets a public blur change over the detector in so many shapes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import Tensor
from torchsky.catalogs import crossmatch_sky
from torchsky.experimental.psf import StarField, measure_psf
from torchsky.experimental.record import Exposure, Fluxes, Positive, Record, Response, calibrate, gather, infer
from torchsky.experimental.render import PSFModes, Renderer
from torchsky.experimental.telescopes import open_exposures
from torchsky.map import Target
from torchsky.wcs import WCS

SOURCE, BRIGHT, STAR = 5.0, 20.0, 100.0  # standard deviations of a source, of one that tells a place, and of one that tells a blur
SEEN = 3.0  # of a source that an exposure shows
DARK = 0.1  # of the error of a value: light that leaves a place empty
PLACES = 1000  # empty ones that are measured
FEW = 5  # values that tell no scatter
LONE = 6.0  # widths of the blur to the next source
FAINT = 10.0  # the least signal to noise of a source whose light is compared, and
STRONG = 30.0  # of one that tells how wrong the light is beside its noise
MICROJANSKY = math.radians(1 / 3600) ** 2 * 1e12  # one MJy/sr over one square arcsec
MEDIAN = math.sqrt(math.pi / 2)  # the error of a median over that of a mean


def read_list(path: Path) -> dict[str, Tensor]:
    with path.open() as file:
        rows = list(csv.DictReader(file))
    names = "ra", "dec", "pmra", "pmdec", "ref_epoch", "microjansky"
    return {n: torch.tensor([float(r.get(n) or "nan") for r in rows], dtype=torch.float64) for n in names}


def places(listed: dict[str, Tensor], mjd: float | None) -> tuple[Tensor, Tensor]:
    """Where the listed sources are on a date."""
    ra, dec = listed["ra"], listed["dec"]
    if mjd is None:
        return ra, dec
    years = 2000 + (mjd - 51544.5) / 365.25 - listed["ref_epoch"].nan_to_num(2017.5)  # that of Gaia DR4
    east, north = ((years * listed[n] / 3.6e6).nan_to_num() for n in ("pmra", "pmdec"))
    return ra + east / torch.cos(torch.deg2rad(dec)), dec + north


def grid(ra: float, dec: float, cell: float, side: int) -> Target:
    return Target(
        {"NAXIS": 2, "NAXIS1": side, "NAXIS2": side, "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN"}
        | {"CRVAL1": ra, "CRVAL2": dec, "CRPIX1": (side + 1) / 2, "CRPIX2": (side + 1) / 2}
        | {"CDELT1": -cell / 3600, "CDELT2": cell / 3600, "CUNIT1": "deg", "CUNIT2": "deg"}
    )


def pitch(wcs: WCS) -> float:
    """The side of a cell or pixel, arcsec."""
    return 3600 * float(wcs.pixel_area()) ** 0.5


def width(kernel: Tensor) -> float:
    """Of a blur at half its height, in cells, if it is a Gaussian."""
    return math.sqrt(2 * math.log(2) / math.pi / float(kernel.double().square().sum()))


def scatter(z: Tensor) -> float:
    """The standard deviation, from the middle 68%."""
    n = len(z)
    if n < FEW:
        return math.nan
    # where the two quantiles of a normal distribution stand among n values (Blom 1958)
    low = (0.1587 * (n + 0.25) - 0.625) / (n - 1)
    below, above = torch.quantile(z, z.new_tensor([low, 1 - low]))
    return float(above - below) / 2


class Look:
    """One exposure by itself: its record, and the sources that it shows."""

    def __init__(self, exposure: Exposure, target: Target) -> None:
        self.exposure, self.target, self.band = exposure, target, exposure.band
        self.record = gather([exposure], target)
        found = self.record.detect(self.band, SOURCE, beside=True)
        self.ra, self.dec, self.flux, self.snr = (found[k].double() for k in ("ra_deg", "dec_deg", "flux", "snr"))
        self.x, self.y = target.wcs.world_to_pixel(self.ra, self.dec)
        self.cell, self.pixel = pitch(target.wcs), pitch(exposure.wcs)
        self.kernel = self.record.kernel[0, 0].double()
        self.fwhm = width(self.kernel)

    def near(self) -> float:
        """How far off a listed source may be, in arcsec."""
        return 3 * (self.exposure.pointing_error or 0) + self.fwhm * self.cell

    def reach(self) -> Tensor:
        """How far from each source its light is above ``DARK`` of the error of a value, in cells. Beyond the table of the
        blur it is taken to fall with the cube of the distance, as light does that the edge of a mirror bends."""
        span = torch.arange(len(self.kernel), dtype=torch.float64) - len(self.kernel) // 2
        far = torch.hypot(span[:, None], span).flatten()
        order = torch.argsort(far, descending=True)
        far, light = far[order], torch.cummax(self.kernel.flatten()[order].abs(), 0).values
        inside = far <= len(span) // 2
        far, light = far[inside], light[inside]
        e = self.exposure
        least = DARK * float(e.variance[e.keep].median().sqrt()) * self.cell**2 / self.flux.clamp(min=1e-30)
        first = torch.searchsorted(light, least).clamp(max=len(far) - 1)
        return far[first] * (light[0] / least).clamp(min=1) ** (1 / 3) + 1

    def noise(self) -> dict[str, float]:
        e, side = self.exposure, self.target.shape[0]
        rows, columns = torch.nonzero(e.keep, as_tuple=True)
        x, y = self.target.wcs.world_to_pixel(*e.wcs.pixel_to_world(columns.double(), rows.double()))
        inside = (x > 0) & (x < side - 1) & (y > 0) & (y < side - 1)
        x, y, rows, columns = x[inside], y[inside], rows[inside], columns[inside]
        reach, free = self.reach().square(), torch.ones(len(x), dtype=torch.bool)
        for some in torch.arange(len(x)).split(20000):
            apart = (x[some, None] - self.x) ** 2 + (y[some, None] - self.y) ** 2
            free[some] = (apart > reach).all(1)
        x, y, rows, columns = x[free], y[free], rows[free], columns[free]
        z = torch.full(e.data.shape, math.nan, dtype=torch.float64)
        z[rows, columns] = (e.data[rows, columns] / e.variance[rows, columns].sqrt()).double()
        level = float(z[rows, columns].median())
        z = (z[:, 2:] - z[:, :-2]).flatten() / math.sqrt(2)  # two values that are close have one level
        z = z[torch.isfinite(z)].sort().values
        # places that share no light, among those with values
        taken: list[int] = []
        least = 3 * self.fwhm
        for i in torch.randperm(len(x), generator=torch.Generator().manual_seed(1))[:20000].tolist():
            if not bool((torch.hypot(x[taken] - x[i], y[taken] - y[i]) < least).any()):
                taken.append(i)
            if len(taken) == PLACES:
                break
        ra, dec = self.target.wcs.pixel_to_world(x[taken], y[taken])
        found = self.record.measure(self.band, torch.cat([ra, self.ra]), torch.cat([dec, self.dec]), background="own")
        points = (found.flux / found.error)[: len(taken)].double()
        points = points[torch.isfinite(points)]
        return {
            "values": scatter(z),
            "values_rms": float(z[len(z) // 2000 : len(z) - len(z) // 2000].square().mean().sqrt()) / 0.994,  # a normal one
            "level": level,
            "points": scatter(points),
            "middle": float(points.median()) if len(points) else math.nan,
            "places": len(points),
        }

    def place(self, ra: Tensor, dec: Tensor) -> dict[str, float]:
        bright = self.snr > BRIGHT
        x, y = self.ra[bright], self.dec[bright]
        pairs = crossmatch_sky(x, y, ra, dec, radius_arcsec=self.near(), find="mutual")
        i, j = pairs.left_index, pairs.right_index
        out: dict[str, float] = {"sources": len(i)}
        if len(i):
            off = {"east": (x[i] - ra[j]) * torch.cos(torch.deg2rad(y[i])), "north": y[i] - dec[j]}
            for name, v in off.items():
                out |= {name: 3600 * float(v.median()), f"{name}_error": 3600 * MEDIAN * scatter(v) / math.sqrt(len(v))}
        return out

    def draw(self, size: int, n: int) -> Callable[[Tensor, Tensor, Tensor], Tensor]:
        """Stars of unit light, each on a stamp of its own ``size``, as the exposure blurs them."""
        psf, weights = self.exposure.response.psf, self.exposure.response.weights
        assert isinstance(psf, PSFModes)
        wide, step = math.ceil(math.sqrt(n)), size + psf.reach + 2
        canvas = Renderer(psf, (wide * step, wide * step), levels=1)
        slot = torch.stack([torch.arange(n) % wide, torch.arange(n) // wide], 1) * step
        cut = torch.arange(size)
        rows, columns = slot[:, 1, None, None] + cut[:, None], slot[:, 0, None, None] + cut

        def drawn(x: Tensor, y: Tensor, corner: Tensor) -> Tensor:
            share = weights(x, y) if callable(weights) else x.new_ones(1) if weights is None else weights
            at = torch.stack([x, y], 1) - corner + slot
            return canvas(at, x.new_zeros(n, 2, 2), share.to(x).expand(n, psf.n_modes))[rows, columns]

        return drawn

    def blur(self, ra: Tensor, dec: Tensor) -> dict[str, float]:
        e, out = self.exposure, {"stars": 0}
        if not isinstance(e.response.psf, PSFModes) or not len(self.x):
            return out
        apart = torch.hypot(self.x[:, None] - self.x, self.y[:, None] - self.y).fill_diagonal_(math.inf)
        lone = (self.snr > STAR) & (apart.amin(1) > LONE * self.fwhm)
        pairs = crossmatch_sky(self.ra[lone], self.dec[lone], ra, dec, radius_arcsec=self.near(), find="mutual")
        x, y = (v[pairs.left_index] for v in e.wcs.world_to_pixel(self.ra[lone], self.dec[lone]))
        half = max(3, round(1.5 * self.fwhm * self.cell / self.pixel))
        size = 2 * half + 1
        corner = torch.stack([x, y], 1).round().long() - half
        limit = torch.tensor([e.data.shape[1], e.data.shape[0]]) - size
        fits = ((corner >= 0) & (corner <= limit)).all(1)
        x, y, corner = x[fits], y[fits], corner[fits]
        cut = torch.arange(size)
        rows, columns = corner[:, 1, None, None] + cut[:, None], corner[:, 0, None, None] + cut
        whole = e.keep[rows, columns].flatten(1).all(1)
        x, y, corner, rows, columns = x[whole], y[whole], corner[whole], rows[whole], columns[whole]
        n = len(x)
        if not n:
            return out
        data, variance = e.data[rows, columns].double(), e.variance[rows, columns].double()
        photon = torch.as_tensor(e.photon).double().expand(e.data.shape)[rows, columns]
        drawn, step = self.draw(size, n), 0.05
        for _ in range(8):  # the place is not linear
            light = drawn(x, y, corner)
            slopes = [
                (drawn(x + a, y + b, corner) - drawn(x - a, y - b, corner)) / (2 * step)
                for a, b in ((step, 0.0), (0.0, step))
            ]
            design = torch.stack([torch.ones_like(light), light, *slopes], -1).view(n, -1, 4)
            inverse = torch.linalg.pinv(design)
            found = inverse @ data.view(n, -1, 1)
            move = (found[:, 2:, 0] / found[:, 1]).clamp(-0.5, 0.5)
            x, y = x + move[:, 0], y + move[:, 1]
            if float(move.abs().max()) < 1e-3:
                break
        star = found[:, 1, :, None] * light
        left = data - (design @ found).view_as(data)
        # The noise of the values is no error of the blur: its part, which the fit did not take up, comes off.
        kept = 1 - torch.einsum("npk,nkp->np", design, inverse).view_as(data)
        error = (left.square() - (variance + photon * star.clamp(min=0)) * kept).sum((1, 2)) / star.square().sum((1, 2))
        middle = float(error.median())
        return out | {"stars": n, "left": math.copysign(math.sqrt(abs(middle)), middle)}


def light(
    exposures: list[Exposure], records: list[Record], stars: tuple[Tensor, Tensor] | None = None
) -> list[dict[str, float]]:
    """How the exposures of a band agree with each other: how far each one's places are from those of all of them, to the east
    and to the north, how far its scale is, and how much the light of sources differs then.

    ``scatter`` holds it over the noise, for faint sources. ``wrong`` is the share of the light of bright ones that is wrong
    beside the noise, one number for the band: the error of the blur. It counts all sources that two exposures show, as no cosmic
    ray is, or the ``stars`` among them. Their light is measured about a sky that fits all exposures. This takes out how the light
    of a star depends on its place in a pixel, which reaches 3% where a blur is hardly wider than a pixel."""
    whole = records[0]
    for r in records[1:]:
        whole = whole + r
    [band], target = whole.bands, whole.target
    lined, table = calibrate(exposures, infer(whole, Positive()), gain_error=0.0)
    whole = gather(lined, target)
    found = whole.detect(band, SOURCE, beside=True)
    at = found["ra_deg"], found["dec_deg"]
    alone = [gather([e], target).measure(band, *at, background="own") for e in lined]
    counted = sum((m.flux > SEEN * m.error).long() for m in alone) > 1
    if stars is not None:
        near = width(whole.kernel[0, 0]) * pitch(target.wcs)
        pairs = crossmatch_sky(*(v.double() for v in at), *stars, radius_arcsec=near)
        counted &= torch.zeros_like(counted).index_fill(0, pairs.left_index, True)
    sky = infer(whole, Positive())
    exact = [replace(e, response=replace(e.response, error=0.0)) for e in lined]
    about = [gather([e], target, sky=sky).measure(band, *at, about=sky, background="own") for e in exact]
    faint, strong = (Compared.of(m, counted) for m in (alone, about))
    wrong = strong.wrong()
    faint, strong = faint.scaled(0.0), strong.scaled(wrong)
    (z, snr), (y, bright) = faint.off(0.0), strong.off(wrong)
    scale, scale_error = strong.scale_of(wrong) if int((bright >= STRONG).sum()) >= FEW else faint.scale_of(0.0)
    out = []
    # The table says how far each exposure has to move along the cells of the target, on which east is to the left.
    for i in range(len(lined)):
        some = (snr >= FAINT) & (snr < STRONG) & torch.isfinite(z[i])
        row = {"scale": scale[i], "scale_error": scale_error[i]}
        row |= {"east": table["dx_arcsec"][i], "north": -table["dy_arcsec"][i]}
        row |= {f"{k}_error": table[f"{name}_arcsec_error"][i] for k, name in (("east", "dx"), ("north", "dy"))}
        row |= {"sources": some.sum(), "scatter": scatter(z[i, some]), "wrong": wrong}
        row |= {"bright": ((bright >= STRONG) & torch.isfinite(y[i])).sum()}
        out.append({k: v.item() if isinstance(v, Tensor) else v for k, v in row.items()})
    return out


@dataclass(frozen=True)
class Compared:
    """The light of sources in several exposures, ``(exposures, sources)``, whose ``error`` is infinite where one shows
    nothing, and the ``scale`` of each exposure, ``(exposures, 1)``."""

    flux: Tensor
    error: Tensor
    scale: Tensor

    @classmethod
    def of(cls, measured: list[Fluxes], counted: Tensor) -> Compared:
        flux, error = (torch.stack([getattr(m, k) for m in measured]).double()[:, counted] for k in ("flux", "error"))
        error = torch.where(torch.isfinite(flux) & torch.isfinite(error), error, math.inf)
        return cls(flux.nan_to_num(), error, torch.ones(len(flux), 1, dtype=torch.float64))

    def common(self, wrong: float) -> tuple[Tensor, Tensor, Tensor]:
        """The light that all exposures agree on, the variance of each one's, and the signal to noise of one."""
        light, variance = self.flux.new_zeros(self.flux.shape[1]), self.error.square()
        for _ in range(10):  # the error of the blur goes with the light
            weight = 1 / (self.error.square() + (wrong * light).square())
            light = (self.scale * self.flux * weight).sum(0) / (self.scale.square() * weight).sum(0)
        variance = self.error.square() + (wrong * light).square()
        noise = (torch.isfinite(self.error).sum(0) / self.error.pow(-2).sum(0)).sqrt()
        return light.nan_to_num(), variance, (light / noise).nan_to_num()

    def off(self, wrong: float) -> tuple[Tensor, Tensor]:
        """How far the light of each exposure is from the common one, over its error, and the signal to noise of a source.
        One that a single exposure shows says nothing."""
        light, variance, snr = self.common(wrong)
        shared = self.scale.square() / (self.scale.square() / variance).sum(0)  # what the common light takes of the variance
        left = (variance - shared) / variance
        z = (self.flux - self.scale * light) / (variance * left).sqrt()
        return torch.where(torch.isfinite(self.error) & (left > 1e-9), z, math.nan), snr

    def scale_of(self, wrong: float) -> tuple[Tensor, Tensor]:
        """The scale of each exposure and its error."""
        light, variance, snr = self.common(wrong)
        some = (snr > FAINT) & (torch.isfinite(self.error).sum(0) > 1)
        return self.scale, MEDIAN / (light[some].square() / variance[:, some]).sum(1).sqrt()

    def scaled(self, wrong: float) -> Compared:
        """With the scales that fit."""
        out = self
        for _ in range(20):
            light, variance, snr = out.common(wrong)
            some = (snr > FAINT) & (torch.isfinite(self.error).sum(0) > 1)
            weight = light[some] / variance[:, some].sqrt()
            scale = torch.stack([middle(f / light[some], w) for f, w in zip(self.flux[:, some], weight, strict=True)])
            out = replace(self, scale=scale / scale.log().mean().exp())
        return out

    def wrong(self) -> float:
        """The share of the light that has to be wrong for bright sources to differ as they do."""
        low, high = 0.0, 1.0
        for _ in range(20):
            share = (low + high) / 2
            z, snr = self.scaled(share).off(share)
            z = z[:, snr >= STRONG]
            size = scatter(z[torch.isfinite(z)])
            if math.isnan(size):
                return math.nan
            low, high = (share, high) if size > 1 else (low, share)
        return low


def middle(values: Tensor, weights: Tensor) -> Tensor:
    """The weighted median, ``(1,)``, or one if there is none."""
    order = torch.argsort(values)
    total = torch.cumsum(weights[order], 0)
    if not len(total) or not float(total[-1]) > 0:
        return torch.ones(1, dtype=torch.float64)
    return values[order[torch.searchsorted(total, total[-1:] / 2)]]


def against(k: Look, ra: Tensor, dec: Tensor, microjansky: Tensor) -> dict[str, float]:
    """The light of the listed sources over what the list says."""
    x, y = k.target.wcs.world_to_pixel(ra, dec)
    side = k.target.shape[0]
    use = torch.isfinite(microjansky) & (x > 0) & (y > 0) & (x < side - 1) & (y < side - 1)
    found = k.record.measure(k.band, ra[use], dec[use], background="own")
    ratio = MICROJANSKY * found.flux.double() / microjansky[use]
    sure = found.flux / found.error > BRIGHT
    middle = float(ratio[sure].median()) if bool(sure.any()) else math.nan
    return {"listed": int(sure.sum()), "over_list": middle, "over_list_scatter": scatter(ratio[sure])}


def judge(
    exposures: Iterable[Exposure], target: Target, listed: dict[str, Tensor] | None = None, stars: bool = False
) -> list[dict]:
    """One row for each exposure. With ``stars``, only the light of the listed sources is compared from one to the next."""
    points = places(listed, None) if stars and listed is not None else None
    rows: list[dict] = []
    bands: dict[str, list[tuple[dict, Exposure, Record]]] = {}
    for e in exposures:
        start, k = time.perf_counter(), Look(e, target)
        row = {"band": e.band, "used": float(e.keep.double().mean()), "sources": len(k.ra), "fwhm": k.fwhm * k.cell}
        row |= {"pointing_error": e.pointing_error, "gain_error": e.gain_error, "error": e.response.error}
        row |= {"noise": k.noise()}
        if listed is not None:
            at = places(listed, e.time_mjd)
            row |= {"place": k.place(*at), "blur": k.blur(*at)}
            if bool(torch.isfinite(listed["microjansky"]).any()):
                row["light"] = against(k, *at, listed["microjansky"])
        bands.setdefault(e.band, []).append((row, e, k.record))
        row["seconds"] = time.perf_counter() - start
        rows.append(row)
        print(json.dumps(row), file=sys.stderr, flush=True)
    for same in bands.values():
        if len(same) > 1:
            rows_, *seen = zip(*same, strict=True)
            for row, found in zip(rows_, light(*map(list, seen), points), strict=True):
                row["light"] = found | row.get("light", {})
    return rows


def table(rows: list[dict]) -> str:
    """One line for each band, as Markdown: what its exposures show, of what the entry states."""

    def mean(values: Iterable[float | None]) -> float:
        known = [v for v in values if v is not None and math.isfinite(v)]
        return sum(known) / len(known) if known else math.nan

    def say(form: str, *numbers: float | str | None) -> str:
        """The numbers, or nothing if the first is not known."""
        first, *rest = (math.nan if v is None else v for v in numbers)
        return "" if math.isnan(first) else form.format(first, *rest)

    def beside(error: float) -> str:
        return f" ± {error:.3f}" if math.isfinite(error) else ""

    heads = "Band", "Exposures", "Scatter of values", "of points", "Off the list, arcsec", "Off each other, arcsec"
    heads += "Scale off by", "Over the list", "Faint light", "Bright light off by", "Blur leaves"
    out = ["| " + " | ".join(heads) + " |", "|" + " --- |" * len(heads)]
    for band in dict.fromkeys(r["band"] for r in rows):
        same = [r for r in rows if r["band"] == band]
        noise, place, flux, blur = ([r.get(k, {}) for r in same] for k in ("noise", "place", "light", "blur"))
        n, one = len(same), same[0]
        ways = "east", "north"
        off, apart = (mean(p[k] ** 2 for p in where for k in ways if k in p) ** 0.5 for where in (place, flux))
        scale = mean((f["scale"] - 1) ** 2 for f in flux if "scale" in f) ** 0.5
        apart, scale = (v * math.sqrt(n / max(n - 1, 1)) for v in (apart, scale))  # one is their own middle
        doubt, near = (mean(p[f"{k}_error"] ** 2 for p in where for k in ways if k in p) ** 0.5 for where in (place, flux))
        loose = mean(f["scale_error"] ** 2 for f in flux if "scale" in f) ** 0.5
        values, wide, points = (mean(v[k] for v in noise) for k in ("values", "values_rms", "points"))
        faint, bright = (max(f.get(k, 0) for f in flux) for k in ("sources", "bright"))
        cells = [band, str(n), say("{:.2f}, {:.2f}", values, wide), say("{:.2f}", points)]
        cells += [say("{:.3f}{} of {:g} ({})", off, beside(doubt), one["pointing_error"], sum(p["sources"] for p in place if p))]
        cells += [say("{:.3f}{} of {:g}", apart, beside(near), one["pointing_error"])]
        cells += [say("{:.1%} ± {:.1%} of {:.1%}", scale if math.isfinite(loose) else None, loose, one["gain_error"])]
        cells += [say("{:.3f} ({})", mean(f.get("over_list") for f in flux), max(f.get("listed", 0) for f in flux))]
        cells += [say("{:.2f} ({})", mean(f.get("scatter") for f in flux), faint)]
        cells += [say("{:.1%} of {:.1%} ({})", flux[0].get("wrong"), mean(r["error"] for r in same), bright)]
        cells += [say("{:.1%} ({})", mean(b.get("left") for b in blur), sum(b.get("stars", 0) for b in blur))]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("files", nargs="+", type=Path)
    how = p.add_mutually_exclusive_group()
    how.add_argument("--blurs", type=Path)
    how.add_argument("--measure-blur", type=int, metavar="PIXELS")
    p.add_argument("--modes", type=int, default=1, help="shapes of a public blur that follow its change over the detector")
    p.add_argument("--list", type=Path)
    p.add_argument("--instruments", type=Path)
    p.add_argument("--at", type=float, nargs=2, metavar=("RA", "DEC"), help="else the middle of the first exposure")
    p.add_argument("--side", type=int, default=1500)
    p.add_argument("--cell", type=float, help="else a third of the blur, or a pixel, or half of one if the blur is measured")
    a = p.parse_args()
    listed = read_list(a.list) if a.list else None

    def measured(e: Exposure) -> Response:
        if listed is None:
            p.error("--measure-blur needs --list")
        field = StarField.of(e, *places(listed, e.time_mjd))
        return measure_psf(field, a.measure_blur, max_order=1, max_stars=120).response

    blurs = measured if a.measure_blur else a.blurs
    first = open_exposures(a.files[0], blurs, device="meta", instruments=a.instruments)[0]
    rows, columns = first.data.shape
    middle = first.wcs.pixel_to_world(*(torch.tensor((v - 1) / 2, dtype=torch.float64) for v in (columns, rows)))
    share, psf = 0.5, first.response.psf
    if not a.measure_blur and isinstance(psf, PSFModes):
        share = min(1.0, width(psf.modes[0] / psf.modes[0].sum()) / psf.oversample / 3)
    target = grid(*(a.at or map(float, middle)), a.cell or share * pitch(first.wcs), a.side)
    names = []

    def opened() -> Iterator[Exposure]:
        for file in a.files:
            for e in open_exposures(file, blurs, target=target, modes=a.modes, instruments=a.instruments):
                names.append(file.name)
                yield e

    rows = judge(opened(), target, listed, stars=a.measure_blur is not None)
    out = [{"file": n} | row for n, row in zip(names, rows, strict=True)]
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(table(out))


if __name__ == "__main__":
    main()
