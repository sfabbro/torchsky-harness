"""The blur of an exposure from its own stars.

From the ground the air blurs every exposure in its own way, and no public table tells how. Its stars do: each of them is
an exposure of one small sky, a point of light seen through the blur. So the record finds the blur as it finds any sky:
the stars are calibrated on it (place, flux and background), gathered and solved, a few times over.

Gaia tells which stars there are, and which stand alone.
"""

from __future__ import annotations

import csv
import io
import json
import math
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from archive import patiently
from torch import Tensor
from torch.nn import functional as F
from torchsky.experimental.record import (
    Around,
    Exposure,
    Response,
    Sky,
    calibrate,
    gather,
    infer,
    predict,
)
from torchsky.map import Target
from torchsky.wcs import WCS

GAIA = "https://gea.esac.esa.int/tap-server/tap/sync"
FAINT = 20.5  # magnitude of the faintest stars asked for
FINE = 2  # cells per pixel of the table
REACH = 24  # pixels from the middle of a star to the edge of its stamp
ALONE = 3.0  # magnitudes by which every other star on the stamp must be fainter
LEAST, MOST = 4, 40  # stars that make a blur
AWAY = 320  # pixels by which a header can be wrong
COARSE = 4  # pixels per cell of the search for that shift
SPREAD = 0.7  # of the log of a star's light about that of its magnitude: its colour, and where in a cell it lies
# by which the log of the likelihood of the shift must exceed that of any other
CERTAIN = 7.0
CLEAR = 40.0  # signal-to-noise ratio of the faintest star that counts
KNOWN = 0.02  # of its light: how well a table can fit a star
COLOUR = 0.3  # of its light: how well Gaia tells the light of a star beside it
START = 0.3  # of its light: how far the blur may be from the round profile that it starts from
SHAPE = 3.0  # of that profile, Moffat's
POOR = 6.0  # misfit above which the stars do not tell the blur; it is 1 to 1.5, and 2 to 5 among crowded stars
PLACE = 0.1  # pixels: how well the place of a star is known
STRETCH = 5e-3  # by which an exposure may be turned or stretched against its header
# The archive's header of one detector may be turned or stretched by this against the others, and lie this far away, in
# pixels. Over the detectors of a well measured exposure they are off by 1e-4 to 3e-3, and by up to three pixels.
WARP, APART = 2e-3, 3.0


def gaia(ra: float, dec: float, radius: float, path: Path) -> Tensor:
    """Rows ``(ra, dec, motion in ra, motion in dec, epoch, magnitude)`` of the stars around a place, in degrees, mas per
    year, years and Gaia's G. They are kept in ``path``."""
    if not path.exists():
        query = f"""SELECT ra, dec, pmra, pmdec, ref_epoch, phot_g_mean_mag FROM gaiadr4.gaia_source
            WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.7f}, {dec:.7f}, {radius:.5f}))
            AND phot_g_mean_mag < {FAINT}"""
        form = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}
        request = urllib.request.Request(
            GAIA,
            urllib.parse.urlencode(form).encode(),
            headers={"User-Agent": "python-client"},
        )

        def ask() -> str:
            with urllib.request.urlopen(request, timeout=120) as answer:
                return answer.read().decode()

        table = csv.reader(io.StringIO(patiently(ask)))
        next(table)
        path.write_text(json.dumps([[float(v or 0) for v in row] for row in table]))
    return torch.tensor(json.loads(path.read_text()), dtype=torch.float64).view(-1, 6)


@dataclass(frozen=True)
class Stars:
    """What the stars on an exposure tell of it."""

    table: Tensor  # (K, K), the blur with ``FINE`` cells per pixel, pixel included; its mean is that of a unit of light
    fwhm: float  # pixels, of the Gaussian with the same noise-equivalent area
    headers: list[dict]  # of the detectors, which have the stars where they are
    off: float  # pixels from where the archive has a detector to where its stars are, the largest
    # of the stars that were used, by their row in the catalogue
    light: dict[int, float]
    misfit: float  # mean square of their residuals in units of the expected error, for the best quarter of them


def places(e: Exposure, stars: Tensor) -> Tensor:
    """Pixels ``(S, 2)`` of the stars, moved from their epoch to that of the exposure."""
    ra, dec, across, up, epoch, _ = stars.unbind(1)
    years = 2000 + (e.time_mjd - 51544.5) / 365.25 - epoch
    dec = dec + up * years / 3.6e6
    ra = ra + across * years / 3.6e6 / torch.cos(torch.deg2rad(dec))
    wcs = e.wcs if isinstance(e.wcs, WCS) else WCS(dict(e.wcs))
    return torch.stack(wcs.world_to_pixel(ra, dec), 1)


def box() -> Tensor:
    """A pixel on the cells of the table, as an odd number of cells."""
    n = FINE // 2 * 2 + 1
    a = torch.ones(n, dtype=torch.float64)
    if FINE % 2 == 0:  # it covers half of the outer ones
        a[[0, -1]] = 0.5
    return (a[:, None] * a)[None] / FINE**2


def flat(n: int, pitch: float, x: float, y: float) -> dict:
    """A header for ``n`` by ``n`` cells of ``pitch`` pixels, on a sky where a pixel is an arcsec and the star, at the
    0-based cell ``(x, y)``, is the origin."""
    return {
        "NAXIS": 2,
        "NAXIS1": n,
        "NAXIS2": n,
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRPIX1": x + 1,
        "CRPIX2": y + 1,
        "CRVAL1": 0.0,
        "CRVAL2": 0.0,
        "CDELT1": pitch / 3600,
        "CDELT2": pitch / 3600,
        "CUNIT1": "deg",
        "CUNIT2": "deg",
    }


def common_shift(exposures: Sequence[Exposure], stars: Tensor) -> tuple[int, int]:
    """By how many pixels the stars are away from where the headers have them, the same for all detectors of an exposure.

    It is the shift at which the light at the places of the stars is the most like that of stars of their magnitudes, and
    the least like that of any other place: the largest sum of the logs of the two likelihoods' ratio. The zero point is
    searched for too. One star in five may be anything."""
    if not exposures:
        raise ValueError("no detector sees the field")
    reach = AWAY // COARSE
    a = torch.arange(2 * reach + 1)
    zeros = torch.arange(12.0, 26.0, 0.5)
    score = 0.0
    for e in exposures:
        small = F.avg_pool2d((e.data / e.variance.sqrt())[None, None], COARSE)[0, 0]
        light = torch.log((small * COARSE).clamp(min=1))
        # how often a place of the detector has each brightness
        step = 0.25
        often = (
            torch.bincount((light / step).long().flatten(), minlength=1).float() + 0.1
        )
        often = torch.log(often / often.sum() / step)
        light = F.pad(light, [reach] * 4)
        xy = (places(e, stars) / COARSE).round().long()
        rows, columns = small.shape
        inside = ((xy >= 0) & (xy < torch.tensor([columns, rows]))).all(1)
        k = torch.nonzero(inside)[:, 0]
        k = k[torch.argsort(stars[k, 5])][:100]
        x, y = xy[k].T
        there = light[y[:, None, None] + a[:, None], x[:, None, None] + a]
        any_place = often[(there / step).long()]
        expected = -0.4 * math.log(10) * stars[k, 5].float()[:, None, None]
        for n, zero in enumerate(zeros):
            miss = (there - expected - zero) / SPREAD
            star = -(miss**2) / 2 - math.log(SPREAD * math.sqrt(2 * math.pi))
            ratio = torch.log(0.8 * torch.exp(star - any_place) + 0.2).sum(0)
            if n == 0:
                sums = torch.zeros(len(zeros), *ratio.shape)
            sums[n] = ratio
        score = score + sums
    best = score.amax(0)
    v, u = divmod(int(best.argmax()), 2 * reach + 1)
    beside = best.clone()
    beside[max(v - 2, 0) : v + 3, max(u - 2, 0) : u + 3] = -math.inf
    if best[v, u] < beside.max() + CERTAIN:
        raise ValueError("the stars cannot be told from the rest")
    return (u - reach) * COARSE, (v - reach) * COARSE


def shifts(exposures: Sequence[Exposure], stars: Tensor) -> list[tuple[int, int]]:
    """``common_shift`` of every detector by itself where its stars are enough to tell, and that of all otherwise: the
    archive has single detectors 15 arcsec off from the others."""
    together, out = common_shift(exposures, stars), []
    for e in exposures:
        try:
            out.append(common_shift([e], stars))
        except ValueError:
            out.append(together)
    return out


def shifted(header: dict, shift: Sequence[int]) -> dict:
    return header | {
        f"CRPIX{k + 1}": header[f"CRPIX{k + 1}"] + shift[k] for k in (0, 1)
    }


def peaks(e: Exposure, xy: Tensor) -> Tensor:
    """The brightest place within a cell of the search of each of ``xy``: first of the median of all, then of each."""
    a = torch.arange(-COARSE, COARSE + 1)
    value = F.avg_pool2d(F.pad(e.data, [2 * COARSE + 2] * 4)[None, None], 3, 1, 1)[0, 0]
    for together in (True, False):
        x, y = xy.round().long().T + 2 * COARSE + 2
        around = value[y[:, None, None] + a[:, None], x[:, None, None] + a]
        if together:
            around = around.median(0, keepdim=True).values
        best = around.flatten(1).argmax(1)
        moved = torch.stack([best % len(a), best // len(a)], 1) - COARSE
        xy = xy.round() + moved
    return xy


@dataclass(frozen=True)
class Star:
    """A star as an exposure of a point of light at the origin, in units of its light."""

    row: int  # in the catalogue
    part: int  # the detector
    place: tuple[float, float]  # pixels, where the header has it
    shift: tuple[float, float]  # pixels from there to where it is assumed
    light: float
    noise: float  # variance that a unit of ``point`` adds to a value
    point: Exposure
    others: Tensor  # (K, 3), the stars beside it: pixels right and up, and their light


def stamps(part: int, e: Exposure, light: float, stars: Tensor) -> list[Star]:
    """The stars on a detector that stand alone, brightest first."""
    header = places(e, stars)
    size = torch.tensor(e.data.shape[::-1])
    xy = header.clone()
    on = ((xy > REACH) & (xy < size - 1 - REACH)).all(1)
    if not bool(on.any()):
        return []
    xy[on] = peaks(e, xy[on])
    a = torch.arange(-REACH, REACH + 1)
    near = a[:, None] ** 2 + a**2 <= (REACH / 3) ** 2
    pixel = Response(box())
    out = []
    order = torch.argsort(stars[:, 5])
    for k in order[on[order]].tolist():
        beside = (xy - xy[k]).abs().amax(1) < 1.5 * REACH
        beside[k] = False
        if bool((stars[beside, 5] < stars[k, 5] + ALONE).any()):
            continue
        j, i = (int(v) for v in xy[k])
        if min(i, j) < REACH or i >= size[1] - REACH or j >= size[0] - REACH:
            continue
        at = slice(i - REACH, i + REACH + 1), slice(j - REACH, j + REACH + 1)
        data, variance, keep = (m[at].clone() for m in (e.data, e.variance, e.keep))
        if not bool(keep[near].all()) or float(keep.double().mean()) < 0.95:
            continue
        data = (data - data[~near & keep].median()).double()
        flux = float(data[near].sum())
        noise = float(variance[near].sum()) + light * max(flux, 0.0)
        if flux < CLEAR * math.sqrt(noise):
            continue
        # in units of its light, so that every star is an exposure of the same sky
        wcs = flat(2 * REACH + 1, 1.0, REACH, REACH)
        point = Exposure(data / flux, variance.double() / flux**2, wcs, pixel, "", keep)
        place = float(header[k, 0]), float(header[k, 1])
        moved = j - place[0], i - place[1]
        ratio = 10 ** (0.4 * (stars[k, 5] - stars[beside, 5]))
        others = torch.cat([header[beside] - header[k], ratio[:, None]], 1)
        out.append(Star(k, part, place, moved, flux, light / flux, point, others))
        if len(out) == MOST:
            break
    return out


def turned(header: dict, turn: Tensor, shift: Tensor) -> dict:
    """The header of an image whose pixels ``p``, counted from zero, have gone to ``turn @ p + shift``. Its distortion, if it
    has one, goes with it."""
    names = [[f"CD{i}_{k}" for k in (1, 2)] for i in (1, 2)]
    crpix = torch.tensor([header["CRPIX1"], header["CRPIX2"]], dtype=torch.float64)
    crpix = turn @ (crpix - 1) + shift + 1
    cd = torch.tensor([[header[k] for k in row] for row in names], dtype=torch.float64)
    back = torch.linalg.inv(turn)
    cd = cd @ back
    out = header | {f"CRPIX{k + 1}": float(crpix[k]) for k in (0, 1)}
    out |= {names[i][k]: float(cd[i, k]) for i in (0, 1) for k in (0, 1)}
    if "A_ORDER" not in header:
        return out
    # the polynomials of the old pixels, as polynomials of the new ones: they are equal in enough places
    order, unit = header["A_ORDER"], 1e4  # pixels
    powers = [(p, n - p) for n in range(2, order + 1) for p in range(n, -1, -1)]
    a = torch.linspace(-1, 1, order + 2, dtype=torch.float64)
    new = torch.cartesian_prod(a, a)

    def terms(at: Tensor) -> Tensor:
        return torch.stack([at[:, 0] ** p * at[:, 1] ** q for p, q in powers], 1)

    size = torch.tensor([unit ** (p + q) for p, q in powers], dtype=torch.float64)
    old = [[header.get(f"{c}_{p}_{q}", 0.0) for c in "AB"] for p, q in powers]
    bent = terms(new @ back.T) @ (torch.tensor(old, dtype=torch.float64).T * size).T
    fit = torch.linalg.lstsq(terms(new), bent @ turn.T).solution / size[:, None]
    for (p, q), row in zip(powers, fit.tolist(), strict=True):
        out |= {f"A_{p}_{q}": row[0], f"B_{p}_{q}": row[1]}
    return out


def set_right(
    headers: Sequence[dict], origins: Tensor, seen: Sequence[Star], moved: Tensor
) -> list[dict]:
    """The headers with the stars where they are, ``moved`` ``(S, 2)`` pixels from where the headers had them.

    The exposure is shifted, and turned and stretched a little about ``origins``, the pixel of one place of the sky on
    every detector. Each detector may also be shifted, turned and stretched a little by itself, about the middle of its
    stars. A star far from the rest counts little."""
    part = torch.tensor([s.part for s in seen])
    place = torch.tensor([s.place for s in seen], dtype=torch.float64)
    on = F.one_hot(part, len(headers)).double()
    middles = on.T @ place / on.sum(0)[:, None].clamp(min=1)
    one = torch.ones(len(seen), 1, dtype=torch.float64)
    every = torch.cat([place - origins[part], one], 1)
    own = torch.cat([place - middles[part], one], 1)
    design = torch.cat([every, (on[:, :, None] * own[:, None]).flatten(1)], 1)
    free = [STRETCH, STRETCH, math.inf] + [WARP, WARP, APART] * len(headers)
    prior = torch.diag(torch.tensor(free, dtype=torch.float64) ** -2)
    fit = torch.zeros(design.shape[1], 2, dtype=torch.float64)
    fit[2] = moved.median(0).values
    for _ in range(30):  # Student's distribution with three degrees of freedom
        miss = (moved - design @ fit) / PLACE
        weight = (4 / (3 + miss.square().sum(1)) / PLACE**2)[:, None]
        fit = torch.linalg.solve(
            design.T @ (weight * design) + prior, design.T @ (weight * moved)
        )
    fit = fit.view(-1, 3, 2)
    out = []
    for j, header in enumerate(headers):
        all_of_them, alone = fit[0], fit[1 + j]
        turn = torch.eye(2, dtype=torch.float64) + (all_of_them[:2] + alone[:2]).T
        shift = all_of_them[2] - origins[j] @ all_of_them[:2]
        shift = shift + alone[2] - middles[j] @ alone[:2]
        fixed = turned(header, turn, shift) | {"RADESYS": "ICRS"}  # Gaia's frame
        out.append({k: v for k, v in fixed.items() if k not in ("EQUINOX", "RADECSYS")})
    return out


def round_profile(n: int, fwhm: float) -> Tensor:
    """Moffat's profile on ``n`` by ``n`` cells of ``1 / FINE`` pixels, per pixel; ``fwhm`` is in pixels."""
    a = (torch.arange(n, dtype=torch.float64) - n // 2) / FINE
    core = fwhm / 2 / math.sqrt(2 ** (1 / SHAPE) - 1)
    out = (1 + (a[:, None] ** 2 + a**2) / core**2) ** -SHAPE
    return out / out.sum() * FINE**2


def beside(star: Star, table: Tensor) -> Tensor:
    """The light of the other stars on a stamp, if all have the blur ``table`` ``(n, n)``."""
    x, y, light = star.others.unbind(1)
    a = torch.arange(-REACH, REACH + 1, dtype=torch.float64)
    # -1 and 1 are the outer edges of the table
    x, y = ((a - at[:, None]) * FINE * 2 / len(table) for at in (x, y))
    shape = len(light), len(a), len(a)
    where = torch.stack([x[:, None].expand(shape), y[:, :, None].expand(shape)], -1)
    tables = table[None, None].expand(len(light), 1, -1, -1)
    seen = F.grid_sample(tables, where, mode="bicubic", align_corners=False)[:, 0]
    return torch.einsum("k,kyx->yx", light, seen)


def half_width(star: Exposure) -> float:
    """Full width at half maximum of a star, pixels, from the number of values above half of the highest."""
    middle = star.data[REACH - 8 : REACH + 9, REACH - 8 : REACH + 9]
    return 2 * math.sqrt(float((middle > middle.max() / 2).sum()) / math.pi)


def look(
    parts: Sequence[tuple[Exposure, float]], stars: Tensor, rounds: int = 4
) -> Stars:
    """What the ``stars`` around an exposure, the rows of ``gaia``, tell of its blur, its pointing and its zero point.

    ``parts`` are its detectors, above their background and turned alike, each with the variance that a unit of light adds
    to a value. Fails where fewer than ``LEAST`` stars can be used."""
    away = shifts([e for e, _ in parts], stars)
    parts = [
        (replace(e, wcs=shifted(dict(e.wcs), by)), light)
        for (e, light), by in zip(parts, away, strict=True)
    ]
    seen = [s for j, (e, light) in enumerate(parts) for s in stamps(j, e, light, stars)]
    seen = sorted(seen, key=lambda s: s.noise)[:MOST]  # the brightest
    if len(seen) < LEAST:
        raise ValueError(f"only {len(seen)} stars are bright and alone")
    n = 2 * FINE * REACH + 1
    target = Target(flat(n, 1 / FINE, n // 2, n // 2))
    width = float(torch.tensor([half_width(s.point) for s in seen]).median())
    kernel = gather([seen[0].point], target).kernel
    start = round_profile(n, width)[None, None]
    prior = Sky(target, ("",), start, (START * start[0]) ** 2 + 1e-14, kernel)
    sky, reach = replace(prior, variance=None), 2.0
    for _ in range(rounds):
        fits = []
        for star in seen:
            model = predict(sky, star.point).nan_to_num().clamp(min=0)
            others = beside(star, sky.mean[0, 0]).clamp(min=0)
            noise = star.point.variance + star.noise * (model + others)
            noise = noise + (KNOWN * model) ** 2 + (COLOUR * others) ** 2
            lit = replace(star.point, data=star.point.data - others, variance=noise)
            try:
                (fit,), row = calibrate([lit], sky, reach_arcsec=reach, reference=True)
            except (RuntimeError, ValueError):  # not a star, or not one alone
                continue
            miss = (fit.data - predict(sky, fit)) ** 2 / fit.variance
            fits.append(
                (star, fit, row, float(miss[fit.keep & miss.isfinite()].mean()))
            )
        if len(fits) < LEAST:
            raise ValueError(f"only {len(fits)} stars resemble each other")
        # in front of a galaxy most of the stars stand on uneven light, so the best quarter tells how well a star can fit
        best = float(torch.tensor([f[3] for f in fits]).quantile(0.25))
        middle = max(best, 1.0)
        fits = [f for f in fits if f[3] <= 2 * middle]
        record = gather([f[1] for f in fits], target, sky=sky)
        sky = infer(record, Around(prior, iterations=60))
        sky = replace(sky, mean=sky.mean / sky.mean.sum() * FINE**2, variance=None)
        reach = 0.0
    if middle > POOR:
        raise ValueError(f"no blur explains the stars: their misfit is {middle:.1f}")
    table = sky.mean[0, 0]
    area = float(table.sum() ** 2 / (table**2).sum()) / FINE**2
    # a star that lies ``d`` pixels right of the origin of its stamp has to move by ``-d`` to be on it
    names = ("dx_arcsec", "dy_arcsec")
    moved = torch.tensor(
        [
            [s.shift[k] - float(row[n][0]) for k, n in enumerate(names)]
            for s, _, row, _ in fits
        ],
        dtype=torch.float64,
    )
    origins = torch.stack([places(e, stars[:1])[0] for e, _ in parts])
    return Stars(
        table.float(),
        math.sqrt(area / (4 * math.pi) * 8 * math.log(2)),
        set_right(
            [dict(e.wcs) for e, _ in parts], origins, [f[0] for f in fits], moved
        ),
        max(math.hypot(*by) for by in away),
        {s.row: s.light * float(row["gain"][0]) for s, _, row, _ in fits},
        middle,
    )
