"""Every source of a map on two dates of Euclid's visible camera: how far it moved, and how much its light changed.

``survey.py tiles`` asks ``between`` about every tile that two dates show, once their exposures are in their places and about
one sky of both. The answers come from ``Record.motion`` and ``Record.change`` of torchsky.

usage: motions.py DATES_DIR OUT.json --gaia GAIA.csv [--plan PLAN.json] [--colours SOURCES.fits]
                  [--near NAME=TABLE.csv ...]
           all tiles together: whether galaxies stand still, whether stars move as Gaia says, what moved, and what became
           brighter or fainter, came or went. The table is what Gaia's archive gives for ``ADQL`` with the place and its
           radius in degrees. The plan of a survey says how the telescope was turned on each visit, and so where the
           spikes of bright stars lie. ``--colours`` takes out what the colour of a source does to its place, with the
           list of all sources from ``survey.py report``. ``--near`` names the match of each source that stands out in
           any table with ``ra`` and ``dec``: within half an arcsec, or twice the ``error`` in arcsec that it gives.
           If the tiles got points of known light, the report says how many of them it has found

The blur of the camera is not quite the same on the two dates, so all sources of a place seem to change their light by the same
few percent. The report takes the mean of each place out. Beside a bright star, its spikes and ghosts turn with the telescope
from one date to the other, and look like changes. The report counts them apart.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path

import torch
import torchfits
from torch import Tensor
from torch.nn.functional import max_pool2d, pad
from torchsky.catalogs import crossmatch_sky
from torchsky.experimental.record import (
    Exposure,
    Record,
    Sky,
    _matching,
    _times,
    calibrate,
    gather,
)
from torchsky.experimental.tiles import Tiles
from torchsky.wcs import WCS, apply_annual_parallax, propagate_proper_motion

BAND = "Euclid VIS"
FOUND = 10.0  # standard deviations of a source that is measured
SURE = 5.0  # and of a shift or a change of its light
WIDE = 0.5  # arcsec, the radius of an aperture that tells a galaxy from a star
SAME = 0.1  # arcsec between a change and a source that changed
APART = 30.0  # days without an exposure between two dates, on which a source can have a different light or place
KEPT = 32  # cells on each side of a source that are kept to look at
FAR = 5.0  # standard deviations of a value that neither the sky nor the other exposures explain
NOTHING = {"pointing_error": 0, "gain_error": 0, "background_error": 0}
POINT = 0.7  # of its light that a source has within the blur; galaxies have less
CLASSES = (10, 20), (20, 50), (50, 100), (100, math.inf)  # of signal to noise
MOVED = 28.7  # chi-square of a shift on two axes that one source in 1.7 million has by chance
BRIGHT = 30.0  # standard deviations of a source whose shift counts: below, the errors of a shift have wide tails
SATURATED = (
    18.0  # G of the faintest stars whose middle has more light than the camera can hold
)
GLARE = 10.0  # arcsec around a star of G = 15 where its wings and ghosts still look like changes
SPIKE = 24.0  # arcsec from such a star to the last pieces of its spikes that look like sources
SPIKES = (  # degrees from the telescope's angle to the three lines on which they lie
    20.4,
    80.6,
    140.9,
)
CLEAR = 7.0  # standard deviations of a change that counts. Noise makes about 30 from 6 to 7 in a square degree, and none above
RING = (
    0.075,
    0.4,
)  # share of a source's light that the blur may move, three times what it did, and to how many arcsec
SEEN = 4  # exposures that show a clear change on each date, so that no cosmic ray passes for one
ROUGH = 0.02  # share of its light by which a source may seem to change, for the blur is not known better
ROUND = 0.6  # how far a clear change may be from the shape of a point, as a share of it
PIECE = 50  # cells that a clear change may have in one piece above a third of its height; a point has 23
LOOKS = 4.3  # cells, the full width at half maximum of a point in the small pictures
CORE = 0.15  # arcsec from the middle of a source to a clear change that is its own
HOST = 3.0  # arcsec from a clear change to a galaxy that it can belong to
NANOJANSKY = 23504.0  # of 1 MJy/sr times arcsec squared
LIGHTS = 15, 30, 45, 60, 100, 300  # nanojansky, classes of the points of known light
ADQL = """SELECT source_id, ref_epoch, ra, dec, ra_error, dec_error, parallax, parallax_error, pmra, pmra_error, pmdec,
pmdec_error, phot_g_mean_mag, bp_rp, ruwe FROM gaiadr4.gaia_source
WHERE 1 = CONTAINS(POINT(ra, dec), CIRCLE({ra}, {dec}, {radius}))"""


# ------------------------------------------------------------------ one place
def light(east: Tensor, north: Tensor) -> Tensor:
    return (torch.hypot(east, north) < WIDE).double()


def cleaned(visit: list[Exposure], sky: Sky) -> list[Exposure]:
    """One date without its cosmic rays: the values that neither the sky nor the other exposures of the date explain.
    A supernova stays, since they all show it."""
    return calibrate(visit, sky, reject=FAR, **NOTHING)[0]


def seen_by(exposures: list[Exposure], ra: Tensor, dec: Tensor) -> Tensor:
    """How many of the exposures have a value at each place."""
    count = torch.zeros(len(ra), dtype=torch.long)
    for e in exposures:
        wcs, keep = e.wcs if isinstance(e.wcs, WCS) else WCS(dict(e.wcs)), e.keep
        x, y = (at.round().long().cpu() for at in wcs.world_to_pixel(ra, dec))
        on = (x >= 0) & (x < keep.shape[1]) & (y >= 0) & (y < keep.shape[0])
        count[on] += keep.cpu()[y[on], x[on]]
    return count


def between(
    old: list[Exposure],
    new: list[Exposure],
    table: dict[str, Tensor],
    known: dict[str, Tensor],
    sky: Sky,
    days: Sequence[list[Exposure]] = (),
) -> dict:
    """What two dates say about every source, once their exposures are in their places and about one sky of both. The places
    of all ``known`` sources keep their light apart from what has changed. With the exposures of each of the ``days`` too,
    the changes get their light day by day."""
    seen = [[e for e in date if e.band == BAND] for date in (old, new)]
    before, after = (gather(date, sky.target, sky=sky) for date in seen)
    change = after.change(before, sky)
    found = changes(before, after, change, known, sky)
    at = found["ra"], found["dec"]
    found["exposures"] = torch.stack([seen_by(date, *at) for date in seen], 1)
    for name, date in (("before", old), ("after", new)):
        for band in dict.fromkeys(e.band for e in date if e.band != BAND):
            other = [e for e in date if e.band == band]
            record = gather(other, sky.target, sky=sky)
            light, error = light_at(record, band, *at, known, sky)
            found |= {f"{band} {name}": light, f"{band} {name}, error": error}
    return {
        "sources": sources(before, after, change, sky),
        "changes": found,
        "pointing": {k: v.cpu() for k, v in table.items()},
        "mjd": [e.time_mjd for date in seen for e in date],
        "old": len(seen[0]),
        "days": light_curves(days, *at, known, sky),
    }


def sources(
    before: Record, after: Record, change: Record, sky: Sky
) -> dict[str, Tensor]:
    """Both dates at the places of all sources of both together."""
    both = before + after
    found = both.detect(BAND, FOUND)
    ra, dec = found["ra_deg"], found["dec_deg"]
    was, now = (r.motion(BAND, ra, dec, sky) for r in (before, after))
    total, more = both.measure(BAND, ra, dec), change.measure(BAND, ra, dec)
    wide, _ = sky.sum(BAND, ra, dec, light, WIDE)
    shift = [
        n - o
        for n, o in zip(
            (now.east_arcsec, now.north_arcsec, now.brighter),
            (was.east_arcsec, was.north_arcsec, was.brighter),
            strict=True,
        )
    ]
    out = {
        "ra": ra,
        "dec": dec,
        "snr": found["snr"],
        "flux": total.flux,  # MJy/sr times arcsec squared
        "flux error": total.error,
        "share in the blur": total.flux / wide,
        "shift": torch.stack(
            shift, 1
        ),  # east and north in arcsec, and the share of its light that it gained
        "covariance": was.covariance + now.covariance,
        "gained as a point": more.flux,
        "gained as a point, error": more.error,
    }
    return {k: v.double().cpu() for k, v in out.items()}


def light_at(
    record: Record, band: str, ra: Tensor, dec: Tensor, known: dict, sky: Sky
) -> tuple[Tensor, Tensor]:
    """The light of points at some places, and its error. All sources that are ``known`` are solved with them: the light of
    one that is not in the list would go into the levels of the others."""
    at = {"ra": ra.cpu(), "dec": dec.cpu()}  # what a list says is not on a GPU
    if not len(ra):
        return at["ra"], at["ra"]
    known = {k: known[k].cpu() for k in at}
    others = nearest(known["ra"], known["dec"], at)[1] > SAME
    every = (torch.cat([at[k], known[k][others]]) for k in at)
    light = record.measure(band, *every, about=sky, background="own")
    return tuple(v[: len(ra)].double().cpu() for v in (light.flux, light.error))


def light_curves(
    days: Sequence[list[Exposure]], ra: Tensor, dec: Tensor, known: dict, sky: Sky
) -> list[dict]:
    """The light of points at some places on each day, and its error, filter by filter, and how many exposures of ``BAND``
    show each place. Only the exposures of one day judge each other: where a source appears between two days of a date,
    those from before are outvoted by those from after. One exposure alone cannot tell a source from a cosmic ray, so it
    says nothing."""
    out = []
    for day in days if len(ra) else ():
        day = cleaned(day, sky)
        of = {band: [e for e in day if e.band == band] for band in sky.bands}
        out.append({"mjd": sum(e.time_mjd for e in day) / len(day)})
        out[-1]["exposures"] = seen_by(of[BAND], ra, dec)
        for band, some in of.items():
            if some:
                record = gather(some, sky.target, sky=sky)
                light = torch.stack(light_at(record, band, ra, dec, known, sky))
                alone = seen_by(some, ra, dec) < 2
                out[-1][band] = light.masked_fill(alone, math.nan)
    return out


def changes(
    before: Record, after: Record, change: Record, known: dict, sky: Sky
) -> dict[str, Tensor]:
    """What the second date has more or less of, wherever it is, and how it looks."""
    found = [change.detect(BAND, SURE, negative=less) for less in (False, True)]
    ra, dec, flux, snr = (
        torch.cat([f[k] for f in found]) for k in ("ra_deg", "dec_deg", "flux", "snr")
    )
    sign = torch.cat(
        [torch.full_like(f["snr"], s) for f, s in zip(found, (1.0, -1.0), strict=True)]
    )
    then, now = (light_at(r, BAND, ra, dec, known, sky) for r in (before, after))
    x, y = sky.target.wcs.world_to_pixel(ra, dec)
    both = before, after
    alike = [replace(r, data=_times(r.weight, _matching(r, sky))) for r in both]
    seen, sky_seen = (
        torch.stack([r.coadd(BAND, 0.2)[0] for r in some]) for some in (both, alike)
    )
    # each date has a blur of its own, so both get the sky as the mean of the two shows it
    maps = [sky.image(BAND)[0], *(seen - sky_seen + sky_seen.nanmean(0))]
    stamps = []
    for column, row in zip(
        x.round().long().tolist(), y.round().long().tolist(), strict=True
    ):
        cut = [
            pad(m, (KEPT,) * 4, value=math.nan)[
                row : row + 2 * KEPT + 1, column : column + 2 * KEPT + 1
            ]
            for m in maps
        ]
        stamps.append(torch.stack(cut).half())
    out = {"ra": ra, "dec": dec, "flux": sign * flux.abs(), "snr": sign * snr.abs()}
    out |= {
        "before": then[0],
        "before, error": then[1],
        "after": now[0],
        "after, error": now[1],
    }
    out = {k: v.double().cpu() for k, v in out.items()}
    empty = torch.zeros(0, 3, 2 * KEPT + 1, 2 * KEPT + 1).half()
    return out | {"stamps": torch.stack(stamps).cpu() if stamps else empty}


# ------------------------------------------------------------------ all places
def spread(values: Tensor) -> float:
    """Half the width that holds the middle 68%."""
    if len(values) < 5:
        return math.nan
    low, high = values.quantile(values.new_tensor([0.1587, 0.8413]))
    return float(high - low) / 2


def middle(values: Tensor) -> Tensor:
    """The median of each column, which is not a number where there is none."""
    return torch.stack([v.median() for v in values.T])


def gaia_shifts(path: Path, then: float, now: float) -> dict[str, Tensor]:
    """Where Gaia's stars are between two dates (MJD), how far they go from one to the other in mas, and the covariance of
    this to the east and to the north. For some, such as close pairs, Gaia has only a place. They stay there, with a shift
    that is not a number."""
    with path.open() as f:
        rows = list(csv.DictReader(f))
    t = {
        k: torch.tensor([float(r[k] or "nan") for r in rows], dtype=torch.float64)
        for k in rows[0]
        if k != "source_id"
    }
    year = [2000 + (m - 51544.5) / 365.25 for m in (then, (then + now) / 2, now)]
    parallax, pmra, pmdec = (
        t[k].nan_to_num(0.0) for k in ("parallax", "pmra", "pmdec")
    )

    def shift(parallax: Tensor) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """From the first date to the last, and the places between them."""

        def at(epoch: float) -> tuple[Tensor, Tensor]:
            ra, dec = propagate_proper_motion(
                t["ra"],
                t["dec"],
                pmra,
                pmdec,
                source_epoch_jyear=t["ref_epoch"],
                target_epoch_jyear=epoch,
            )
            return apply_annual_parallax(ra, dec, parallax, epoch_jyear=epoch)

        (a, b), middle, (c, d) = map(at, year)
        east = (c - a) * torch.cos(torch.deg2rad(b))
        return 3.6e6 * torch.stack([east, d - b], 1), middle

    told, middle = shift(parallax)
    # half a year apart, most of the error comes from the parallax
    each = (shift(parallax + 1)[0] - told) * t["parallax_error"][:, None]
    moves = torch.stack([t["pmra_error"], t["pmdec_error"]], 1) * (year[2] - year[0])
    told = told.where(t["pmra"].isfinite()[:, None], math.nan)
    return {
        "ra": middle[0],
        "dec": middle[1],
        "east": told[:, 0],
        "north": told[:, 1],
        "covariance": torch.diag_embed(moves**2) + each[:, :, None] * each[:, None],
        "G": t["phot_g_mean_mag"],
        "colour": t["bp_rp"],
        "ruwe": t["ruwe"],
    }


def offsets(
    ra: Tensor, dec: Tensor, other: dict[str, Tensor]
) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
    """How many arcsec to the east, to the north and in all some places are from each one of a list, 4096 at a time."""
    for a, d in zip(ra.split(4096), dec.split(4096), strict=True):
        east = (a[:, None] - other["ra"]) * torch.cos(torch.deg2rad(d))[:, None] * 3600
        north = (d[:, None] - other["dec"]) * 3600
        yield east, north, torch.hypot(east, north)


def nearest(ra: Tensor, dec: Tensor, other: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """The nearest one of a list, and how many arcsec away it is."""
    found = [away.min(1) for *_, away in offsets(ra, dec, other)]
    return torch.cat([f.indices for f in found]), torch.cat([f.values for f in found])


def in_the_way(
    ra: Tensor, dec: Tensor, stars: dict[str, Tensor], angles: Iterable[Sequence[float]]
) -> tuple[Tensor, Tensor]:
    """The star of Gaia whose light does most harm at each place, and how far away it is, in units of its reach. A star
    within 0.3 arcsec is the source itself.

    The wings of a blur fall with the cube of the distance, so a star reaches as far as the cube root of its light. The
    six spikes that the telescope adds are an arcsec wide and fall with the square of the distance, so they reach
    farther. They turn with it: ``angles`` has its angle and where it looked, in degrees, for each visit."""
    light = 10 ** (0.4 * (15 - stars["G"].nan_to_num(25.0)))
    glare, spike = GLARE * light ** (1 / 3), SPIKE * light**0.5
    found = []
    for east, north, away in offsets(ra, dec, stars):
        ratio = torch.where(away > 0.3, away / glare, math.inf)
        # only the spikes that would do more harm than any glare
        more = (away > 0.3) & (away / spike < ratio.amin(1, keepdim=True))
        i, j = more.nonzero(as_tuple=True)
        e, n, far = east[i, j], north[i, j], away[i, j] / spike[j]
        for angle, ra0, dec0 in angles:
            # north is not the same way everywhere in the field of the telescope
            turned = angle + (stars["ra"][j] - ra0) * math.sin(math.radians(dec0))
            for line in SPIKES:
                way = torch.deg2rad(turned + line)
                on = (e * way.cos() - n * way.sin()).abs() < 1
                ratio[i[on], j[on]] = torch.minimum(ratio[i[on], j[on]], far[on])
        found.append(ratio.min(1))
    return torch.cat([f.indices for f in found]), torch.cat([f.values for f in found])


def angles_of(plan: Path | None) -> list[list[float]]:
    """What ``in_the_way`` needs to know of each visit, from the plan of a survey."""
    return [*json.loads(plan.read_text())["angles"].values()] if plan else []


def moved_by_the_blur(ra: Tensor, dec: Tensor, sources: dict[str, Tensor]) -> Tensor:
    """The most light that a change of the blur can bring to each place, or take from it. The wings of a blur fall with the
    cube of the distance."""
    share, out = RING
    light = share * (sources["flux"] * sources["share in the blur"]).nan_to_num(0.0)
    east = (ra[:, None] - sources["ra"]) * torch.cos(torch.deg2rad(dec))[:, None]
    away = torch.hypot(east, dec[:, None] - sources["dec"]) * 3600
    return (light.clamp(min=0) / (away / out).clamp(min=1) ** 3).sum(1)


def unlike_a_point(stamps: Tensor) -> tuple[float, int]:
    """Two things that tell whether what two dates have different around a change is a point in its middle. First, what is
    left of it within six cells beyond the noise when the point is taken away, as a share of the point. Second, how many
    cells hang together with the middle and change by more than a third of it. Trails and glows have hundreds of them."""
    change = (stamps[2] - stamps[1]).double().nan_to_num(0.0)
    off = torch.arange(-KEPT, KEPT + 1, dtype=change.dtype)
    away = torch.hypot(off, off[:, None])
    change -= change[(away > 8) & (away < 14)].median()
    noise = 1.4826 * change[away > 12].abs().median()
    point = torch.exp(-4 * math.log(2) * (away / LOOKS) ** 2)
    near, point = (v[away <= 6] for v in (change, point))
    point *= (near * point).sum() / point.square().sum()
    left = (near - point).square().sum() - noise**2 * len(near)

    middle = change[away < 2.5]
    over = change / middle[middle.abs().argmax()] > 1 / 3
    piece, whole = over & (away < 2.5), False
    while not whole:  # it grows by its neighbours
        more = over & (max_pool2d(piece[None].double(), 3, 1, 1)[0] > 0)
        piece, whole = more, more.equal(piece)
    return float((left.clamp(min=0) / point.square().sum()).sqrt()), int(piece.sum())


def within_a_date(part: dict, i: int) -> float:
    """By how many standard deviations the light of a change differs at most between two days of the same date."""
    seen = [
        (d["mjd"], *d[BAND][:, i].tolist()) for d in part.get("days", ()) if BAND in d
    ]
    seen = [day for day in seen if math.isfinite(day[1] + day[2])]
    return max(
        (
            abs(a - b) / math.hypot(off_a, off_b, ROUGH * max(a, b))
            for (s, a, off_a), (t, b, off_b) in itertools.combinations(seen, 2)
            if t - s < APART
        ),
        default=0.0,
    )


def clear_change(part: dict, ra: Tensor, dec: Tensor) -> tuple[int, dict] | None:
    """The change that a tile has at a place, if a search for supernovae and variable nuclei can trust it: enough exposures
    show the place on both dates, neither noise nor the blur makes as much, and it has the shape of a point."""
    c, s = part["changes"], part["sources"]
    if not len(c["ra"]):
        return None
    i, away = (v[0] for v in nearest(ra, dec, c))
    if away > 3 * SAME or c["exposures"][i].min() < SEEN:
        return None
    was, now = (float(c[k][i]) for k in ("before", "after"))
    error = math.hypot(c["flux"][i] / c["snr"][i], ROUGH * max(was, now))
    odd, piece = unlike_a_point(c["stamps"][i])
    if abs(now - was) < CLEAR * error or odd > ROUND or piece > PIECE:
        return None
    away = next(offsets(ra, dec, s))[2][0]
    low, high = sorted((was, now))
    # what is hardly there on one date is a source of its own, which the sky of both dates has too
    itself = (away < CORE) & (high > 2.5 * low)
    away = away.where(~itself, math.inf)
    home, kind = away.argmin(), "like a supernova"
    if away[home] < CORE:
        point = s["share in the blur"][home] > POINT
        kind = "star or quasar" if point else "nucleus of a galaxy"
    return int(i), {
        "clear": abs(now - was) / error,
        "within_a_date": within_a_date(part, i),
        "unlike_a_point": odd,
        "kind": kind,
        "source": {"arcsec": float(away[home]), "flux": float(s["flux"][home])}
        if away[home] < HOST
        else None,
    }


def known_lights(
    paths: list[Path], clear: list[dict], gaia: dict[str, Tensor], angles: list
) -> dict:
    """How many points of known light the list of clear changes holds, by their light in nanojansky, and which part of their
    light it gives them. It cannot have those within the reach of a bright star, nor where too few exposures look."""
    all_ = [torch.load(p, weights_only=True) for p in paths]
    t = {k: torch.cat([one[k] for one in all_]) for k in all_[0]}
    clean = in_the_way(t["ra"], t["dec"], gaia, angles)[1] > 1
    use, light = clean & (t["exposures"].amin(1) >= SEEN), t["nanojansky"]
    out: dict = {
        "points": len(use),
        "within the reach of a bright star": int((~clean).sum()),
        "seen by too few exposures": int((clean & ~use).sum()),
    }
    if not clear:
        return out
    rows = [
        [r[k] for k in ("ra", "dec")] + [r["after"][0] - r["before"][0]] for r in clear
    ]
    ra, dec, change = torch.tensor(rows, dtype=torch.float64).T
    which, away = nearest(t["ra"], t["dec"], {"ra": ra, "dec": dec})
    hit = use & (away < 3 * SAME)
    for low, high in itertools.pairwise(LIGHTS):
        some = (light >= low) & (light < high)
        out[f"{low} to {high}, in the list and all"] = [
            int((some & v).sum()) for v in (hit, use)
        ]
    sign = torch.where(t["later"], NANOJANSKY, -NANOJANSKY)
    bright = hit & (light > LIGHTS[3])
    share = (change[which] * sign / light)[bright]
    out["share of their light, median"] = float(share.median()) if len(share) else None
    return out


def plain(value: object) -> object:
    """Numbers as JSON knows them: to five digits, but for places and dates, and none for what is not known."""
    if isinstance(value, dict):
        exact = ("ra", "dec", "mjd")
        return {k: v if k in exact else plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, float):
        return float(f"{value:.5g}") if math.isfinite(value) else None
    return value


def inside(part: dict, some: dict[str, Tensor]) -> Tensor:
    """Which entries of a tile lie in it. The margin around it belongs to its neighbours."""
    return Tiles(part["order"], 1.0).at(some["ra"], some["dec"]) == part["tile"]


def zeros(
    value: Tensor, error: Tensor, place: Tensor, some: Tensor
) -> tuple[Tensor, Tensor]:
    """The mean of some sources of each place, and its error. One that really changed counts for little, because the law of
    the others is taken to have wide tails: Student's with three degrees of freedom. A place without any has no error bar."""
    mean = total = value.new_zeros(int(place.max()) + 1, value.shape[1])
    for _ in range(50):
        far = ((value - mean[place]) / error) ** 2
        weight = some[:, None] * 4 / (3 + far) / error**2
        total = torch.zeros_like(mean).index_add(0, place, weight)
        least = total.clamp(min=torch.finfo(total.dtype).tiny)
        mean = torch.zeros_like(mean).index_add(0, place, weight * value) / least
    return mean, total**-0.5


def straight(
    rows: Tensor, y: Tensor, error: Tensor, doubt: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """The shares of some ``rows`` that make up ``y``, and their errors. The law of what they leave has wide tails, as in
    ``zeros``. ``doubt`` is the error of every number in ``rows``. Such errors spread the rows, and without it the shares would
    come out too small."""
    share = rows.new_zeros(rows.shape[1])
    vague = torch.zeros_like(rows) if doubt is None else doubt**2
    for _ in range(50):
        left, variance = y - rows @ share, error**2 + vague @ share**2
        weight = 4 / (3 + left**2 / variance) / variance
        likely = rows + (left / variance)[:, None] * vague * share  # as ``y`` tells too
        known = torch.linalg.inv(likely.T @ (weight[:, None] * rows))
        share = known @ (likely.T @ (weight * y))
    spread = likely.T @ (weight[:, None] * likely)
    return share, (known @ spread @ known.T).diagonal().sqrt()


def colours(path: Path, s: dict[str, Tensor]) -> Tensor:
    """The magnitude of each source in the visible camera less that in the filter Y, from the list of all sources that
    ``survey.py report`` writes. It is not a number where that list has no light in the visible camera."""
    table, out = torchfits.read(str(path), hdu=1), torch.full_like(s["ra"], math.nan)
    pair = crossmatch_sky(
        s["ra"], s["dec"], table["RA"], table["DEC"], radius_arcsec=SAME, find="best"
    )
    light, red = (
        table[f"{band}_APERTURE"][pair.right_index].double() for band in ("VIS", "Y")
    )
    tint = 2.5 * (red / light).clamp(min=1e-3).log10()
    out[pair.left_index] = tint.where(light > 0, math.nan)
    return out


def by_colour(
    shift: Tensor, error: Tensor, colour: Tensor, some: Tensor
) -> tuple[Tensor, dict]:
    """How far apart the two dates see every source for its colour alone, learned from some that stand still.

    The mirror that splits Euclid's light between its cameras moves the red light of a source by up to four milliarcsec
    from its blue light, along an axis of the telescope (arXiv:2611.15890, section 4.2.3). On dates between which the
    telescope has turned round, the source seems to move by twice that. For each axis this is a straight line in colour
    here. The law of what it leaves has wide tails, as in ``zeros``. Beyond the colours of 98% of these sources the shift
    stays the same, and a source without a colour has that of the middle one."""
    some = some & colour.isfinite()
    if some.sum() < 10:  # too few for a line
        return torch.zeros_like(shift), {"sources": int(some.sum())}
    low, usual, high = colour[some].quantile(colour.new_tensor([0.01, 0.5, 0.99]))
    apart = (colour.clamp(low, high) - usual).nan_to_num()
    rows = torch.stack([torch.ones_like(apart), apart], 1)
    fits = [straight(rows[some], shift[some, k], error[some, k]) for k in range(2)]
    lines, unsure = (torch.stack(v) for v in zip(*fits, strict=True))
    return rows @ lines.T, {
        "sources": int(some.sum()),
        "colours: lowest, middle, highest": [float(v) for v in (low, usual, high)],
        "at the middle colour east, north, mas": (1e3 * lines[:, 0]).tolist(),
        "its error": (1e3 * unsure[:, 0]).tolist(),
        "for a magnitude east, north, mas": (1e3 * lines[:, 1]).tolist(),
        "error for a magnitude": (1e3 * unsure[:, 1]).tolist(),
    }


def areas(parts: dict[str, dict]) -> Tensor:
    """The number of the block of each tile. The blur is measured for a block, and with it the light of all its sources
    seems to change."""
    blocks = [part["block"] for part in parts.values()]
    number = {block: k for k, block in enumerate(dict.fromkeys(blocks))}
    return torch.tensor([number[block] for block in blocks])


def all_sources(parts: dict[str, dict]) -> tuple[dict[str, Tensor], Tensor]:
    """The sources of all places, each one from the place in whose square it lies, and the number of that place."""
    rows: dict[str, list[Tensor]] = {}
    places = []
    for k, part in enumerate(parts.values()):
        s = part["sources"]
        own = inside(part, s)
        own &= s["covariance"].isfinite().all((1, 2)) & (s["flux"] > 0)
        for name, v in s.items():
            rows.setdefault(name, []).append(v[own])
        places.append(torch.full((int(own.sum()),), k))
    return {k: torch.cat(v) for k, v in rows.items()}, torch.cat(places)


def answered(parts: dict[str, dict]) -> dict[str, list[int]]:
    """How many sources there are, by their signal to noise, and how many of them have a shift on both dates."""
    out = {}
    for low, high in CLASSES:
        there = known = 0
        for part in parts.values():
            s = part["sources"]
            some = inside(part, s) & (s["snr"] >= low) & (s["snr"] < high)
            there += int(some.sum())
            known += int((some & s["covariance"].isfinite().all((1, 2))).sum())
        out[f"signal over noise {low} to {high}"] = [known, there]
    return out


def standing(
    s: dict[str, Tensor], galaxy: Tensor, shift: Tensor, error: Tensor, zero: Tensor
) -> dict:
    """What the two dates say about galaxies, which do not move and do not change. The ``zero`` of each place and its error,
    already taken off here, are the mean of all its galaxies."""
    out: dict = {}
    for low, high in CLASSES:
        some = galaxy & (s["snr"] >= low) & (s["snr"] < high)
        what, usual = middle(shift[some]), middle(error[some])
        out[f"signal over noise {low} to {high}"] = {
            "sources": int(some.sum()),
            "median shift east, north, mas": (1e3 * what[:2]).tolist(),
            "median error east, north, mas": (1e3 * usual[:2]).tolist(),
            "median gain of light, percent": float(100 * what[2]),
            "median error of the gain, percent": float(100 * usual[2]),
            "scatter over the error: east, north, light": [
                spread(v) for v in (shift[some] / error[some]).T
            ],
        }
    mean, sigma = zero[:, zero[1].isfinite().all(1)]
    out["mean of all galaxies of a place"] = {
        "typical size east, north, mas": [1e3 * spread(v) for v in mean.T],
        "over its error": [spread(v) for v in (mean / sigma).T],
    }
    return out


def ramp(parts: dict[str, dict], zero: Tensor, error: Tensor) -> dict:
    """The change of light that all sources of a place share: of all their light, and of what is within the blur."""
    known = error.isfinite().all(1)
    if not bool(known.any()):
        return {}
    zero, error = zero[known], error[known]
    parts = {k: p for (k, p), v in zip(parts.items(), known, strict=True) if v}
    ra, dec = (
        torch.tensor([p[k] for p in parts.values()], dtype=torch.float64)
        for k in ("ra", "dec")
    )
    out: dict = {
        "median error, percent": (100 * middle(error)).tolist(),
        "lowest, percent": (100 * zero.amin(0)).tolist(),
        "highest, percent": (100 * zero.amax(0)).tolist(),
        "each": [
            {"place": k, "ra": p["ra"], "dec": p["dec"]}
            | {"percent": (100 * z).tolist(), "error": (100 * e).tolist()}
            for (k, p), z, e in zip(parts.items(), zero, error, strict=True)
        ],
    }
    if len(parts) > 3:
        east = (ra - ra.mean()) * torch.cos(torch.deg2rad(dec)) * 60
        plane = torch.stack([torch.ones_like(ra), east, (dec - dec.mean()) * 60], 1)
        rows = plane / error[:, :1]
        slope = torch.linalg.lstsq(rows, zero[:, :1] / error[:, :1]).solution[1:, 0]
        sure = torch.linalg.inv(rows.T @ rows).diagonal()[1:].sqrt()
        out["rises to the east, to the north, percent per arcmin"] = {
            "value": (100 * slope).tolist(),
            "error": (100 * sure).tolist(),
        }
    return out


def told(light: Tensor, error: Tensor) -> list[float]:
    """A light and its error. Without any data the light is not a number."""
    return [float(light) if bool(error.isfinite()) else math.nan, float(error)]


def report(a: argparse.Namespace) -> None:
    parts = {
        p.stem: torch.load(p, weights_only=True, mmap=True)
        for p in sorted(a.out.glob("*.pt"))
    }
    names, (s, place) = list(parts), all_sources(parts)
    dates = [
        torch.tensor(
            [m for p in parts.values() for m in p["mjd"][slice(*which(p["old"]))]]
        )
        for which in (lambda n: (0, n), lambda n: (n, None))
    ]
    then, now = (float(d.double().mean()) for d in dates)
    gaia, angles = gaia_shifts(a.gaia, then, now), angles_of(a.plan)
    which, away = nearest(s["ra"], s["dec"], gaia)
    star, point = away < 0.3, s["share in the blur"] >= POINT
    clear = in_the_way(s["ra"], s["dec"], gaia, angles)[1] > 1
    G = gaia["G"][which]
    full = star & (G < SATURATED)
    theirs = gaia["covariance"][which] / 1e6
    more = theirs.diagonal(dim1=1, dim2=2).sqrt()
    star = star & ~full & more.isfinite().all(1)
    kinds = {
        "stars of Gaia": star & point,
        "galaxies of Gaia": star & ~point,
        "other points": ~star & ~full & point,
        "other galaxies": ~star & ~full & ~point,
    }

    # the change of all its light, and of what is within the blur, over the light that a source has
    shift, error = s["shift"].clone(), s["covariance"].diagonal(dim1=1, dim2=2).sqrt()
    gain = torch.stack([shift[:, 2], s["gained as a point"] / s["flux"]], 1)
    sigma = torch.stack([error[:, 2], s["gained as a point, error"] / s["flux"]], 1)
    area = areas(parts)
    all_, unsure = zeros(gain, sigma, area[place], clear & (s["snr"] > BRIGHT))
    zero, unsure = all_[area], unsure[area]
    gain, sigma = gain - zero[place], torch.hypot(sigma, unsure[place])
    shift[:, 2], error[:, 2] = gain[:, 0], sigma[:, 0]
    want = torch.stack([gaia["east"], gaia["north"]], 1)[which] / 1e3

    # what the colour of a source does to its place, if it is a star and if it is a galaxy
    galaxy = ~point & ~full & clear
    laws, colour = shift.new_zeros(2, len(shift), 2), {}
    if a.colours:
        tint, off = colours(a.colours, s), error[:, :2]
        laws[0], colour["stars of Gaia"] = by_colour(
            shift[:, :2] - want,
            torch.hypot(off, more),
            tint,
            kinds["stars of Gaia"] & clear,
        )
        laws[1], colour["galaxies"] = by_colour(
            shift[:, :2], off, tint, galaxy & (s["snr"] > BRIGHT)
        )
    either = shift[:, :2] - laws
    # galaxies do not move. All those of a place tell its pointing, which its brightest star pulls along a little
    calm = zeros(torch.where(point[:, None], *either), error[:, :2], place, galaxy)
    either, slack = either - calm[0][place], calm[1].nan_to_num(posinf=0)[place]
    shift[:, :2] = torch.where(point[:, None], *either)
    error[:, :2] = torch.hypot(error[:, :2], slack)

    pointing = [
        [p["pointing"][f"d{k}_arcsec_error"].double().median() for k in "xy"]
        for p in parts.values()
    ]
    out: dict = {
        "places": len(parts),
        "sources": len(shift),
        "sources with a shift, and all": answered(parts),
        "mjd": [then, now],
        "error of the pointing, mas": (1e3 * middle(torch.tensor(pointing))).tolist(),
        "change of light of a place, all and within the blur": ramp(
            parts, zero, unsure
        ),
        "shift by colour": colour,
        "galaxies": standing(s, galaxy, shift, error, torch.stack(calm)),
        "stars of Gaia": {},
    }
    off = shift[:, :2] - want
    for low, high in ((0, SATURATED), (SATURATED, 19), (19, 20), (20, 21), (21, 25)):
        some = (full | kinds["stars of Gaia"]) & clear & (G >= low) & (G < high)
        some &= more.isfinite().all(1)
        both = torch.hypot(error[some, :2], more[some])
        out["stars of Gaia"][f"G {low:.0f} to {high:.0f}"] = {
            "stars": int(some.sum()),
            "scatter of what Gaia says, mas": [1e3 * spread(v) for v in want[some].T],
            "median difference, mas": (1e3 * middle(off[some])).tolist(),
            "scatter of the difference, mas": [1e3 * spread(v) for v in off[some].T],
            "scatter over the error": [spread(v) for v in (off[some] / both).T],
        }
        if (
            some.sum() >= 10
        ):  # one share for both axes, and what all stars have in common on each
            ones = torch.eye(2, dtype=want.dtype).repeat(int(some.sum()), 1)
            rows, doubt = (
                torch.cat([v[some].reshape(-1, 1), one], 1)
                for v, one in ((want, ones), (more, 0 * ones))
            )
            share, unsure = straight(
                rows, shift[some, :2].flatten(), error[some, :2].flatten(), doubt
            )
            out["stars of Gaia"][f"G {low:.0f} to {high:.0f}"][
                "share of what Gaia says, and its error"
            ] = [float(share[0]), float(unsure[0])]

    tables = {}
    for text in a.near or []:
        name, path = text.split("=", 1)
        with open(path) as f:
            rows = list(csv.DictReader(f))
        at = {
            k: torch.tensor([float(r.get(k) or 0) for r in rows], dtype=torch.float64)
            for k in ("ra", "dec", "error")
        }
        tables[name] = rows, at, (2 * at["error"]).clamp(0.5, 3.0)

    def entry(some: dict[str, Tensor], i: int, where: str, **about: object) -> dict:
        """One row of a list: the place, what is there, and what other tables have there."""
        spot = some["ra"][i : i + 1], some["dec"][i : i + 1]
        j, ratio = in_the_way(*spot, gaia, angles)
        row = {k: round(float(v), 6) for k, v in zip(("ra", "dec"), spot, strict=True)}
        row |= {"place": where, "snr": float(some["snr"][i])} | about
        row["star_in_the_way"] = {
            "G": float(gaia["G"][j]),
            "arcsec": float(nearest(*spot, {k: gaia[k][j] for k in ("ra", "dec")})[1]),
            "reaches": float(ratio),
        }
        for name, (rows, at, reach) in tables.items():
            away = next(offsets(*spot, at))[2][0]
            j = int((away / reach).argmin())
            if away[j] < reach[j]:
                row[name] = {"arcsec": float(away[j])} | {
                    k: v for k, v in rows[j].items() if k not in ("ra", "dec")
                }
        return row

    def of_change(name: str, i: int, **about: object) -> dict:
        """The row of a change: its light on both dates in all filters, and the nearest source."""
        c, those = parts[name]["changes"], parts[name]["sources"]
        near, d = (
            v[0] for v in nearest(c["ra"][i : i + 1], c["dec"][i : i + 1], those)
        )
        return entry(
            c,
            i,
            name,
            exposures=c["exposures"][i].tolist(),
            before=[float(c["before"][i]), float(c["before, error"][i])],
            after=[float(c["after"][i]), float(c["after, error"][i])],
            others={
                k: told(c[k][i], c[f"{k}, error"][i])
                for k in c
                if k.endswith((" before", " after"))
            },
            days=[
                {"mjd": day["mjd"], "exposures": int(day["exposures"][i])}
                | {k: told(*v[:, i]) for k, v in day.items() if k.startswith("Euclid")}
                for day in parts[name].get("days", ())
            ],
            nearest_source={
                "arcsec": float(d),
                "flux": float(those["flux"][near]),
                "snr": float(those["snr"][near]),
            },
            **about,
        )

    def chi2(v: Tensor, covariance: Tensor) -> Tensor:
        return (torch.linalg.solve(covariance, v) * v).sum(1)

    flat = s["covariance"][:, :2, :2] + torch.diag_embed(slack**2)
    good = clear & ~full
    # a point can be a star or a small galaxy, so it has moved only if it did in both cases
    moved = torch.stack([chi2(v, flat) for v in either]).amin(0) / MOVED
    moved *= s["snr"] > BRIGHT
    changed = (gain[:, 1] / sigma[:, 1]).abs() / SURE
    wrong = star & (chi2(off, flat + theirs) > MOVED)
    for what, some in {
        "moved": moved > 1,
        "changed": changed > 1,
        "moved in another way than Gaia says": wrong,
    }.items():
        out[what] = {
            k: [int((some & v & good).sum()), int((v & good).sum())]
            for k, v in kinds.items()
            if some is not wrong or "of Gaia" in k
        }
    out["beside a bright star"] = {
        "sources": int((~clear).sum()),
        "moved": int((~clear & (moved > 1)).sum()),
        "changed": int((~clear & (changed > 1)).sum()),
    }
    most = torch.maximum(moved, changed)
    rows = ((most > 1) & good).nonzero()[:, 0]
    out["moved or changed"] = [
        entry(
            s,
            i,
            names[int(place[i])],
            what=next(k for k, v in kinds.items() if v[i]),
            moved=bool(moved[i] > 1),
            changed=bool(changed[i] > 1),
            flux=float(s["flux"][i]),
            share_in_the_blur=float(s["share in the blur"][i]),
            east_north_mas=(1e3 * shift[i, :2]).tolist(),
            error_mas=(1e3 * error[i, :2]).tolist(),
            gain_percent=[float(100 * v[i, 0]) for v in (gain, sigma)],
            gain_as_a_point_percent=[float(100 * v[i, 1]) for v in (gain, sigma)],
            gaia_mas=(1e3 * want[i]).tolist() if star[i] else None,
            G=float(G[i]) if star[i] else None,
        )
        for i in rows[most[rows].argsort(descending=True)].tolist()
    ]

    # what one date shows at a spot where the other shows nothing, clearly enough for a search of the whole patch
    out["came or went"], out["seen by one exposure"] = [], []
    # and all other clear changes, more than the blur can move there: beside a source or on one. A source that changed has a
    # row above. One that only moved may have a new light beside its middle.
    out["other changes"], hidden, ring = [], 0, 0
    varied = {k: s[k][rows[changed[rows] > 1]] for k in ("ra", "dec")}
    for name, part in parts.items():
        c, own = part["changes"], inside(part, part["changes"])
        free = in_the_way(c["ra"], c["dec"], gaia, angles)[1] > 1
        seen = torch.stack([c[k] / c[f"{k}, error"] for k in ("before", "after")])
        # a faint glow on one date looks like points of light, until each has a level of its own
        point = (c["after"] - c["before"]).abs()
        point /= torch.hypot(c["before, error"], c["after, error"])
        own &= (c["exposures"] > 0).all(1)
        own &= torch.minimum(c["snr"].abs(), point) >= CLEAR
        lone = own & (seen.abs().amin(0) <= 3) & (seen.amax(0) >= SURE)
        rest = own & free & ~lone
        if len(varied["ra"]):
            rest &= nearest(c["ra"], c["dec"], varied)[1] > 0.3
        less = c["flux"].abs() < moved_by_the_blur(c["ra"], c["dec"], part["sources"])
        hidden += int((lone & ~free).sum())
        rest |= lone & free
        ring += int((rest & less).sum())
        for i in (rest & ~less).nonzero()[:, 0].tolist():
            # a cosmic ray in the only exposure of a date cannot be told from a source
            sure = int(c["exposures"][i, int(seen[1, i] > seen[0, i])]) > 1
            one = "came or went" if sure else "seen by one exposure"
            out[one if lone[i] else "other changes"].append(of_change(name, i))
    out["beside a bright star"]["came or went"] = hidden
    out["changes that the blur can make"] = ring
    # one list of what a search can trust, from all of these
    out["clear changes"], done = [], torch.zeros(2, 0, dtype=torch.float64)
    found = out["came or went"] + out["other changes"]
    found += [row for row in out["moved or changed"] if row["changed"]]
    for row in found:
        at = torch.tensor([[row["ra"]], [row["dec"]]], dtype=torch.float64)
        if done.shape[1] and nearest(*at, {"ra": done[0], "dec": done[1]})[1] < 0.3:
            continue
        if clear := clear_change(parts[row["place"]], *at):
            done = torch.cat([done, at], 1)
            out["clear changes"].append(of_change(row["place"], clear[0], **clear[1]))
    out["clear changes"].sort(key=lambda row: -row["clear"])
    lights = [p for p in (a.out.parent / "lights").glob("*.pt") if p.stem in parts]
    if lights:
        out["points of known light"] = known_lights(
            lights, out["clear changes"], gaia, angles
        )
    a.report.write_text(json.dumps(plain(out), indent=1) + "\n")
    lists = {k: v for k, v in out.items() if isinstance(v, list) and len(v) > 2}
    short = {k: len(v) if k in lists else v for k, v in out.items()}
    share = "change of light of a place, all and within the blur"
    short[share] = {k: v for k, v in out[share].items() if k != "each"}
    print(json.dumps(plain(short), indent=1))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("out", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--gaia", type=Path, required=True)
    p.add_argument("--plan", type=Path)
    p.add_argument("--colours", type=Path, metavar="SOURCES.fits")
    p.add_argument("--near", action="append", metavar="NAME=TABLE.csv")
    report(p.parse_args())


if __name__ == "__main__":
    main()
