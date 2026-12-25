"""Every source of a patch of sky on two dates of Euclid's visible camera: how far it moved, and how much its light changed.

From the exposures as the archive has them to the shifts, only public functions of torchsky do the work: ``open_exposures``,
``infer`` with ``Learned``, ``calibrate`` with stars that may have moved, ``Record.motion`` and ``Record.change``. No field
has to be prepared, and no weights are needed but those that come with torchsky. The lists that ``patch.py fields`` writes
say which files show a place.

usage: motions.py blur LIST.json PLACE BLUR.pt SCRATCH_DIR
           the blur of the camera, from the stars in the exposures of one place
       motions.py look OLD.json NEW.json BLUR.pt OUT_DIR SCRATCH_DIR [--names a003,a017]
           every place once; several sessions can share the work
       motions.py report OUT_DIR OUT.json --gaia GAIA.csv [--near NAME=TABLE.csv ...]
           all places together: whether galaxies stand still, whether stars move as Gaia says, what moved, and what became
           brighter or fainter, came or went. The table is what Gaia's archive gives for ``ADQL`` with the place and its
           radius in degrees. ``--near`` names the match of each source that stands out in any table with ``ra`` and ``dec``

The blur of the camera is not quite the same on the two dates, so all sources of a place seem to change their light by the same
few percent. The report takes the mean of each place out. Beside a bright star, its spikes and ghosts turn with the telescope
from one date to the other, and look like changes. The report counts them apart.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import torch
from archive import fetch
from euclid import exposure_file
from patch import STEP
from torch import Tensor
from torch.nn.functional import pad
from torchsky.experimental.learned import Learned
from torchsky.experimental.psf import StarField, measure_psf
from torchsky.experimental.record import (
    Exposure,
    Record,
    Response,
    Sky,
    calibrate,
    gather,
    infer,
)
from torchsky.experimental.render import PSFModes
from torchsky.experimental.telescopes import blur_files, open_exposures
from torchsky.map import Target
from torchsky.wcs import WCS, apply_annual_parallax, propagate_proper_motion

BAND = "Euclid VIS"
CELL = 0.06  # arcsec; the blur is 0.16 wide
SIDE = (
    STEP + 8.0
)  # arcsec of sky that are solved for around a place; only its own STEP counts
ERROR = 0.011  # share of a star's light that this blur gets wrong on one date, see blur_error.py
FOUND = 10.0  # standard deviations of a source that is measured
SURE = 5.0  # and of a shift or a change of its light
WIDE = 0.5  # arcsec, the radius of an aperture that tells a galaxy from a star
LEAST = 10_000  # pixels that an exposure has to show of a place
KEPT = 32  # cells on each side of a source that are kept to look at
KNOWN = {
    "pointing_error": 0.02,  # arcsec, as Euclid's headers have it at worst
    "reach_arcsec": 0,
    "gain_error": 0.02,
    "motion_error": 0.01,  # arcsec that a star moves in half a year
}
FAR = 5.0  # standard deviations of a value that neither the sky nor the other exposures explain
NOTHING = {"pointing_error": 0, "gain_error": 0, "background_error": 0}
POINT = 0.7  # of its light that a source has within the blur; galaxies have less
CLASSES = (10, 20), (20, 50), (50, 100), (100, math.inf)  # of signal to noise
MOVED = 28.7  # chi-square of a shift on two axes that one source in 1.7 million has by chance
BRIGHT = 30.0  # standard deviations of a source whose shift counts: below, the errors of a shift have wide tails
SATURATED = (
    18.0  # G of the faintest stars whose middle has more light than the camera can hold
)
GLARE = 10.0  # arcsec around a star of G = 15 where its spikes and ghosts still look like changes
CLEAR = 6.0  # standard deviations of a change that noise alone makes about twice in a ninth of a square degree
RING = (
    0.075,
    0.4,
)  # share of a source's light that the blur may move, three times what it did, and to how many arcsec
ADQL = """SELECT source_id, ref_epoch, ra, dec, ra_error, dec_error, parallax, parallax_error, pmra, pmra_error, pmdec,
pmdec_error, phot_g_mean_mag, bp_rp, ruwe FROM gaiadr4.gaia_source
WHERE 1 = CONTAINS(POINT(ra, dec), CIRCLE({ra}, {dec}, {radius}))"""


def grid(ra: float, dec: float, cell: float, side: float) -> Target:
    """A square around a place, north up, with ``cell`` and ``side`` in arcsec."""
    n = round(side / cell)
    cards = {"NAXIS": 2, "NAXIS1": n, "NAXIS2": n}
    cards |= {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": ra, "CRVAL2": dec}
    cards |= {"CRPIX1": (n + 1) / 2, "CRPIX2": (n + 1) / 2}
    return Target(cards | {"CDELT1": -cell / 3600, "CDELT2": cell / 3600})


def fetched(field: dict, folder: Path) -> list[Path]:
    """The exposures that show a place, as small files with only the rows around it."""
    folder.mkdir(parents=True, exist_ok=True)
    names = field["bands"][BAND]["files"]

    def one(name: str) -> Path:
        for turn in range(4):
            try:
                return exposure_file(name, folder)
            except OSError:
                if turn == 3:
                    raise
                time.sleep(5 * (turn + 1))
        raise AssertionError

    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(one, names))


# ------------------------------------------------------------------ the blur
def blur(a: argparse.Namespace) -> None:
    """The public table of the visible camera has one value per pixel, too coarse for the middles of stars."""
    field = next(f for f in json.loads(a.list.read_text()) if f["name"] == a.place)
    paths = fetched(field, a.scratch / a.place)
    tables = a.scratch / "tables"
    tables.mkdir(exist_ok=True)
    for name, url in blur_files(paths).items():
        fetch(url, tables / name)
    target = grid(field["ra"], field["dec"], 0.08, STEP)
    exposures = open_exposures(paths, tables, target=target)
    record = gather(exposures, target)
    found = record.detect(BAND, 8.0)
    ra, dec, snr = (found[k] for k in ("ra_deg", "dec_deg", "snr"))
    # a star has no more light in a wide window than in the blur, and a galaxy has
    flux = record.measure(BAND, ra, dec).flux
    width = 0.59  # arcsec, full width at half maximum
    wide = record.coadd(BAND, width)[0]
    x, y = target.wcs.world_to_pixel(ra, dec)
    row, column = (
        p.round().long().clamp(0, n - 1)
        for p, n in zip((y, x), wide.shape, strict=True)
    )
    in_it = wide[row, column] * 2 * math.pi * (width / 2.3548) ** 2
    ratio, bright = flux / in_it, snr > 100
    best = ratio[bright].sort(descending=True).values[2]
    star = bright & (ratio > 0.85 * best)
    height, width = (max(e.data.shape[i] for e in exposures) for i in (0, 1))
    fields = []
    for e in exposures:
        h, w = e.data.shape
        margin = (0, width - w, 0, height - h)  # all have to have one shape
        x, y = e.wcs.world_to_pixel(ra, dec)
        on = (x > -5) & (x < w + 5) & (y > -5) & (y < h + 5)
        usual = float(e.variance[e.keep].median())
        fields.append(
            StarField(
                pad(e.data.double(), margin),
                pad(e.variance.double(), margin, value=usual),
                x[on],
                y[on],
                pad(e.keep, margin),
                float(torch.as_tensor(e.photon).double().median()),
                star[on],
            )
        )
    found = measure_psf(fields, a.radius, max_order=0, min_snr=100.0, background=False)
    print(
        f"{int(star.sum())} stars, width {found.fwhm:.3f} pixels, scatter {found.scatter:.4f}"
    )
    part = a.out.with_suffix(f".{time.time_ns()}")  # several sessions may write it
    torch.save((found.response.psf.modes.float(), found.oversample), part)
    part.rename(a.out)
    shutil.rmtree(a.scratch / a.place)


def response(path: Path) -> Response:
    modes, times = torch.load(path, weights_only=True)
    return Response(
        PSFModes(modes, oversample=times, pixel_integrated=True), error=ERROR
    )


# ------------------------------------------------------------------ one place
def light(east: Tensor, north: Tensor) -> Tensor:
    return (torch.hypot(east, north) < WIDE).double()


def settled(
    exposures: list[Exposure], sky: Sky
) -> tuple[list[Exposure], dict[str, Tensor], Sky]:
    """The exposures in their places on the sky, the table of what they moved, and the sky that they show then."""
    exposures, table = calibrate(exposures, sky, **KNOWN)
    return (
        exposures,
        table,
        infer(gather(exposures, sky.target, sky=sky), Learned()),
    )


def cleaned(visit: list[Exposure], sky: Sky) -> list[Exposure]:
    """One date without its cosmic rays: the values that neither the sky nor the other exposures of the date explain.
    A supernova stays, since they all show it."""
    return calibrate(visit, sky, reach_arcsec=0, reject=FAR, **NOTHING)[0]


def seen_by(exposures: list[Exposure], ra: Tensor, dec: Tensor) -> Tensor:
    """How many of the exposures have a value at each place."""
    count = torch.zeros(len(ra), dtype=torch.long)
    for e in exposures:
        wcs, keep = e.wcs if isinstance(e.wcs, WCS) else WCS(dict(e.wcs)), e.keep
        x, y = (at.round().long().cpu() for at in wcs.world_to_pixel(ra, dec))
        on = (x >= 0) & (x < keep.shape[1]) & (y >= 0) & (y < keep.shape[0])
        count[on] += keep.cpu()[y[on], x[on]]
    return count


def one_place(old: list[Exposure], new: list[Exposure], target: Target) -> dict:
    """What the two dates say about every source of a place."""
    prior, n, raw = Learned(), len(old), [*old, *new]
    every, _, sky = settled(raw, infer(gather(raw, target), prior))
    clean = [e for visit in (every[:n], every[n:]) for e in cleaned(visit, sky)]
    # The first sky still showed the trails of satellites, and exposures without them seemed too faint beside it. So only
    # their pointings and the values that are wrong stay, and gains and backgrounds are fitted anew.
    raw = [
        replace(e, mask=c.mask, doubt=c.doubt) for e, c in zip(raw, clean, strict=True)
    ]
    there = [replace(e, wcs=c.wcs) for e, c in zip(raw, clean, strict=True)]
    del every, clean
    every, table, sky = settled(raw, infer(gather(there, target, sky=sky), prior))
    before, after = (gather(some, target, sky=sky) for some in (every[:n], every[n:]))
    change = after.change(before, sky)
    found = changes(before, after, change, sky)
    at = found["ra"], found["dec"]
    found["exposures"] = torch.stack(
        [seen_by(e, *at) for e in (every[:n], every[n:])], 1
    )
    return {
        "sources": sources(before, after, change, sky),
        "changes": found,
        "pointing": {k: v.cpu() for k, v in table.items()},
        "mjd": [e.time_mjd for e in every],
        "old": n,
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


def changes(
    before: Record, after: Record, change: Record, sky: Sky
) -> dict[str, Tensor]:
    """What the second date has more or less of, wherever it is, and how it looks."""
    found = [change.detect(BAND, SURE, negative=less) for less in (False, True)]
    ra, dec, flux, snr = (
        torch.cat([f[k] for f in found]) for k in ("ra_deg", "dec_deg", "flux", "snr")
    )
    sign = torch.cat(
        [torch.full_like(f["snr"], s) for f, s in zip(found, (1.0, -1.0), strict=True)]
    )
    then, now = (r.measure(BAND, ra, dec) for r in (before, after))
    x, y = sky.target.wcs.world_to_pixel(ra, dec)
    maps = [sky.image(BAND)[0], *(r.coadd(BAND, 0.2)[0] for r in (before, after))]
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
        "before": then.flux,
        "before, error": then.error,
        "after": now.flux,
        "after, error": now.error,
    }
    out = {k: v.double().cpu() for k, v in out.items()}
    empty = torch.zeros(0, 3, 2 * KEPT + 1, 2 * KEPT + 1).half()
    return out | {"stamps": torch.stack(stamps).cpu() if stamps else empty}


def look(a: argparse.Namespace) -> None:
    old, new = (
        {f["name"][1:]: f for f in json.loads(p.read_text())} for p in (a.old, a.new)
    )
    shown = response(a.blur)
    a.out.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, field in old.items():
        if a.names and field["name"] not in a.names:
            continue
        try:
            (a.out / f"{field['name']}.taken").mkdir()
        except FileExistsError:
            continue  # another session has it
        start = time.time()
        folder = a.scratch / name
        target = grid(field["ra"], field["dec"], CELL, SIDE)
        try:
            dates = []
            for f in (field, new[name]):
                opened = open_exposures(fetched(f, folder), shown, target=target)
                dates.append([e for e in opened if int(e.keep.sum()) > LEAST])
            ready = time.time()
            found = one_place(*dates, target)
        except Exception:  # one place must not stop the others
            failed.append(field["name"])
            (a.out / f"{field['name']}.failed").write_text(traceback.format_exc())
            print(field["name"], traceback.format_exc(), sep="\n", flush=True)
            continue
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        part = a.out / f"{field['name']}.part"
        torch.save(found | {"ra": field["ra"], "dec": field["dec"]}, part)
        part.rename(a.out / f"{field['name']}.pt")
        count = len(found["sources"]["ra"]), len(found["changes"]["ra"])
        print(
            field["name"],
            *map(len, dates),
            "exposures,",
            *count,
            "sources and changes,",
            round(ready - start),
            round(time.time() - ready),
            "s",
            flush=True,
        )
    if failed:
        raise SystemExit(f"places that failed: {' '.join(failed)}")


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
    """Where Gaia's stars are between two dates (MJD), and how far they go from one to the other, in mas. For some, such as
    close pairs, Gaia has only a place. They stay there, with a shift that is not a number."""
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
    east = (c - a) * torch.cos(torch.deg2rad(b)) * 3.6e6
    told = torch.where(t["pmra"].isfinite(), 1.0, math.nan)
    error = (
        torch.hypot(t["pmra_error"], t["pmdec_error"]) / 2**0.5 * (year[2] - year[0])
    )
    return {
        "ra": middle[0],
        "dec": middle[1],
        "east": east * told,
        "north": (d - b) * 3.6e6 * told,
        "error": error,
        "G": t["phot_g_mean_mag"],
        "ruwe": t["ruwe"],
    }


def nearest(
    ra: Tensor,
    dec: Tensor,
    other: dict[str, Tensor],
    reach: Tensor | float = 1.0,
    least: float = -1.0,
) -> tuple[Tensor, Tensor]:
    """The nearest one of a list, and how many arcsec away it is. With a ``reach`` for each, the one that is nearest for
    its reach, and how many times this reach it is away. What is within ``least`` arcsec does not count."""
    found = []
    for a, d in zip(ra.split(4096), dec.split(4096), strict=True):
        east = (a[:, None] - other["ra"]) * torch.cos(torch.deg2rad(d))[:, None]
        away = torch.hypot(east, d[:, None] - other["dec"]) * 3600
        found.append(torch.where(away > least, away / reach, math.inf).min(1))
    return torch.cat([f.indices for f in found]), torch.cat([f.values for f in found])


def moved_by_the_blur(ra: Tensor, dec: Tensor, sources: dict[str, Tensor]) -> Tensor:
    """The most light that a change of the blur can bring to each place, or take from it. The wings of a blur fall with the
    cube of the distance."""
    share, out = RING
    light = share * (sources["flux"] * sources["share in the blur"]).nan_to_num(0.0)
    east = (ra[:, None] - sources["ra"]) * torch.cos(torch.deg2rad(dec))[:, None]
    away = torch.hypot(east, dec[:, None] - sources["dec"]) * 3600
    return (light.clamp(min=0) / (away / out).clamp(min=1) ** 3).sum(1)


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
    """Which entries of a place lie in its own square. The margin around it belongs to its neighbours."""
    x, y = grid(part["ra"], part["dec"], 1.0, STEP).wcs.world_to_pixel(
        some["ra"], some["dec"]
    )
    return (x > -0.5) & (y > -0.5) & (x < STEP - 0.5) & (y < STEP - 0.5)


def zeros(
    value: Tensor, error: Tensor, place: Tensor, some: Tensor
) -> tuple[Tensor, Tensor]:
    """The mean of some sources of each place, and its error. One that really changed counts for little, because the law of
    the others is taken to have wide tails: Student's with three degrees of freedom."""
    mean = total = value.new_zeros(int(place.max()) + 1, value.shape[1])
    for _ in range(50):
        far = ((value - mean[place]) / error) ** 2
        weight = some[:, None] * 4 / (3 + far) / error**2
        total = torch.zeros_like(mean).index_add(0, place, weight)
        mean = torch.zeros_like(mean).index_add(0, place, weight * value) / total
    return mean, total**-0.5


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
    s: dict[str, Tensor], galaxy: Tensor, shift: Tensor, error: Tensor, place: Tensor
) -> dict:
    """What the two dates say about galaxies, which do not move and do not change."""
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
    # all galaxies of a place together tell its pointing much better than one
    mean, sigma = zeros(shift[:, :2], error[:, :2], place, galaxy)
    out["mean of all galaxies of a place"] = {
        "typical size east, north, mas": [1e3 * spread(v) for v in mean.T],
        "over its error": [spread(v) for v in (mean / sigma).T],
    }
    return out


def ramp(parts: dict[str, dict], zero: Tensor, error: Tensor) -> dict:
    """The change of light that all sources of a place share: of all their light, and of what is within the blur."""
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


def report(a: argparse.Namespace) -> None:
    parts = {
        p.stem: torch.load(p, weights_only=True) for p in sorted(a.out.glob("*.pt"))
    }
    names, (s, place) = list(parts), all_sources(parts)
    dates = [
        torch.tensor(
            [m for p in parts.values() for m in p["mjd"][slice(*which(p["old"]))]]
        )
        for which in (lambda n: (0, n), lambda n: (n, None))
    ]
    then, now = (float(d.double().mean()) for d in dates)
    gaia = gaia_shifts(a.gaia, then, now)
    # the wings of a blur fall with the cube of the distance, so a star reaches as far as the cube root of its light
    reach = GLARE * 10 ** (0.4 * (15 - gaia["G"].nan_to_num(25.0)) / 3)

    def in_the_way(ra: Tensor, dec: Tensor) -> tuple[Tensor, Tensor]:
        """The other star whose light does most harm at each place, and how many times its reach it is away."""
        return nearest(ra, dec, gaia, reach, 0.3)

    which, away = nearest(s["ra"], s["dec"], gaia)
    star, point = away < 0.3, s["share in the blur"] >= POINT
    clear = in_the_way(s["ra"], s["dec"])[1] > 1
    G = gaia["G"][which]
    full = star & (G < SATURATED)
    star = star & ~full & gaia["error"][which].isfinite()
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
    zero, unsure = zeros(gain, sigma, place, clear & (s["snr"] > BRIGHT))
    gain, sigma = gain - zero[place], torch.hypot(sigma, unsure[place])
    shift[:, 2], error[:, 2] = gain[:, 0], sigma[:, 0]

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
        "galaxies": standing(s, ~point & ~full & clear, shift, error, place),
        "stars of Gaia": {},
    }
    want = torch.stack([gaia["east"], gaia["north"]], 1)[which] / 1e3
    more = gaia["error"][which] / 1e3
    off = shift[:, :2] - want
    for low, high in ((0, SATURATED), (SATURATED, 19), (19, 20), (20, 25)):
        some = (full | kinds["stars of Gaia"]) & clear & (G >= low) & (G < high)
        some &= more.isfinite()
        both = torch.hypot(error[some, :2], more[some, None])
        out["stars of Gaia"][f"G {low:.0f} to {high:.0f}"] = {
            "stars": int(some.sum()),
            "scatter of what Gaia says, mas": [1e3 * spread(v) for v in want[some].T],
            "median difference, mas": (1e3 * middle(off[some])).tolist(),
            "scatter of the difference, mas": [1e3 * spread(v) for v in off[some].T],
            "scatter over the error": [spread(v) for v in (off[some] / both).T],
        }

    tables = {}
    for text in a.near or []:
        name, path = text.split("=", 1)
        with open(path) as f:
            rows = list(csv.DictReader(f))
        at = {
            k: torch.tensor([float(r[k]) for r in rows], dtype=torch.float64)
            for k in ("ra", "dec")
        }
        tables[name] = rows, at

    def entry(some: dict[str, Tensor], i: int, where: str, **about: object) -> dict:
        """One row of a list: the place, what is there, and what other tables have within half an arcsec."""
        spot = some["ra"][i : i + 1], some["dec"][i : i + 1]
        j, ratio = in_the_way(*spot)
        row = {k: round(float(v), 6) for k, v in zip(("ra", "dec"), spot, strict=True)}
        row |= {"place": where, "snr": float(some["snr"][i])} | about
        row["star_in_the_way"] = {
            "G": float(gaia["G"][j]),
            "arcsec": float(ratio * reach[j]),
        }
        for name, (rows, at) in tables.items():
            j, d = nearest(*spot, at)
            if float(d) < 0.5:
                row[name] = {"arcsec": float(d)} | {
                    k: v for k, v in rows[int(j)].items() if k not in ("ra", "dec")
                }
        return row

    def chi2(v: Tensor, covariance: Tensor) -> Tensor:
        return (torch.linalg.solve(covariance, v) * v).sum(1)

    flat = s["covariance"][:, :2, :2]
    known = flat + torch.diag_embed((more**2)[:, None].expand(-1, 2))
    good = clear & ~full
    moved = chi2(shift[:, :2], flat) / MOVED * (s["snr"] > BRIGHT)
    changed = (gain[:, 1] / sigma[:, 1]).abs() / SURE
    wrong = star & (chi2(off, known) > MOVED)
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
    # and all other clear changes, more than the blur can move there: beside a source too faint for a shift, or on one
    out["other changes"], hidden, ring = [], 0, 0
    for name, part in parts.items():
        c, own = part["changes"], inside(part, part["changes"])
        free = in_the_way(c["ra"], c["dec"])[1] > 1
        near, d = nearest(c["ra"], c["dec"], part["sources"])
        seen = torch.stack([c[k] / c[f"{k}, error"] for k in ("before", "after")])
        own &= (c["exposures"] > 0).all(1) & (c["snr"].abs() >= CLEAR)
        lone = own & (seen.abs().amin(0) <= 3) & (seen.amax(0) >= SURE)
        rest = own & free & ~lone
        if len(rows):
            rest &= nearest(c["ra"], c["dec"], {k: s[k][rows] for k in s})[1] > 0.3
        less = c["flux"].abs() < moved_by_the_blur(c["ra"], c["dec"], part["sources"])
        hidden, ring = (
            hidden + int((lone & ~free).sum()),
            ring + int((rest & less).sum()),
        )
        for i in ((lone & free) | (rest & ~less)).nonzero()[:, 0].tolist():
            row = entry(
                c,
                i,
                name,
                exposures=c["exposures"][i].tolist(),
                before=[float(c["before"][i]), float(c["before, error"][i])],
                after=[float(c["after"][i]), float(c["after, error"][i])],
                nearest_source={
                    "arcsec": float(d[i]),
                    "flux": float(part["sources"]["flux"][near[i]]),
                    "snr": float(part["sources"]["snr"][near[i]]),
                },
            )
            # a cosmic ray in the only exposure of a date cannot be told from a source
            sure = int(c["exposures"][i, int(seen[1, i] > seen[0, i])]) > 1
            one = "came or went" if sure else "seen by one exposure"
            out[one if lone[i] else "other changes"].append(row)
    out["beside a bright star"]["came or went"] = hidden
    out["changes that the blur can make"] = ring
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
    jobs = p.add_subparsers(dest="job", required=True)
    b = jobs.add_parser("blur")
    b.add_argument("list", type=Path)
    b.add_argument("place")
    b.add_argument("out", type=Path)
    b.add_argument("scratch", type=Path)
    b.add_argument("--radius", type=int, default=11, help="of the blur, in pixels")
    d = jobs.add_parser("look")
    for name in ("old", "new", "blur", "out", "scratch"):
        d.add_argument(name, type=Path)
    d.add_argument("--names", type=lambda s: s.split(","), default=None)
    r = jobs.add_parser("report")
    r.add_argument("out", type=Path)
    r.add_argument("report", type=Path)
    r.add_argument("--gaia", type=Path, required=True)
    r.add_argument("--near", action="append", metavar="NAME=TABLE.csv")
    a = p.parse_args()
    {"blur": blur, "look": look, "report": report}[a.job](a)


if __name__ == "__main__":
    main()
