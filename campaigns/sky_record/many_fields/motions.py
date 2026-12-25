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
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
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
from torchsky.wcs import apply_annual_parallax, propagate_proper_motion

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
}
MOTION = 0.01  # arcsec that a star moves in half a year
FAR = 5.0  # standard deviations of a value that neither the sky nor the other exposures explain
NOTHING = {"pointing_error": 0, "gain_error": 0, "background_error": 0}
POINT = 0.7  # of its light that a source has within the blur; galaxies have less
MOVED = 28.7  # chi-square of a shift on two axes that one source in 1.7 million has by chance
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
    exposures: list[Exposure], sky: Sky, **more: float
) -> tuple[list[Exposure], dict[str, Tensor], Sky]:
    """The exposures in their places on the sky, the table of what they moved, and the sky that they show then."""
    exposures, table = calibrate(exposures, sky, **KNOWN, **more)
    return (
        exposures,
        table,
        infer(gather(exposures, sky.target, sky=sky), Learned()),
    )


def cleaned(visit: list[Exposure], sky: Sky) -> list[Exposure]:
    """One date without its cosmic rays: the values that neither the sky nor the other exposures of the date explain.
    A supernova stays, since they all show it."""
    return calibrate(visit, sky, reach_arcsec=0, reject=FAR, **NOTHING)[0]


def one_place(old: list[Exposure], new: list[Exposure], target: Target) -> dict:
    """What the two dates say about every source of a place."""
    prior, n = Learned(), len(old)
    every, _, sky = settled([*old, *new], infer(gather([*old, *new], target), prior))
    every = [e for visit in (every[:n], every[n:]) for e in cleaned(visit, sky)]
    sky = infer(gather(every, target, sky=sky), prior)
    every, table, sky = settled(every, sky, motion_error=MOTION)
    before, after = (gather(some, target, sky=sky) for some in (every[:n], every[n:]))
    change = after.change(before, sky)
    return {
        "sources": sources(before, after, change, sky),
        "changes": changes(before, after, change, sky),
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
        dates = []
        for f in (field, new[name]):
            opened = open_exposures(fetched(f, folder), shown, target=target)
            dates.append([e for e in opened if int(e.keep.sum()) > LEAST])
        ready = time.time()
        found = one_place(*dates, target) | {"ra": field["ra"], "dec": field["dec"]}
        part = a.out / f"{field['name']}.part"
        torch.save(found, part)
        part.rename(a.out / f"{field['name']}.pt")
        shutil.rmtree(folder)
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
    """Where Gaia's stars are between two dates (MJD), and how far they go from one to the other, in mas."""
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if r["pmra"]]
    t = {
        k: torch.tensor([float(r[k] or "nan") for r in rows], dtype=torch.float64)
        for k in rows[0]
        if k != "source_id"
    }
    year = [2000 + (m - 51544.5) / 365.25 for m in (then, (then + now) / 2, now)]
    parallax = t["parallax"].nan_to_num(0.0)

    def at(epoch: float) -> tuple[Tensor, Tensor]:
        ra, dec = propagate_proper_motion(
            t["ra"],
            t["dec"],
            t["pmra"],
            t["pmdec"],
            source_epoch_jyear=t["ref_epoch"],
            target_epoch_jyear=epoch,
        )
        return apply_annual_parallax(ra, dec, parallax, epoch_jyear=epoch)

    (a, b), middle, (c, d) = map(at, year)
    east = (c - a) * torch.cos(torch.deg2rad(b)) * 3.6e6
    error = (
        torch.hypot(t["pmra_error"], t["pmdec_error"]) / 2**0.5 * (year[2] - year[0])
    )
    return {
        "ra": middle[0],
        "dec": middle[1],
        "east": east,
        "north": (d - b) * 3.6e6,
        "error": error,
        "G": t["phot_g_mean_mag"],
        "ruwe": t["ruwe"],
    }


def nearest(ra: Tensor, dec: Tensor, other: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """The nearest one of a list, and how many arcsec away it is."""
    east = (ra[:, None] - other["ra"]) * torch.cos(torch.deg2rad(dec))[:, None]
    away = torch.hypot(east, dec[:, None] - other["dec"]) * 3600
    least = away.min(1)
    return least.indices, least.values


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


def all_sources(parts: dict[str, dict]) -> tuple[dict[str, Tensor], Tensor]:
    """The sources of all places, each one from the place in whose square it lies, and the number of that place."""
    rows: dict[str, list[Tensor]] = {}
    places = []
    for k, part in enumerate(parts.values()):
        s = part["sources"]
        x, y = grid(part["ra"], part["dec"], 1.0, STEP).wcs.world_to_pixel(
            s["ra"], s["dec"]
        )
        own = (x > -0.5) & (y > -0.5) & (x < STEP - 0.5) & (y < STEP - 0.5)
        own &= s["covariance"].isfinite().all((1, 2)) & (s["flux"] > 0)
        for name, v in s.items():
            rows.setdefault(name, []).append(v[own])
        places.append(torch.full((int(own.sum()),), k))
    return {k: torch.cat(v) for k, v in rows.items()}, torch.cat(places)


def standing(
    s: dict[str, Tensor], galaxy: Tensor, error: Tensor, place: Tensor
) -> dict:
    """What the two dates say about galaxies, which do not move and do not change."""
    out: dict = {}
    for low, high in ((10, 20), (20, 50), (50, 100), (100, math.inf)):
        some = galaxy & (s["snr"] >= low) & (s["snr"] < high)
        shift, sigma = s["shift"][some], error[some]
        what, usual = middle(shift), middle(sigma)
        out[f"signal over noise {low} to {high}"] = {
            "sources": int(some.sum()),
            "median shift east, north, mas": (1e3 * what[:2]).tolist(),
            "median error east, north, mas": (1e3 * usual[:2]).tolist(),
            "median gain of light, percent": float(100 * what[2]),
            "median error of the gain, percent": float(100 * usual[2]),
            "scatter over the error: east, north, light": [
                spread(v) for v in (shift / sigma).T
            ],
        }
    # all galaxies of a place together tell its pointing and its gain much better than one
    weight = torch.where(galaxy[:, None], error**-2, 0)
    total = torch.zeros(int(place.max()) + 1, 3, dtype=torch.float64)
    total = total.index_add(0, place, weight)
    mean = torch.zeros_like(total).index_add(0, place, weight * s["shift"]) / total
    out["mean of all galaxies of a place"] = {
        "typical size east, north, mas": [1e3 * spread(v) for v in mean[:, :2].T],
        "typical gain of light, percent": 100 * spread(mean[:, 2]),
        "over its error: east, north, light": [
            spread(v) for v in (mean * total**0.5).T
        ],
    }
    return out


def report(a: argparse.Namespace) -> None:
    parts = {
        p.stem: torch.load(p, weights_only=True) for p in sorted(a.out.glob("*.pt"))
    }
    names, (s, place) = list(parts), all_sources(parts)
    shift, error = s["shift"], s["covariance"].diagonal(dim1=1, dim2=2).sqrt()
    dates = [
        torch.tensor(
            [m for p in parts.values() for m in p["mjd"][slice(*which(p["old"]))]]
        )
        for which in (lambda n: (0, n), lambda n: (n, None))
    ]
    then, now = (float(d.double().mean()) for d in dates)
    gaia = gaia_shifts(a.gaia, then, now)
    which, away = nearest(s["ra"], s["dec"], gaia)
    star = away < 0.3
    point = s["share in the blur"] >= POINT
    galaxy = ~star & ~point
    pointing = [
        [p["pointing"][f"d{k}_arcsec_error"].double().median() for k in "xy"]
        for p in parts.values()
    ]
    out: dict = {
        "places": len(parts),
        "sources": len(shift),
        "mjd": [then, now],
        "error of the pointing, mas": (1e3 * middle(torch.tensor(pointing))).tolist(),
        "galaxies": standing(s, galaxy, error, place),
        "stars of Gaia": {},
    }
    want = torch.stack([gaia["east"], gaia["north"]], 1)[which] / 1e3
    more = gaia["error"][which] / 1e3
    for low, high in ((0, 18), (18, 19), (19, 20), (20, 25)):
        some = star & (gaia["G"][which] >= low) & (gaia["G"][which] < high)
        off = shift[some, :2] - want[some]
        sigma = torch.hypot(error[some, :2], more[some, None])
        out["stars of Gaia"][f"G {low} to {high}"] = {
            "stars": int(some.sum()),
            "scatter of what Gaia says, mas": [1e3 * spread(v) for v in want[some].T],
            "median difference, mas": (1e3 * middle(off)).tolist(),
            "scatter of the difference, mas": [1e3 * spread(v) for v in off.T],
            "scatter over the error": [spread(v) for v in (off / sigma).T],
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

    def entry(ra: Tensor, dec: Tensor, where: str, **more: object) -> dict:
        """One row of a list: the place, what is there, and what other tables have within half an arcsec."""
        row = {"ra": round(float(ra), 6), "dec": round(float(dec), 6), "place": where}
        row |= more
        for name, (rows, at) in tables.items():
            i, d = nearest(ra[None], dec[None], at)
            if float(d) < 0.5:
                row[name] = {"arcsec": float(d)} | {
                    k: v for k, v in rows[int(i)].items() if k not in ("ra", "dec")
                }
        return row

    def listed(some: Tensor, key: Tensor) -> list[dict]:
        rows = some.nonzero()[:, 0]
        return [
            entry(
                s["ra"][i],
                s["dec"][i],
                names[int(place[i])],
                snr=float(s["snr"][i]),
                flux=float(s["flux"][i]),
                share_in_the_blur=float(s["share in the blur"][i]),
                east_north_mas=(1e3 * shift[i, :2]).tolist(),
                error_mas=(1e3 * error[i, :2]).tolist(),
                gain_percent=[float(100 * m[i, 2]) for m in (shift, error)],
                gained_as_a_point=[
                    float(s["gained as a point" + k][i]) for k in ("", ", error")
                ],
                gaia_mas=(1e3 * want[i]).tolist() if star[i] else None,
                G=float(gaia["G"][which[i]]) if star[i] else None,
            )
            for i in rows[key[rows].argsort(descending=True)].tolist()
        ]

    flat = s["covariance"][:, :2, :2]
    chi2 = (torch.linalg.solve(flat, shift[:, :2]) * shift[:, :2]).sum(1)
    gained = s["gained as a point"] / s["gained as a point, error"]
    moved, changed = chi2 > MOVED, gained.abs() > SURE
    kinds = {"stars of Gaia": star, "other points": ~star & point, "galaxies": galaxy}
    out["moved"] = {k: [int((moved & v).sum()), int(v.sum())] for k, v in kinds.items()}
    out["changed"] = {
        k: [int((changed & v).sum()), int(v.sum())] for k, v in kinds.items()
    }
    out["moved, not in Gaia"] = listed(moved & ~star, chi2)
    out["changed, not in Gaia"] = listed(changed & ~star, gained.abs())

    # what one date shows at a spot where the other shows nothing
    out["came or went"] = []
    for name, part in parts.items():
        c, x = part["changes"], part["sources"]
        for i in range(len(c["ra"])):
            seen = [float(c[k][i] / c[f"{k}, error"][i]) for k in ("before", "after")]
            if min(abs(v) for v in seen) > 3 or max(seen) < SURE:
                continue
            near, d = nearest(c["ra"][i : i + 1], c["dec"][i : i + 1], x)
            out["came or went"].append(
                entry(
                    c["ra"][i],
                    c["dec"][i],
                    name,
                    snr=float(c["snr"][i]),
                    before=[float(c["before"][i]), float(c["before, error"][i])],
                    after=[float(c["after"][i]), float(c["after, error"][i])],
                    nearest_source={
                        "arcsec": float(d),
                        "flux": float(x["flux"][near]),
                        "snr": float(x["snr"][near]),
                    },
                )
            )
    short = {k: v for k, v in out.items() if not isinstance(v, list) or len(v) < 3}
    short |= {k: len(v) for k, v in out.items() if k not in short}
    print(json.dumps(plain(short), indent=1))
    a.report.write_text(json.dumps(plain(out), indent=1) + "\n")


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
