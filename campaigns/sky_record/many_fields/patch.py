"""A patch of sky larger than a field, from a few visits of Euclid: fields side by side, the final sky of each, and one map.

Every field is prepared by itself (``prepare.py``), and shares a border with its neighbours. All of them use cells of one
common plane, so the skies are put together without any interpolation. In the border they fade into each other.

usage: patch.py fields OUT.json RA DEC NUMBER VISIT [VISIT ...] [--first p000]
           a square of NUMBER by NUMBER fields around a place, in degrees, from these observations of Euclid
       patch.py skies FIELDS.json FIELDS_DIR RULE.pt SURE.pt OUT_DIR SCRATCH_DIR [--wait 30]
           the final sky of each field, and what a coadd makes of the same exposures; several can share the work
       patch.py join SKIES_DIR OUT_DIR
           one map of the light and one of its error per filter, as FITS files
       patch.py tiles MAPS_DIR OUT_DIR KIND BLUE,GREEN,RED --blurs 0.21 0.39 0.50 --white 0.3 0.7 1.0
           these maps in colour, as small pictures at every zoom, for a page in the browser
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import euclid
import torch
import torchfits
from filters import FILTERS
from networks import fitted, load, load_sure, passes
from prepare import grid
from score import SHARP, coadd, open_field
from torch import Tensor
from torch.nn import functional as F
from torchsky.experimental.learned import FWHM, Learned, widen
from torchsky.experimental.record import Sky, gather, infer
from torchsky.map import Target
from torchsky.wcs import WCS

STEP = 120.0  # arcsec from one field to the next
# cells of a small picture, and those around it that its colours need
TILE, MARGIN = 2048, 32
# the stretch of a picture: the light where it turns from linear to logarithmic, the brightest, and the grey of no light
SOFT, BRIGHT, DARK = 0.008, 5.0, 0.12
EDGE = 4.0  # arcsec along the border of a field that are not used
WINDOW = 1.0  # cells, of the Gaussian that weighs the coadd


def flat(ra: float, dec: float) -> dict:
    """The header of the common plane, with one arcsec per cell and the middle of the patch at zero."""
    return dict(grid(ra, dec, 1.0, 2.0).header) | {"CRPIX1": 1.0, "CRPIX2": 1.0}


def corners(count: int) -> list[tuple[int, int]]:
    """The column and row of every field, from the middle outwards."""
    middle = (count - 1) / 2

    def far(at: tuple[int, int]) -> tuple[float, float]:
        x, y = (k - middle for k in at)
        return max(abs(x), abs(y)), math.atan2(y, x)

    return sorted(((i, j) for j in range(count) for i in range(count)), key=far)


def fields(a: argparse.Namespace) -> None:
    common, out = WCS(flat(a.ra, a.dec)), []
    names: dict[str, list[str]] = {}
    for number in a.visits:
        for camera in ("VIS", "NIR"):
            for b, files in euclid.files(number, camera).items():
                names.setdefault(b, []).extend(files)
    for k, (i, j) in enumerate(corners(a.count)):
        middle = torch.tensor([i, j], dtype=torch.float64) - (a.count - 1) / 2
        ra, dec = (float(x) for x in common.pixel_to_world(*(STEP * middle[:, None])))
        found = {
            b: [part for f in files for part in euclid.parts(f, ra, dec)]
            for b, files in names.items()
        }
        out.append(
            {
                "name": f"{a.first}{k:03d}",
                "kind": "patch",
                "test": True,
                "target": f"{a.ra} {a.dec} {a.count} {i} {j}",
                "ra": ra,
                "dec": dec,
                "programs": [f"Euclid {n}" for n in a.visits],
                "detector": "",
                "bands": {
                    b: {"files": found[euclid.short(b)]}
                    for b in FILTERS
                    if b.startswith("Euclid")
                },
            }
        )
        print(out[-1]["name"], i, j, {b: len(v) for b, v in found.items()}, flush=True)
    a.out.write_text(json.dumps(out, indent=1))


def cells_per_step(fwhm: float) -> int:
    """From one field to the next, for the cells that the rule likes for a blur, in arcsec. The number is even, so the
    middle of every field lies on a corner of the common cells."""
    return 2 * round(STEP / 2 / (fwhm / SHARP))


def window(about: dict, step: int) -> Target:
    """The common cells on which a field lies, without its border."""
    ra, dec, count, *at = about["target"].split()
    cell, side = STEP / step, 2 * round((euclid.SIZE / 2 - EDGE) / STEP * step)
    header = flat(float(ra), float(dec)) | {"NAXIS1": side, "NAXIS2": side}
    header |= {"CDELT1": -cell / 3600, "CDELT2": cell / 3600}
    for axis, k in enumerate(at, 1):
        away = (int(k) - (int(count) - 1) / 2) * step
        header[f"CRPIX{axis}"] = (side + 1) / 2 - away
    return Target(header)


def kept(about: dict, step: int, sky: Sky, plain: Tensor) -> dict:
    """What a file of one place holds: a sky with its error, and a coadd."""
    images = [sky.image(b) for b in sky.bands]
    return {
        "about": about,
        "step": step,
        "bands": list(sky.bands),
        "sky": torch.stack([m for m, _ in images]).float().cpu(),
        # the error in a few digits, in units of its median
        "unit": (unit := torch.stack([v.sqrt().median() for _, v in images])).cpu(),
        "error": torch.stack([v.sqrt() / u for (_, v), u in zip(images, unit)])
        .half()
        .cpu(),
        # a copy, because a view would take the whole record into the file
        "coadd": plain.float().cpu().clone(),
    }


def one_sky(path: Path, prior: Learned, scratch: Path, device: str) -> dict:
    """The final sky of a field and its error, and a coadd of the same exposures, all in the unit of the exposures."""
    about, field = open_field(path, scratch, device)
    step = cells_per_step(min(f.fwhm for f in field.values()))
    target = window(about, step)
    exposures = [e for f in field.values() for e in f.exposures]
    (first,) = passes(exposures, target, prior, 1)
    exposures = [e for f in field.values() for e in fitted(f.exposures, first)]
    sky = infer(gather(exposures, target, sky=first), prior)
    plain = coadd(gather(exposures, target), WINDOW).mean[:, 0]
    return kept(about, step, sky, plain)


def skies(a: argparse.Namespace) -> None:
    """Every field is taken once, so several sessions can share the work. It can begin before all fields are prepared,
    and ends when none has come for some minutes."""
    prior = Learned(rule=load(a.rule, a.device), sure=load_sure(a.sure, a.device))
    left = [f["name"] for f in json.loads(a.list.read_text())]
    last = time.time()
    while left and time.time() - last < 60 * a.wait:
        name = next((n for n in left if (a.fields / f"{n}.pt").exists()), None)
        if name is None:
            time.sleep(20)
            continue
        left.remove(name)
        try:
            (a.out / f"{name}.taken").mkdir()
        except FileExistsError:
            continue  # another session has it
        start = time.time()
        found = one_sky(a.fields / f"{name}.pt", prior, a.scratch, a.device)
        part = a.out / f"{name}.part"
        torch.save(found, part)
        part.rename(a.out / f"{name}.pt")
        last = time.time()
        print(name, round(last - start), "s", flush=True)
    print("not prepared:", *left if left else ["none"])


def ramp(side: int, step: int) -> Tensor:
    """The share of a field in the map along one axis: it falls to zero over the cells that the next field shares."""
    shared = side - step
    up = (torch.arange(side) + 0.5) / shared
    return torch.minimum(up, up.flip(0)).clamp(0, 1)


def levels(strips: dict[tuple[int, int], float], count: int) -> Tensor:
    """What to take from each field so that neighbours have the same background. ``strips`` holds how much brighter the
    first of two neighbours is where they overlap. The mean over all fields stays."""
    rows = torch.zeros(len(strips) + 1, count, dtype=torch.float64)
    values = torch.zeros(len(strips) + 1, dtype=torch.float64)
    for k, ((one, other), more) in enumerate(strips.items()):
        rows[k, one], rows[k, other], values[k] = 1, -1, more
    rows[-1] = 1
    return torch.linalg.lstsq(rows, values[:, None]).solution[:, 0]


def join(a: argparse.Namespace) -> None:
    paths = sorted(a.skies.glob("*.pt"))
    parts = [torch.load(p, weights_only=True, mmap=True) for p in paths]
    at = [tuple(map(int, d["about"]["target"].split()[3:])) for d in parts]
    count = int(parts[0]["about"]["target"].split()[2])
    step, side = parts[0]["step"], parts[0]["sky"].shape[-1]
    if any((d["step"], d["bands"]) != (step, parts[0]["bands"]) for d in parts):
        raise SystemExit("the fields have different cells or filters")
    share = ramp(side, step)
    weight = share[:, None] * share
    shared = side - step
    header = dict(window(parts[0]["about"], step).header)
    size = (count - 1) * step + side
    header |= {"NAXIS1": size, "NAXIS2": size}
    header |= {"CRPIX1": (size + 1) / 2, "CRPIX2": (size + 1) / 2}
    where = {place: n for n, place in enumerate(at)}
    for k, band in enumerate(parts[0]["bands"]):
        for what in ("sky", "coadd"):
            strips = {}
            for (i, j), n in where.items():
                mine = parts[n][what][k]
                if (right := where.get((i + 1, j))) is not None:
                    more = mine[:, -shared:] - parts[right][what][k][:, :shared]
                    strips[n, right] = float(more[::3, ::3].median())
                if (above := where.get((i, j + 1))) is not None:
                    more = mine[-shared:] - parts[above][what][k][:shared]
                    strips[n, above] = float(more[::3, ::3].median())
            off = levels(strips, len(parts)).tolist() if strips else [0.0]
            whole, total = torch.zeros(size, size), torch.zeros(size, size)
            for (i, j), n in where.items():
                box = slice(j * step, j * step + side), slice(i * step, i * step + side)
                whole[box] += weight * (parts[n][what][k] - off[n])
                total[box] += weight
            whole = torch.where(total > 0, whole / total, torch.nan)
            write(a.out / f"{what}_{band.replace(' ', '_')}.fits", whole, header, band)
            print(band, what, "levels", min(off), max(off), flush=True)
        whole = torch.zeros(size, size)
        for (i, j), n in where.items():
            box = slice(j * step, j * step + side), slice(i * step, i * step + side)
            whole[box] += weight * parts[n]["error"][k].float() * parts[n]["unit"][k]
        whole = torch.where(total > 0, whole / total, torch.nan)
        write(a.out / f"error_{band.replace(' ', '_')}.fits", whole, header, band)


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
    # what is too bright keeps its colour
    return (picture / picture.amax(0).clamp(min=1)).flip(0).permute(1, 2, 0)


def tiles(a: argparse.Namespace) -> None:
    from PIL import Image

    names = a.bands.split(",")
    paths = [str(a.maps / f"{a.kind}_{b}.fits") for b in names]
    maps = torch.stack([torchfits.read(p) for p in paths]).float()
    maps -= maps[:, ::7, ::7].flatten(1).nanmedian(1).values[:, None, None]
    cell = torchfits.read_header(paths[0], 0)["CDELT2"] * 3600
    blurs, level = [b / cell for b in a.blurs], 0
    while True:
        size, count = maps.shape[-1], 0
        for v in range(0, size, TILE):
            for u in range(0, size, TILE):
                box = [slice(max(0, k - MARGIN), k + TILE + MARGIN) for k in (v, u)]
                part = maps[:, box[0], box[1]].nan_to_num()
                y, x = v - box[0].start, u - box[1].start
                picture = coloured(part, blurs, a.white)[y : y + TILE, x : x + TILE]
                # north is up in the picture, and the first row of a map is the southernmost
                image = (255 * picture.flip(0)).round().to(torch.uint8).numpy()
                name = f"{level}_{u // TILE}_{v // TILE}.{a.files}"
                Image.fromarray(image).save(a.out / name, quality=a.quality)
                count += 1
        print("level", level, size, "cells", count, "pictures", flush=True)
        if size <= TILE:
            break
        maps = F.avg_pool2d(maps[None], 2, ceil_mode=True, count_include_pad=False)[0]
        # the mean over cells widens all filters by the same, and only the differences count
        blurs, level = [b / 2 for b in blurs], level + 1


def write(path: Path, image: Tensor, header: dict, band: str) -> None:
    card = {k: v for k, v in header.items() if not k.startswith("NAXIS")}
    torchfits.write(
        path, image, header=card | {"BUNIT": "MJy/sr", "FILTER": band}, overwrite=True
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    what = p.add_subparsers(required=True)
    q = what.add_parser("fields")
    q.set_defaults(run=fields)
    q.add_argument("out", type=Path)
    q.add_argument("ra", type=float)
    q.add_argument("dec", type=float)
    q.add_argument("count", type=int)
    q.add_argument("visits", type=int, nargs="+")
    q.add_argument("--first", default="p", help="with which the names begin")
    q = what.add_parser("skies")
    q.set_defaults(run=skies)
    for name in ("list", "fields", "rule", "sure", "out", "scratch"):
        q.add_argument(name, type=Path)
    q.add_argument("--wait", type=float, default=30, help="minutes")
    q.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    q = what.add_parser("join")
    q.set_defaults(run=join)
    q.add_argument("skies", type=Path)
    q.add_argument("out", type=Path)
    q = what.add_parser("tiles")
    q.set_defaults(run=tiles)
    q.add_argument("maps", type=Path)
    q.add_argument("out", type=Path)
    q.add_argument("kind", help="sky or coadd")
    q.add_argument("bands", help="as in the names of the maps")
    q.add_argument("--blurs", type=float, nargs=3, required=True, help="arcsec")
    q.add_argument(
        "--white", type=float, nargs=3, required=True, help="the light that looks white"
    )
    q.add_argument("--files", default="webp")
    q.add_argument("--quality", type=int, default=82)
    a = p.parse_args()
    if a.run is not fields:  # all others write into folders
        for name in {"out", "scratch"} & vars(a).keys():
            getattr(a, name).mkdir(parents=True, exist_ok=True)
    a.run(a)


if __name__ == "__main__":
    main()
