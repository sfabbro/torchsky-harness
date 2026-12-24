"""What stays on the pixels of a detector from one exposure to the next, on prepared fields.

A part of the noise of an exposure is not new each time: the noise of the dark frame or of the flat field that was taken
from all of them. It stays on the pixels while the sky moves over them. Two exposures that look at different places
share it, and nothing else, in the same pixel. So the mean product of what the common sky leaves in both is the variance
of the pattern.

``survey`` writes for every filter the share of the noise that each pair has in common, how far apart on the sky the same
pixel looks in both, and which exposures see each square of the test.

``clean`` writes the fields without it. The cutouts of one detector, of all its filters, go to their places on the
detector, which the pattern itself tells, and ``torchsky.experimental.record.whiten`` takes from each what the others
tell about the noise of its pixels. The common sky of ``prepare.py`` serves as the sky. What two exposures share that look
at one place with the same pixels stays in both, so the new files hold the place of every cutout on its detector, and
``score.py`` keeps such exposures from checking each other.

usage: pattern.py survey FIELDS_DIR OUT.json SCRATCH_DIR --names f009,f031 [--most 12]
       pattern.py clean FIELDS_DIR OUT_DIR SCRATCH_DIR --names f009,f031
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from batches import SIDE, UNUSED
from filters import PIXEL, camera
from prepare import FULL
from score import SHARP, Filter, Lattice, covering, open_field, square
from torch import Tensor
from torch.nn import functional as F
from torchsky.experimental.record import Exposure, _apart, _parted, _remainder

SURE = 8.0  # standard deviations at which a shared pattern counts as found
LEAST = 2e4  # pixels that two exposures must have in common
FAINT = 5.0  # noise of one value; where there is more light, a residual can be an error of the sky
CLIP, WIDE = 4.0, 33  # as ``whiten`` has them
# rows and columns of a whole detector, in blocks; a cutout that has all of them can only be at one place
BLOCKS = {
    "short": [64, 64],
    "long": [64, 64],
    "ACS": [64, 128],
    "UVIS": [64, 128],
    "IR": [31, 31],
}
ROUNDS = 10  # in which every exposure may still move


def residual(f: Filter, k: int) -> tuple[Tensor, Tensor]:
    """What the common sky leaves in the faint pixels of an exposure, in units of its scatter and without the median of each
    row and column, and which pixels these are."""
    e, light = f.exposures[k], f.everything[k]
    noise = e.variance.sqrt()
    left = torch.where(
        e.keep & (light < FAINT * noise), (e.data - light) / noise, math.nan
    )
    for way in (1, 0):
        left = left - left.nanmedian(way, keepdim=True).values
    there = left[torch.isfinite(left)]
    if there.numel() < LEAST:
        return torch.zeros_like(left), torch.zeros_like(left)
    ok = left.abs() < 4 * 1.4826 * there.abs().median()
    left = torch.where(ok, left, 0.0)
    return left / left[ok].square().mean().sqrt(), ok.to(left)


def spectra(left: Tensor, ok: Tensor, size: tuple[int, int]) -> tuple[Tensor, Tensor]:
    return torch.fft.rfft2(left, size), torch.fft.rfft2(ok, size)


def at_blocks(spectrum: Tensor, size: tuple[int, int]) -> Tensor:
    """``torch.fft.irfft2`` at the first pixel of every block. Along the rows frequencies that are alike there add up."""
    rows = size[0] // SIDE
    folded = spectrum.view(SIDE, rows, -1).mean(0)
    return torch.fft.irfft2(folded, (rows, size[1]))[:, ::SIDE]


def pair(
    a: tuple[Tensor, Tensor], b: tuple[Tensor, Tensor], size: tuple[int, int]
) -> dict:
    """The shift, in blocks, at which two exposures are most alike, and how much of their noise they share there. Every
    exposure was cut from the detector in whole blocks."""
    both, alike = (at_blocks(a[i].conj() * b[i], size) for i in (1, 0))
    sure = torch.where(both > LEAST, alike / both.clamp(min=1).sqrt(), 0.0)
    best = int(sure.argmax())
    row, column = best // sure.shape[1], best % sure.shape[1]
    shift = [
        at - n if at >= n // 2 else at
        for at, n in zip((row, column), sure.shape, strict=True)
    ]
    return {
        "shift": shift,
        "sigma": float(sure[row, column]),
        "share": float((alike / both.clamp(min=1))[row, column]),
    }


def apart(a: Tensor, b: Tensor, shift: list[int]) -> float:
    """How far apart on the sky, in arcsec, the same pixel looks: ``a`` and ``b`` are the places of the corners of blocks."""
    dy, dx = shift
    rows, columns = (
        min(p, q - d) for p, q, d in zip(a.shape[1:], b.shape[1:], shift, strict=True)
    )
    top, left = max(0, -dy), max(0, -dx)
    if rows <= top or columns <= left:
        return math.inf
    far = (
        b[:, top + dy : rows + dy, left + dx : columns + dx]
        - a[:, top:rows, left:columns]
    )
    far = far[:, torch.isfinite(far).all(0)]
    return float(far.mean(1).norm()) if far.numel() else math.inf


def measure(f: Filter, most: int) -> dict:
    n = min(most, len(f.exposures))
    size = tuple(2 * max(e.data.shape[i] for e in f.exposures[:n]) for i in (0, 1))
    ready = [spectra(*residual(f, k), size) for k in range(n)]
    pairs = []
    for a in range(n):
        for b in range(a + 1, n):
            row = pair(ready[a], ready[b], size)
            if row["sigma"] > SURE:
                places = (f.exposures[k].wcs.place for k in (a, b))
                pairs.append(
                    {"pair": [a, b], "apart": apart(*places, row["shift"])} | row
                )
    return {
        "exposures": len(f.exposures),
        "looked at": n,
        "fwhm": f.fwhm,
        "pairs": pairs,
    }


@dataclass
class Detector:
    """Exposures whose cutouts show the same pattern."""

    members: list[tuple[str, int]]  # filter and number
    corners: list[tuple[int, int]]  # block of the detector where each cutout begins


def meeting(a: Tensor, b: Tensor) -> Tensor:
    """The shift, in blocks, at which two exposures look at one place, from the places of the corners of their blocks."""
    row, column = (n // 2 for n in a.shape[1:])
    far = b - a[:, row : row + 1, column : column + 1]
    nearest = int(far.norm(dim=0).nan_to_num(math.inf).argmin())
    v = min(nearest // b.shape[2], b.shape[1] - 2)
    u = min(nearest % b.shape[2], b.shape[2] - 2)
    step = torch.stack([b[:, v + 1, u] - b[:, v, u], b[:, v, u + 1] - b[:, v, u]], 1)
    return b.new_tensor([v - row, u - column]) - torch.linalg.solve(step, far[:, v, u])


def detectors(field: dict[str, Filter]) -> list[Detector]:
    """The exposures of a field sorted by detector, with the place of every cutout on it.

    Two exposures of one detector are alike at the shift between their cutouts. So the first two are the surest pair, and
    then each exposure goes where it is most alike to all that have a place, one by one, the surest first. What two
    exposures have in common where they look at one place does not count: light that the common sky lacks is alike too."""
    cameras, out = defaultdict(list), []
    for band, f in field.items():
        cameras[camera(band)] += [(band, k) for k in range(len(f.exposures))]
    for name, items in cameras.items():
        found = [field[b].exposures[k] for b, k in items]
        shapes = torch.tensor([e.data.shape for e in found]) // SIDE
        size = tuple(2 * SIDE * int(n) for n in shapes.amax(0))
        ready = [spectra(*residual(field[b], k), size) for b, k in items]
        whole = torch.tensor(BLOCKS.get(name, [n // SIDE for n in size]))
        whole = torch.maximum(whole, shapes.amax(0))
        rows, columns = (n // SIDE for n in size)
        v, u = (torch.fft.fftfreq(n, 1 / n) for n in (rows, columns))
        n = len(items)
        alike, both = (torch.zeros(n, n, rows, columns) for _ in range(2))
        for a in range(n):
            for b in range(a + 1, n):
                sums = [
                    at_blocks(ready[a][i].conj() * ready[b][i], size).cpu()
                    for i in (0, 1)
                ]
                on = (v >= shapes[b, 0] - whole[0]) & (v <= whole[0] - shapes[a, 0])
                across = (u >= shapes[b, 1] - whole[1]) & (u <= whole[1] - shapes[a, 1])
                y, x = meeting(found[a].wcs.place, found[b].wcs.place).tolist()
                block = SIDE * PIXEL[name]
                least = 2 * max(field[items[k][0]].fwhm for k in (a, b))
                far = torch.hypot(v[:, None] - y, u - x) * block > least
                fine = on[:, None] & across & far
                for out_, m in zip((alike, both), sums, strict=True):
                    out_[a, b] = torch.where(fine, m, 0.0)
                    # the other way round every shift changes its sign
                    out_[b, a] = out_[a, b].flip((0, 1)).roll((1, 1), (0, 1))
        del ready
        out += together(alike, both, items)
    return out


def together(alike: Tensor, both: Tensor, items: list) -> list[Detector]:
    """Groups of exposures that share a pattern, and their places, from the sums over the pixels that each pair has in
    common at every shift: of the products, and of ones."""
    size, left, out = alike.shape[2:], list(range(len(items))), []

    def best(k: int, place: dict[int, tuple[int, int]]) -> tuple[float, int, int]:
        """Where an exposure is most alike to those that have a place."""
        total = torch.zeros(2, *size)
        for a, (row, column) in place.items():
            if a != k:  # place of ``k`` = that of ``a`` - shift
                maps = torch.stack([alike[a, k], both[a, k]]).flip((1, 2))
                total += maps.roll((1 + row, 1 + column), (1, 2))
        sure = torch.where(
            total[1] > LEAST, total[0] / total[1].clamp(min=1).sqrt(), 0.0
        )
        at = int(sure.argmax())
        row, column = (
            (i + n // 2) % n - n // 2
            for i, n in zip((at // size[1], at % size[1]), size, strict=True)
        )
        return float(sure.flatten()[at]), row, column

    while left:
        sure = torch.where(both > LEAST, alike / both.clamp(min=1).sqrt(), 0.0)
        sure = sure.amax((-1, -2))[left][:, left]
        first = left[int(sure.argmax()) // len(left)]
        place = {first: (0, 0)}
        while rest := [k for k in left if k not in place]:
            found = {k: best(k, place) for k in rest}
            k = max(found, key=lambda k: found[k][0])
            if found[k][0] <= SURE:
                break
            place[k] = found[k][1:]
        for _ in range(ROUNDS if len(place) > 2 else 0):
            before = dict(place)
            for k in place:
                place[k] = best(k, place)[1:]
            if place == before:
                break
        corner = [min(p[i] for p in place.values()) for i in (0, 1)]
        out.append(
            Detector(
                [items[k] for k in place],
                [(p[0] - corner[0], p[1] - corner[1]) for p in place.values()],
            )
        )
        left = [k for k in left if k not in place]
    return out


@dataclass
class Moved:
    """The pointing of an exposure whose cutout lies in a larger array."""

    lattice: Lattice
    row: int
    column: int

    def pixel_to_world(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        return self.lattice.pixel_to_world(x - self.column, y - self.row)


def on_detector(d: Detector, field: dict[str, Filter]) -> list[Exposure]:
    """The exposures in arrays that hold all their cutouts, each at its place."""
    found = [field[b].exposures[k] for b, k in d.members]
    rows, columns = (
        max(
            e.data.shape[i] + c[i] * SIDE for e, c in zip(found, d.corners, strict=True)
        )
        for i in (0, 1)
    )
    out = []
    for e, (row, column) in zip(found, d.corners, strict=True):
        row, column = row * SIDE, column * SIDE
        high, wide = e.data.shape
        room = column, columns - column - wide, row, rows - row - high
        data, photon = F.pad(e.data, room), F.pad(e.photon, room)
        variance, mask = F.pad(e.variance, room, value=1.0), F.pad(e.mask, room)
        wcs = Moved(e.wcs, row, column)
        out.append(Exposure(data, variance, wcs, e.response, e.band, mask, photon))
    return out


def without(d: Detector, about: dict, field: dict[str, Filter]) -> tuple[list, Tensor]:
    """The exposures of a detector without the pattern, cut out again, and the shares that they had."""
    wide = on_detector(d, field)
    cell = min(field[b].fwhm for b, _ in d.members) / SHARP
    rows, cuts = [], []
    for e, (band, k), (row, column) in zip(wide, d.members, d.corners, strict=True):
        light = torch.zeros_like(e.data)
        high, across = field[band].exposures[k].data.shape
        cut = (
            slice(row * SIDE, row * SIDE + high),
            slice(column * SIDE, column * SIDE + across),
        )
        light[cut] = field[band].everything[k]
        faint = e.keep & (light < FAINT * e.variance.sqrt())
        noise = torch.where(faint, e.variance, 0.0)
        rows.append(_remainder(e, light, noise, CLIP, WIDE))
        cuts.append(cut)
    blocks = _apart(wide, square(about, cell, about["size"], (0.0, 0.0)))
    # Nobody knows yet which exposures will be given together. So the variance of each is that of one alone.
    alone = [b._replace(alike=torch.zeros_like(b.alike)) for b in blocks]
    new, share = _parted(wide, rows, alone)
    return [(e.data[c], e.variance[c]) for e, c in zip(new, cuts, strict=True)], share


def put(band: dict, k: int, data: Tensor, variance: Tensor, before: Exposure) -> None:
    """Store an exposure as ``prepare.py`` does. The photons of a source add as much noise as before."""
    rows, columns = (n // SIDE for n in data.shape)

    def blocks(m: Tensor) -> Tensor:
        return m.view(rows, SIDE, columns, SIDE).permute(0, 2, 1, 3)

    at = k, slice(0, rows), slice(0, columns)
    old = band["weight"][at]
    weight = blocks(band["sigma"] ** 2 / variance).cpu()
    best = float(torch.quantile(weight[old > 0][::101], 0.99))
    coded = (weight / best * FULL).round().clamp(1, FULL) + UNUSED * (old >= UNUSED)
    value = (blocks(data).cpu() / band["sigma"]).clamp(-6e4, 6e4)
    band["data"][at] = torch.where(old > 0, value, 0.0).half()
    band["weight"][at] = torch.where(old > 0, coded, 0.0).to(torch.uint8)
    band["scale"][k] = best / FULL
    less = (variance / before.variance)[before.keep].median()
    band["light"][k] = float(band["light"][k]) / float(less)


def clean(path: Path, out: Path, scratch: Path, device: str) -> None:
    about, field = open_field(path, scratch, device)
    d = torch.load(path, weights_only=True)
    report = json.loads(path.with_suffix(".json").read_text())
    for name, f in field.items():
        # what open_field makes of the stated noise, it must find again
        band, n = d["bands"][name], len(f.exposures)
        band["light"] = torch.full((n,), f.light * band["sigma"])
        band["spot"] = torch.full((n, 3), -1)
        report["report"][name] |= {"shared": [0.0] * n}
    for number, one in enumerate(detectors(field)):
        if len(one.members) < 2:
            continue
        new, share = without(one, about, field)
        for (name, k), (data, variance), corner, part in zip(
            one.members, new, one.corners, share.diagonal().tolist(), strict=True
        ):
            put(d["bands"][name], k, data, variance, field[name].exposures[k])
            d["bands"][name]["spot"][k] = torch.tensor([number, *corner])
            row = report["report"][name]
            row["shared"][k], row["noise"][k] = round(part, 4), 1.0
    out.mkdir(parents=True, exist_ok=True)
    torch.save(d, out / f"{path.name}.part")
    (out / path.with_suffix(".json").name).write_text(json.dumps(report))
    (out / f"{path.name}.part").rename(out / path.name)
    for name in field:
        print(path.stem, name, report["report"][name]["shared"], flush=True)


def survey(a: argparse.Namespace) -> None:
    found = {}
    for name in a.names.split(","):
        start = time.time()
        about, field = open_field(a.fields / f"{name}.pt", a.scratch, a.device)
        cell = min(f.fwhm for f in field.values()) / SHARP
        size = 20 / 72 * about["size"]
        targets = [
            square(about, cell, size, (0.75 * size * x, 0.75 * size * y))
            for y in (-1, 1)
            for x in (-1, 1)
        ]
        found[name] = {}
        for band, f in field.items():
            if len(f.exposures) < 2:
                continue
            row = measure(f, a.most)
            row["squares"] = [covering(f, t) for t in targets]
            found[name][band] = row
            shares = sorted(q["share"] for q in row["pairs"])
            near = sum(q["apart"] < f.fwhm for q in row["pairs"])
            print(
                f"{name} {band:18s} {row['exposures']:3d} exposures, {len(shares):3d} pairs share a pattern, ",
                f"in the middle {shares[len(shares) // 2] if shares else 0:.3f} of the noise; {near} at one place",
                f"{time.time() - start:.0f} s",
                flush=True,
            )
        a.out.write_text(json.dumps(found))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("step", choices=("survey", "clean"))
    for name in ("fields", "out", "scratch"):
        p.add_argument(name, type=Path)
    p.add_argument("--names", required=True)
    p.add_argument("--most", type=int, default=12, help="exposures of a filter")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    a.scratch.mkdir(parents=True, exist_ok=True)
    if a.step == "survey":
        return survey(a)
    for name in a.names.split(","):
        start = time.time()
        clean(a.fields / f"{name}.pt", a.out, a.scratch, a.device)
        print(f"{name} {time.time() - start:.0f} s", flush=True)
    return None


if __name__ == "__main__":
    main()
