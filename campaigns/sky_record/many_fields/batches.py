"""Batches for training one rule on many fields, made anew at every step.

A sample is a square patch of sky: a place in a field, an angle, a flip, a cell size and up to five filters, all drawn at
random. The exposures of every filter are split at random into those the rule is given and two halves that it must
predict. The given ones are added to the cells as ``torchsky.experimental.record.gather`` adds them; the others stay
pixels.

``Fields`` holds prepared fields in memory (see ``prepare.py``) and picks the blocks of 32 x 32 pixels that a batch needs,
on the CPU. ``lay`` puts them on the sky, on any device.
"""

from __future__ import annotations

import json
import math
import mmap
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from filters import FILTERS
from torch import Tensor
from torch.nn import functional as F
from torchsky.experimental.learned import Bands

SIDE = 32  # pixels of a block
UNUSED = 128  # added to a weight that the cleaning refused
_AT = (np.arange(12) + 0.5) / 6 - 1
POINTS = np.stack(np.meshgrid(_AT, _AT), -1).reshape(-1, 2)  # of a square from -1 to 1
NOISY = 1.35  # measured over stated noise; more than this is not noise
FAR = 0.5  # arcsec; a visit moved by more must be confirmed by the sky of all exposures
FEW = 16  # tiles at least that put a filter on the frame of another
LOOSE = 1 / 8  # width of its blur by which it may be misplaced there


def slip(frame: dict) -> float:
    """The error of the place of a filter on the frame of another, arcsec: that of a median over tiles, if not given."""
    if "error_arcsec" in frame:
        return frame["error_arcsec"]
    return 1.25 * frame["scatter_arcsec"] / math.sqrt(frame["tiles"])


def loose(row: dict) -> bool:
    """Whether the place of a filter is not known well enough. The filter that the others are put on has no frame, and one
    that Gaia's stars have placed needs no tiles."""
    frame = row.get("frame")
    if frame is None:
        return False
    few = frame.get("tiles", FEW) < FEW
    return few or slip(frame) > LOOSE * row["fwhm_arcsec"]


def read_field(path: Path) -> dict:
    """What ``prepare.py`` wrote of a field, without the filters whose exposures do not lie on each other.

    The noise of an exposure was measured where its field is calmest. In the blank fields it is 0.9 to 1.3 times the stated
    one. Where it seems to be more, light covers the whole field and what was measured is not noise: there the stated
    noise is taken. What ``noise.py`` has found since is beside the field."""
    d = torch.load(path, weights_only=True)
    since = path.resolve().with_suffix(".noise")
    since = json.loads(since.read_text()) if since.exists() else {}
    report, bands = json.loads(path.with_suffix(".json").read_text())["report"], {}
    for name, band in d["bands"].items():
        r = report[name]
        lost = max(r["moved_arcsec"]) > FAR and not r["moved_again_arcsec"]
        if lost or loose(r):
            continue
        seen = torch.tensor(r["noise"])
        more = torch.where(seen > NOISY, seen**2, 1.0) / since.get(name, 1.0)
        bands[name] = band | {
            "scale": band["scale"] * more,
            "light": band["light"] * more,
            "files": r["files"],
        }
    return d | {"bands": bands}


def corners_of(place: np.ndarray) -> np.ndarray:
    """The corners ``(..., V, U, 2, 4)`` of the blocks of a lattice ``(..., 2, V + 1, U + 1)`` of positions."""
    p = place
    corners = np.stack(
        [p[..., :-1, :-1], p[..., :-1, 1:], p[..., 1:, :-1], p[..., 1:, 1:]], -1
    )
    return np.moveaxis(corners, -4, -2)


def within(corners: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Which of the points ``(2, P)`` lie in each of the blocks ``(K, 2, 4)``."""
    first, right, up = (corners[..., k, None] for k in (0, 1, 2))
    right, up, d = right - first, up - first, points - first
    across = right[:, 0] * up[:, 1] - right[:, 1] * up[:, 0]
    s = (d[:, 0] * up[:, 1] - d[:, 1] * up[:, 0]) / across
    t = (right[:, 0] * d[:, 1] - right[:, 1] * d[:, 0]) / across
    return (s >= 0) & (s < 1) & (t >= 0) & (t < 1)


def kept(blocks: np.ndarray) -> np.ndarray:
    """A copy in memory of its own, which the system gets back with the array. What ``free`` gets back stays with the
    process here (see ``canfar.sh``), and fields that come and go would leave more and more holes in it."""
    own = np.frombuffer(mmap.mmap(-1, blocks.nbytes), dtype=blocks.dtype)
    own = own.reshape(blocks.shape)
    own[...] = blocks
    return own


class Band:
    """The exposures of one filter of a field, as blocks of pixels."""

    def __init__(self, d: dict) -> None:
        blocks = d["place"].shape[-2] - 1, d["place"].shape[-1] - 1
        self.exposures, self.shape = len(d["data"]), blocks
        self.data = kept(d["data"].reshape(-1, SIDE, SIDE).numpy())
        self.weight = kept(d["weight"].reshape(-1, SIDE, SIDE).numpy())
        self.sky = kept(d["sky"].reshape(-1, SIDE, SIDE).numpy())
        # (E, 2, V + 1, U + 1) arcsec
        self.corners = corners_of(d["place"].numpy()).reshape(-1, 2, 4)
        self.middle = self.corners.mean(-1)
        self.reach = float(
            np.nanmax(np.linalg.norm(self.corners - self.middle[..., None], axis=1))
        )
        self.used = ((self.weight > 0) & (self.weight < UNUSED)).mean((1, 2)) > 0.1
        self.used &= np.isfinite(self.middle).all(1)
        self.owner = np.repeat(np.arange(self.exposures), blocks[0] * blocks[1])
        self.sigma, self.fwhm = float(d["sigma"]), float(d["width_arcsec"])
        self.scale, self.light = d["scale"].numpy(), d["light"].numpy()
        self.area = float(np.nanmedian(self._area()))  # of one pixel, arcsec^2

    def _area(self) -> np.ndarray:
        a, b = (
            self.corners[..., 1] - self.corners[..., 0],
            self.corners[..., 2] - self.corners[..., 0],
        )
        return np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / SIDE**2

    def near(
        self, place: np.ndarray, turn: np.ndarray, half: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """The blocks that touch a turned square, and the share of the square that each exposure covers."""
        close = np.flatnonzero(
            self.used & (np.abs(self.middle - place).max(1) < 1.5 * half + self.reach)
        )
        q = (self.middle[close] - place) @ turn.T
        close = close[(np.abs(q) < half + self.reach).all(1)]
        points = (place + half * POINTS @ turn).T
        inside = within(self.corners[close], points).mean(1)
        return close, np.bincount(self.owner[close], inside, minlength=self.exposures)


class Field:
    def __init__(self, path: Path) -> None:
        d = read_field(path)
        self.name, self.kind, self.size = (
            d["about"]["name"],
            d["about"]["kind"],
            float(d["size"]),
        )
        self.bands = {
            k: Band(b)
            for k, b in sorted(d["bands"].items(), key=lambda i: FILTERS[i[0]][0])
        }


@dataclass
class Blocks:
    """What a batch needs of the exposures: ``K`` blocks of pixels, and what is true of each sample and band."""

    data: Tensor  # (K, 32, 32) in units of the filter's noise
    weight: Tensor  # (K, 32, 32)
    sky: Tensor  # (K, 32, 32) the sky of all exposures
    scale: Tensor  # (K,) weight of one unit of ``weight``
    corners: Tensor  # (K, 2, 4) cells
    slot: Tensor  # (K,) sample x bands + band
    role: Tensor  # (K,) 0: given; 1, 2: to predict
    level: Tensor  # (N, B) a constant added to all exposures of a given band, in units of the noise
    messy: Tensor  # (N, B) whether the given exposures keep the values that the cleaning refused
    unit: Tensor  # (N, B) the unit of the maps, in units of the noise
    given: Tensor  # (N, B) exposures given
    pixel: Tensor  # (N, B) side of a pixel, arcsec
    edge: Tensor  # (N, B, 3) the given exposures end where the product of the first two with x and y is the third
    about: Bands  # (N, B) each
    size: int  # cells along a side
    names: tuple[str, ...]  # field and filter of every slot

    def to(self, device: torch.device | str) -> Blocks:
        def move(x):
            if isinstance(x, Bands):
                return Bands(*(move(getattr(x, f.name)) for f in fields(Bands)))
            return x.to(device, non_blocking=True) if isinstance(x, Tensor) else x

        return Blocks(*(move(getattr(self, f.name)) for f in fields(Blocks)))


@dataclass(frozen=True)
class Draw:
    """How a batch is drawn."""

    cells: int = 6 * 5 * 256**2  # over all samples and bands
    sizes: tuple[int, ...] = (256, 256, 384)
    most_bands: int = 5
    hidden: float = 0.2  # share of the bands that get no exposure
    sharp: tuple[float, float] = (2.4, 5.5)  # cells per full width of the sharpest band
    held: int = 4  # exposures to predict, at most, per band
    messy: float = 0.3
    # every other sample is said to be larger or smaller on the sky than it is, by this factor at most, so that the rule
    # does not count on the widths of the telescopes that it has seen
    zoom: float = 1.0
    # share of the samples where the given exposures of most filters end at a line
    edges: float = 0.0


class Fields:
    def __init__(self, paths: list[Path]) -> None:
        self.fields = [Field(p) for p in paths]

    def sample(
        self,
        rng: np.random.Generator,
        count: int,
        size: int,
        draw: Draw,
        given: int | None = None,
    ):
        """One patch with ``count`` filters: its geometry, and for every filter its blocks and their roles."""
        while True:
            field = self.fields[rng.integers(len(self.fields))]
            names = list(field.bands)
            if len(names) < count:
                continue
            names = sorted(
                rng.choice(names, count, replace=False), key=lambda b: FILTERS[b][0]
            )
            fwhm = np.array([field.bands[b].fwhm for b in names])
            cell = float(fwhm.min() / rng.uniform(*draw.sharp))
            half = size * cell / 2
            place = rng.uniform(-field.size / 2, field.size / 2, 2)
            angle = rng.uniform(0, 2 * math.pi)
            turn = np.array(
                [
                    [math.cos(angle), -math.sin(angle)],
                    [math.sin(angle), math.cos(angle)],
                ]
            )
            turn[:, 0] *= rng.choice([-1.0, 1.0])
            picked, ok = [], True
            for b in names:
                near, share = field.bands[b].near(place, turn, half)
                there = np.flatnonzero(share > 0.6)
                if len(there) < 3:
                    ok = False
                    break
                picked.append((near, there))
            if not ok:
                continue
            hidden = rng.random(count) < (draw.hidden if count > 1 else 0.0)
            if hidden.all():
                hidden[rng.integers(count)] = False
            out = []
            for name, (near, there), none in zip(names, picked, hidden, strict=True):
                band = field.bands[name]
                there = rng.permutation(there)
                most = len(there) - 2
                k = (
                    given
                    if given is not None
                    else int(rng.integers(1, most + 1))
                    if rng.random() < 0.6
                    else 1
                )
                k = 0 if none else min(k, most)
                rest = there[k : k + draw.held]
                role = np.full(band.exposures, -1)
                role[there[:k]], role[rest[::2]], role[rest[1::2]] = 0, 1, 2
                r = role[band.owner[near]]
                out.append((name, band, near[r >= 0], r[r >= 0], k))
            return field, place, turn, cell, out

    def batch(
        self,
        rng: np.random.Generator,
        draw: Draw,
        count: int | None = None,
        given: int | None = None,
    ) -> Blocks:
        size = int(rng.choice(draw.sizes))
        most = min(draw.most_bands, max(len(f.bands) for f in self.fields))
        count = count or int(rng.integers(1, most + 1))
        samples = max(1, draw.cells // (count * size**2))
        parts: dict[str, list] = {
            k: [] for k in ("data", "weight", "sky", "scale", "corners", "slot", "role")
        }
        rows, names = [], []
        for i in range(samples):
            field, place, turn, cell, out = self.sample(rng, count, size, draw, given)
            zoom = 1.0
            if draw.zoom > 1 and rng.random() < 0.5:
                zoom = draw.zoom ** rng.uniform(-1, 1)
            angle = rng.uniform(0, 2 * math.pi)
            across, along = math.cos(angle), math.sin(angle)
            end = (across + along) * (size - 1) / 2 + size * rng.uniform(-0.4, 0.4)
            ends = rng.random() < draw.edges
            row = []
            for j, (name, band, near, role, k) in enumerate(out):
                names.append(f"{field.name} {name}")
                owner = band.owner[near]
                parts["data"].append(band.data[near])
                parts["weight"].append(band.weight[near])
                parts["sky"].append(band.sky[near])
                parts["scale"].append(band.scale[owner])
                corners = (
                    np.einsum("ab,kbc->kac", turn, band.corners[near] - place[:, None])
                    / cell
                    + (size - 1) / 2
                )
                parts["corners"].append(corners.astype(np.float32))
                parts["slot"].append(np.full(len(near), i * count + j))
                parts["role"].append(role)
                # the unit: noise of the given exposures over one blur, or of one exposure where none is given
                seen = (
                    np.flatnonzero(
                        np.bincount(owner[role == 0], minlength=band.exposures)
                    )
                    if k
                    else owner[:1]
                )
                depth = float((127 * band.scale[seen]).sum()) * 0.8
                unit = math.sqrt(band.area / (depth * band.fwhm**2)) * math.exp(
                    rng.normal(0, 0.2)
                )
                level = rng.normal(0, 0.3) if k and rng.random() < 0.5 else 0.0
                wave, width = FILTERS[name]
                light = float(band.light.mean()) * unit
                messy = rng.random() < draw.messy
                cut = ends and k and rng.random() < 0.7
                row.append(
                    (
                        wave,
                        width,
                        band.fwhm * zoom,
                        cell * zoom,
                        unit * band.sigma,
                        light,
                        unit,
                        level,
                        messy,
                        k,
                        math.sqrt(band.area) * zoom,
                        *((across, along, end) if cut else (0.0, 0.0, 1.0)),
                    )
                )
            rows.append(row)
        table = torch.tensor(np.array(rows, dtype=np.float64)).permute(2, 0, 1)
        cat = {k: torch.from_numpy(np.concatenate(v)) for k, v in parts.items()}
        return Blocks(
            **cat,
            about=Bands(*table[:6].float()),
            unit=table[6].float(),
            level=table[7].float(),
            messy=table[8] > 0.5,
            given=table[9].long(),
            pixel=table[10].float(),
            edge=table[11:].permute(1, 2, 0).float(),
            size=size,
            names=tuple(names),
        )


# ------------------------------------------------------------------ on the device
def cubic(t: Tensor) -> Tensor:
    """Weights that share a value between four cells: those of ``torchsky.experimental.record``."""
    a, b, c = t + 1, t - 1, t - 2
    return torch.stack(
        [-t * b * c / 6, a * b * c / 2, -a * t * c / 2, a * t * b / 6], -1
    )


def linear(t: Tensor) -> Tensor:
    return torch.stack([1 - t, t], -1)


def spline(t: Tensor) -> Tensor:
    """Weights of the four cubic B-splines around a position."""
    s = 1 - t
    return (
        torch.stack([s**3, 4 - 6 * t**2 + 3 * t**3, 4 - 6 * s**2 + 3 * s**3, t**3], -1)
        / 6
    )


def knots(maps: Tensor) -> Tensor:
    """Coefficients of the cubic splines through ``maps`` ``(..., H, W)``."""
    room = 16
    wide = F.pad(maps, [room] * 4, mode="replicate")
    size = wide.shape[-2:]
    y = (
        2 + torch.cos(2 * math.pi * torch.fft.fftfreq(size[0], device=maps.device))
    ) / 3
    x = (
        2 + torch.cos(2 * math.pi * torch.fft.rfftfreq(size[1], device=maps.device))
    ) / 3
    out = torch.fft.irfft2(torch.fft.rfft2(wide) / (y[:, None] * x), s=size)
    return out[..., room:-room, room:-room]


def nodes(
    x: Tensor, y: Tensor, slot: Tensor, size: int, weights
) -> tuple[Tensor, Tensor]:
    """Flat index and weight ``(N, k * k)`` of the nodes around positions that are well inside a map."""
    x0, y0 = x.floor(), y.floor()
    wx, wy = weights(x - x0), weights(y - y0)
    k = wx.shape[-1]
    o = torch.arange(k, device=x.device) - (k // 2 - 1)
    across = x0.long()[:, None] + o
    index = (slot[:, None] * size + y0.long()[:, None] + o)[:, :, None] * size + across[
        :, None
    ]
    return index.flatten(1), (wy[:, :, None] * wx[:, None]).flatten(1)


def add(values: Tensor, index: Tensor, weight: Tensor, count: int) -> Tensor:
    """Add ``values`` ``(C, N)`` to ``C`` flat maps of ``count`` cells."""
    out = torch.zeros(len(values), count, device=values.device)
    for v, o in zip(values, out, strict=True):
        o.index_add_(0, index.flatten(), (v[:, None] * weight).flatten())
    return out


@dataclass
class Laid:
    """A batch on the sky. Maps are ``(N, B, H, W)`` in units of each band; pixels are flat."""

    data: Tensor  # the record of the given exposures
    weight: Tensor
    x: Tensor  # (P,) of the pixels to predict, cells
    y: Tensor
    slot: Tensor
    value: Tensor
    known: Tensor  # inverse variance of a blank value
    sky: Tensor  # the sky of all exposures there
    half: Tensor  # which half of the exposures


def lay(b: Blocks) -> Laid:
    """Put the blocks on the sky: the given exposures as sums over the cells, the others as pixels."""
    n, bands = b.unit.shape
    size, device = b.size, b.data.device
    a = (torch.arange(SIDE, device=device) + 0.5) / SIDE
    v, u = a[:, None], a[None]
    share = torch.stack(
        [(1 - v) * (1 - u), (1 - v) * u, v * (1 - u), v * u]
    )  # (4, 32, 32), of the corners
    x, y = torch.einsum("kac,cij->akij", b.corners, share)
    slot = b.slot[:, None, None].expand_as(x)
    unit, level = (
        b.unit.flatten()[b.slot][:, None, None],
        b.level.flatten()[b.slot][:, None, None],
    )
    raw = b.weight.float()
    refused = raw >= UNUSED
    known = (raw - UNUSED * refused) * b.scale[:, None, None].float() * unit**2
    value, sky = ((m.float() + level) / unit for m in (b.data, b.sky))
    role = b.role[:, None, None]
    good = (known > 0) & (x > 1) & (x < size - 2) & (y > 1) & (y < size - 2)
    across, along, end = b.edge.flatten(0, 1)[b.slot].T[..., None, None]
    mine = good & (role == 0) & (across * x + along * y < end)
    mine &= ~refused | b.messy.flatten()[b.slot][:, None, None]
    index, share = nodes(x[mine], y[mine], slot[mine], size, cubic)
    w = known[mine]
    maps = add(
        torch.stack([w * value[mine], w]), index, share, n * bands * size**2
    ).view(2, n, bands, size, size)
    theirs = good & (role > 0) & ~refused
    return Laid(
        maps[0],
        maps[1],
        *(m[theirs] for m in (x, y, slot, value, known, sky)),
        role.expand_as(x)[theirs],
    )
