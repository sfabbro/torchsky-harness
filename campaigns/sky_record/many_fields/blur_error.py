"""How much of the light of a source comes out wrong because its blur is not known exactly.

Two groups of exposures of one place that lie at another angle or date see the same sky through blurs that are wrong in
ways of their own. What remains of the difference beside bright light, beyond the noise, is this error.

usage: blur_error.py sample FIELDS_DIR RULE.pt SURE.pt OUT_DIR SCRATCH_DIR [--names a,b+c] [--member 0 --of 14]
           keeps the difference at a sample of places of every filter, in units of its noise, beside what could explain
           it: how the light varies in windows of several sizes, how much of it there is, and how steep it is. ``b+c``
           are two fields of the same place, taken together. With ``--dates`` the fields are files of ``dates.py
           places``, and the weights are not used.
       blur_error.py fit OUT.json OUT_DIR...
           the share of a point source that one date gets wrong, for each camera, with torchsky's law, and how well
           this law explains the differences beside others. ``open_exposures`` of torchsky states these shares.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import nircam
import torch
from filters import camera, is_long, telescope
from networks import fitted, load, load_sure, passes
from patch import STEP
from score import SHARP, Filter, only, open_field, square
from torch import Tensor
from torch.nn import functional as F
from torchsky.experimental.learned import Learned
from torchsky.experimental.record import (
    Exposure,
    Record,
    _Blur,
    _curvature,
    _curve,
    _misplaced,
    gather,
    infer,
)
from train import some

CELLS = 800  # side of the square in the middle of a field that is looked at
MOST = 5  # filters that make one sky
TURNED, LATER = 3.0, 3.0  # degrees and days that make another group
PAIRS = 3  # of groups, the largest ones first
KEPT = 1000  # places of a pair in each class of the light
CLASSES = 0, 3, 30, 100, 300, math.inf  # borders, of the light around a place and on it
# arcsec, the side of a square with the noise of a point source
EUCLID = {"Euclid VIS": 0.32, "Euclid Y": 0.585, "Euclid J": 0.656, "Euclid H": 0.742}
GAUSSIANS = 0.12, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0
MOFFATS = (1.25, 0.35), (1.5, 0.2), (1.5, 0.35), (1.5, 0.5), (2.0, 0.35), (2.0, 0.7)
NAMES = [
    "difference",
    "light",
    "slope",
    *(f"gauss {s:g}" for s in GAUSSIANS),
    *(f"moffat {b:g} {a:g}" for b, a in MOFFATS),
    "record",  # as torchsky states it
]
MANY = 300_000  # places are enough for a fit
# in units of the noise, how much light a wrong blur moves at a bright place, and at a blank one
BRIGHT, BLANK = 50.0, 10.0
WITHIN = 0.68  # of the differences are smaller than one standard error


def angle(e: Exposure) -> float:
    """Of the rows of a detector on the sky, in degrees."""
    x = torch.tensor([10.0, 40.0], dtype=torch.float64)
    ra, dec = e.wcs.pixel_to_world(x, torch.full_like(x, 10.0))
    across = (ra[1] - ra[0]) * torch.cos(torch.deg2rad(dec[0]))
    return math.degrees(math.atan2(float(dec[1] - dec[0]), float(across)))


def groups(exposures: Sequence[Exposure], dates: Sequence[int]) -> list[list[Exposure]]:
    """Exposures of one filter by the angle and the date, the largest group first. ``dates`` tells apart what comes from
    different files."""
    out: list[tuple[float, float, int, list[Exposure]]] = []
    for e, date in zip(exposures, dates, strict=True):
        a, t = angle(e), e.time_mjd or 0.0
        for b, u, other, members in out:
            turned = abs((a - b + 180) % 360 - 180)
            if other == date and turned < TURNED and abs(t - u) < LATER:
                members.append(e)
                break
        else:
            out.append((a, t, date, [e]))
    return sorted((members for *_, members in out), key=len, reverse=True)


def windows(width: float, side: int, like: Tensor) -> Tensor:
    """Windows for a blur of this width in cells, ``(K, side, side)``."""
    o = torch.arange(side, device=like.device, dtype=like.dtype) - side // 2
    r2 = (o[:, None] ** 2 + o**2) / width**2
    out = [torch.exp(-r2 / 2 / s**2) for s in GAUSSIANS]
    out += [(1 + r2 / a**2) ** -b for b, a in MOFFATS]
    return torch.stack([w / w.sum() for w in out])


def explain(light: Tensor, kernel: Tensor) -> Tensor:
    """What could explain a difference beside the light ``(H, W)`` of one filter, ``(len(NAMES) - 1, H, W)``, all as fluxes
    of a point source: the light itself, its slope over the width of the blur, and the root of its variance in every window
    over that around a point source of unit flux."""
    light, area = light - light.median(), float(1 / (kernel**2).sum())
    h, w = light.shape
    of_light = _Blur(kernel[None], (h, w)).back(light[None, None])[0] * area
    slope = torch.stack(torch.gradient(of_light)).square().sum(0).sqrt() * area**0.5
    side = 2 * max(len(kernel) // 2, math.ceil(12 * area**0.5)) + 1
    around = windows(area**0.5, side, light)
    point = F.pad(kernel, [(side - len(kernel)) // 2] * 4)
    point = (around * point**2).sum((1, 2)) - (around * point).sum((1, 2)) ** 2
    size = [math.ceil((n + side) / 64) * 64 for n in (h, w)]
    seen = torch.fft.rfft2(torch.stack([light**2, light, torch.ones_like(light)]), size)
    out = []
    for win, one in zip(around, point, strict=True):
        maps = torch.fft.irfft2(seen * torch.fft.rfft2(win, size), size)
        maps = maps[:, side // 2 : side // 2 + h, side // 2 : side // 2 + w]
        spread = maps[0] / maps[2] - (maps[1] / maps[2]) ** 2
        out.append((spread.clamp(min=0) / one).sqrt())
    stated = _misplaced(light[None], kernel[None])[0].sqrt()
    return torch.stack([of_light, slope, *out, stated])


def sample(
    flux: Tensor,
    info: Tensor,
    by: Tensor,
    width: float,
    draw: torch.Generator,
    most: int,
) -> Tensor:
    """A difference ``(H, W)`` with this information at some places, in the order of ``NAMES``, ``(len(NAMES), N)``. All are
    fluxes of a point source in units of the error. ``by`` is what could explain it, and ``width`` that of the blur."""
    edge = math.ceil(width)
    ok = info > 0.2 * info[info > 1e-6 * info.max()].median()
    # not where the edge of what was seen, or of the square, cuts through a source
    no = F.pad((~ok)[None, None].float(), [edge] * 4, value=1.0)
    for one_way in (2 * edge + 1, 1), (1, 2 * edge + 1):
        no = F.max_pool2d(no, one_way, 1)
    ok = no[0, 0] < 0.5
    parts = torch.cat([(flux - flux[ok].median())[None], by])
    parts = parts * info.clamp(min=1e-30).sqrt()
    keep = []
    for name in ("moffat 1.5 0.5", "light"):
        by_this = parts[NAMES.index(name)]
        for low, high in itertools.pairwise(
            CLASSES if name != "light" else CLASSES[2:]
        ):
            at = ok & (by_this >= low) & (by_this < high)
            at = at.flatten().nonzero()[:, 0].cpu()
            keep.append(at[torch.randperm(len(at), generator=draw)[:most]])
    return parts.flatten(1)[:, torch.cat(keep).unique().to(flux.device)].float().cpu()


def of_change(change: Record, by: Tensor, draw: torch.Generator) -> Tensor:
    info = _curvature(_curve(change.weight, change.kernel), change.kernel)[0]
    kernel, (h, w) = change.kernel[0], change.target.shape
    flux = _Blur(kernel, (h, w)).back(change.data)[0] / info.clamp(min=1e-30)
    width = float((kernel[0] ** 2).sum()) ** -0.5
    return sample(flux, info, by, width, draw, KEPT)


def of_dates(path: Path, draw: torch.Generator) -> dict:
    """The same from a file of ``dates.py places``, which holds whole maps."""
    part = torch.load(path, weights_only=True, mmap=True)
    step, out = part["step"], {}
    cell = STEP / step
    edge = (part["sky"].shape[-1] - step) // 2
    inner = slice(edge, edge + step)
    for k, band in enumerate(part["bands"]):
        width = EUCLID[band] / cell
        o = torch.arange(-math.ceil(1.5 * width), math.ceil(1.5 * width) + 1)
        kernel = torch.exp(-2 * math.pi * (o[:, None] ** 2 + o**2) / width**2)
        by = explain(part["sky"][k].clone(), kernel / kernel.sum()) * cell**2
        error = part["noise"][k].float() * part["usual noise"][k]
        info = torch.where(torch.isfinite(error) & (error > 0), error, math.inf) ** -2
        flux = torch.nan_to_num(part["change"][k].float()) * error.nan_to_num(0, 0, 0)
        found = sample(flux, info, by[:, inner, inner], width, draw, KEPT // 4)
        out[band] = [{"width": EUCLID[band], "sample": found}]
    return {"about": part["about"], "names": NAMES, "filters": out}


def one_place(
    paths: Sequence[Path], prior: Learned, scratch: Path, device: str
) -> dict:
    opened = [open_field(p, scratch, device) for p in paths]
    about, field = opened[0]
    fields = [f for _, f in opened]
    dates = {
        b: [k for k, f in enumerate(fields) if b in f for _ in f[b].exposures]
        for b in field
    }
    field = {
        b: Filter(
            [e for f in fields if b in f for e in f[b].exposures], [], 0.0, 0.0, f.fwhm
        )
        for b, f in field.items()
    }
    apart = {b: groups(f.exposures, dates[b]) for b, f in field.items()}
    names, out = [b for b, g in apart.items() if len(g) > 1], {}
    if not names:
        return {"about": about, "names": NAMES, "filters": out}
    cell, draw = min(field[b].fwhm for b in names) / SHARP, torch.Generator()
    target = square(about, cell, min(CELLS * cell, about["size"]), (0.0, 0.0))
    for k in range(0, len(names), MOST):
        part = {b: field[b].exposures for b in names[k : k + MOST]}
        (sky,) = passes([e for es in part.values() for e in es], target, prior, 1)
        part = {b: [fitted(g, sky) for g in apart[b][:PAIRS]] for b in part}
        every = [e for gs in part.values() for g in gs for e in g]
        sky = infer(gather(every, target, sky=sky), prior)
        for b, gs in part.items():
            own = only(sky, b)
            records = [gather(g, target, sky=own) for g in gs]
            by = explain(own.mean[0, 0], own.kernel[0, 0])
            out[b] = [
                {
                    "exposures": (len(gs[i]), len(gs[j])),
                    "angles": (angle(gs[i][0]), angle(gs[j][0])),
                    "times": (gs[i][0].time_mjd, gs[j][0].time_mjd),
                    "width": cell * float((own.kernel[0, 0] ** 2).sum()) ** -0.5,
                    "fwhm": field[b].fwhm,
                    "sample": of_change(records[i].change(records[j], own), by, draw),
                }
                for i, j in itertools.combinations(range(len(records)), 2)
            ]
    return {"about": about, "names": NAMES, "filters": out}


def student(squares: Tensor, parts: Tensor, turns: int = 60) -> tuple[Tensor, float]:
    """The weights ``(K,)`` with which ``parts`` ``(K, N)`` add up to the variance of values with these squares, and the
    loss per value. A Student law with four degrees of freedom lets the few places that really changed count little."""
    weights = torch.full((len(parts),), 1e-4, dtype=parts.dtype)
    weights[0] = 1.0
    for _ in range(turns):
        v = weights @ parts
        by_place = 5 * squares / (4 + squares / v) / v**2
        weights = weights * ((parts @ by_place) / (parts @ (1 / v))).sqrt()
    v = weights @ parts
    return weights, float((v.log() / 2 + 2.5 * torch.log1p(squares / v / 4)).mean())


def share(difference: Tensor, moved: Tensor, noise: float) -> float | None:
    """What one date gets wrong of the light that a wrong blur moves: with it ``WITHIN`` of the differences beside
    bright light are smaller than their standard error. The few places that really changed count for nothing."""
    at = moved > BRIGHT
    if at.sum() < 100:
        return None
    size, moved = difference[at].abs(), moved[at]
    low, high = 0.0, 1.0
    for _ in range(40):
        middle = (low + high) / 2
        error = (noise**2 + 2 * (middle * moved) ** 2).sqrt()
        if (size / error).quantile(WITHIN) > 1:
            low = middle
        else:
            high = middle
    return high


def without_gain(sample: Tensor) -> Tensor:
    """A sample less what goes with the light itself. This is a gain, which ``calibrate`` finds."""
    difference, light = sample[:2]
    on = light > CLASSES[2]
    share = light[on] / (1 + (0.02 * light[on]) ** 2)
    if on.sum() < 8:
        return sample
    gain = (share * difference[on]).sum() / (share * light[on]).sum()
    return torch.cat([(difference - gain * light)[None], sample[1:]])


def blur_of(band: str) -> str:
    """The camera whose tables tell the blur of a filter."""
    name = telescope(band)
    if name == "JWST":
        own = nircam.BLURS["long" if is_long(band) else "short"].split()
        return name if band in own else "JWST, between two tables"
    if name == "Euclid":
        return "Euclid VIS" if camera(band) == "Euclid VIS" else "Euclid NISP"
    return f"Hubble {camera(band)}" if name == "Hubble" else name


def classes(light: Tensor, moved: Tensor) -> dict[str, Tensor]:
    """Places by how much a wrong blur can move there, all in units of the noise."""
    lows = [t for t in CLASSES if t >= 30 and math.isfinite(t)]
    out = {"blank": moved < 10, "beside a source": (light < moved / 10) & (moved > 30)}
    for low, high in itertools.pairwise([*lows, math.inf]):
        out[f"{low:g} to {high:g}"] = (moved > low) & (moved <= high)
    return out


def held(difference: Tensor) -> dict:
    """The scatter by its middle 68%, and how many are above five times the noise."""
    size = difference.abs()
    return {
        "scatter": float(size.quantile(WITHIN)),
        "above five": int((size > 5).sum()),
    }


def fit(out: Path, folders: Sequence[Path]) -> None:
    samples: dict[str, list[Tensor]] = defaultdict(list)
    places: dict[str, set[str]] = defaultdict(set)
    for path in sorted(p for f in folders for p in f.glob("*.pt")):
        found = torch.load(path, weights_only=True)
        for band, pairs in found["filters"].items():
            for sample in (p["sample"].double() for p in pairs):
                sample = sample[:, torch.isfinite(sample).all(0)]
                if sample.shape[1]:
                    samples[blur_of(band)].append(without_gain(sample))
                    places[blur_of(band)].add(path.stem)
    told = {}
    for name, parts in sorted(samples.items()):
        every = torch.cat(parts, 1)
        every = every[:, :: math.ceil(every.shape[1] / MANY)]
        z, one = every[0], torch.ones_like(every[0])
        fits = {
            n: student(z**2, torch.stack([one, x**2]))
            for n, x in zip(NAMES[1:], every[1:], strict=True)
        }
        moved = every[NAMES.index("record")]
        noise = float(z[moved < BLANK].abs().quantile(WITHIN))
        wrong = share(z, moved, noise)
        error = (1 + 2 * ((wrong or 0.0) * moved) ** 2).sqrt()
        best = min(loss for _, loss in fits.values())
        told[name] = {
            "pairs of dates": len(parts),
            "places": len(places[name]),
            "share that one date gets wrong": wrong,
            "noise over stated": noise,
            "loss above the best": {n: loss - best for n, (_, loss) in fits.items()},
            "classes": {
                n: {
                    "count": int(at.sum()),
                    "as stated": held(z[at]),
                    "with this error": held((z / error)[at]),
                }
                for n, at in classes(every[1], moved).items()
                if at.sum() > 100
            },
        }
        print(name, len(parts), "pairs", wrong and f"{wrong:.4f}", flush=True)
    out.write_text(json.dumps(told, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    todo = p.add_subparsers(dest="what", required=True)
    q = todo.add_parser("fit")
    q.add_argument("out", type=Path)
    q.add_argument("folders", type=Path, nargs="+")
    q = todo.add_parser("sample")
    for name in ("fields", "rule", "sure", "out", "scratch"):
        q.add_argument(name, type=Path)
    q.add_argument("--names", default="", help="these fields, not all of the training")
    q.add_argument("--member", type=int, default=0, help="which share of the fields")
    q.add_argument("--of", type=int, default=1, help="number of shares")
    q.add_argument("--dates", action="store_true")
    q.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.what == "fit":
        fit(a.out, a.folders)
        return
    for folder in (a.scratch, a.out):
        folder.mkdir(parents=True, exist_ok=True)
    prior = Learned(rule=load(a.rule, a.device), sure=load_sure(a.sure, a.device))
    chosen = list(filter(None, a.names.split(",")))
    if a.dates:
        chosen = sorted(p.stem for p in a.fields.glob("*.pt"))
    for name in (chosen or some(a.fields, set()))[a.member :: a.of]:
        start, out = time.time(), a.out / f"{name}.pt"
        if out.exists():
            continue
        paths = [a.fields / f"{n}.pt" for n in name.split("+")]
        if a.dates:
            found = of_dates(paths[0], torch.Generator().manual_seed(0))
        else:
            found = one_place(paths, prior, a.scratch, a.device)
        torch.save(found, out)
        told = " ".join(f"{b} {len(pairs)}" for b, pairs in found["filters"].items())
        print(name, told, round(time.time() - start), "s", flush=True)


if __name__ == "__main__":
    main()
