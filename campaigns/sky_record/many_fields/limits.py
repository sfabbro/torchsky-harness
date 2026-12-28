"""What limits the final sky: the noise, the method, or what the model of the exposures leaves out?

One square of a field is scored as in `score.py`, by what the given exposures show, and three numbers are held against
each other for every filter and brightness:

- the squared error of the final sky from the real exposures;
- the same from invented ones. The final sky of all exposures becomes the truth, and each exposure is replaced by what
  this sky predicts for it plus the noise that it states. Blur, pointing, gain and the law of the noise are then perfect,
  so what remains is the noise and the method;
- the least error that a fit of a single point can have, with nothing free but its flux and its place (the Cramér-Rao
  bound). It is told that there is one point and nothing else, which no sky without a catalogue can know. The mean is
  over points with as many of them in every magnitude.

usage: limits.py FIELD.pt RULE.pt SURE.pt OUT.json SCRATCH_DIR --bands F200W F444W [--given 1 3] [--square 0] [--size 12]
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import summary
import torch
from networks import load, load_sure
from prepare import empty
from score import (
    SHARP,
    Check,
    Filter,
    covering,
    every,
    grids,
    only,
    open_field,
    shown,
    split,
    square,
)
from torchsky.experimental.learned import Learned
from torchsky.experimental.record import (
    Exposure,
    Sky,
    Target,
    _cells,
    _kernel,
    gather,
    infer,
    predict,
)

MARGIN = 6.0  # arcsec by which the square of the invented truth is wider
EDGES = torch.tensor([1.0, 3.0, 10.0, 50.0, 200.0], dtype=torch.float64)


def final(exposures: list[Exposure], target: Target, prior: Learned) -> Sky:
    """The line of the library, twice."""
    sky = infer(gather(exposures, target), prior)
    return infer(gather(exposures, target, sky=sky), prior)


def invented(
    field: dict[str, Filter],
    order: dict[str, list[int]],
    wide: Target,
    prior: Learned,
    seed: int = 5,
) -> dict[str, Filter]:
    """The field with the exposures of ``order`` made anew from the final sky of all of them."""
    chance, new = torch.Generator().manual_seed(seed), {}
    used = {b: [field[b].exposures[k] for k in ks] for b, ks in order.items()}
    truth = final(every(order, used), wide, prior)
    truth = replace(truth, mean=truth.mean.double())
    for b, ks in order.items():
        exposures = list(field[b].exposures)
        for k in ks:
            e = exposures[k]
            clean = predict(truth, e)
            keep = e.keep & torch.isfinite(clean)
            clean = torch.where(keep, clean, torch.zeros_like(clean))
            noise = e.variance + torch.as_tensor(e.photon) * clean.clamp(min=0)
            noise = torch.where(keep, noise, torch.zeros_like(noise)).sqrt()
            data = clean + noise * torch.randn(clean.shape, generator=chance).to(clean)
            exposures[k] = replace(e, data=data.to(e.data), mask=keep)
        new[b] = replace(field[b], exposures=exposures)
    return new


def point(f: Filter, e: Exposure, given: int, about: dict) -> list[float]:
    """The mean squared error by class of the best unbiased fit of one point."""
    fine = square(about, f.fwhm / 8, 3.0, (0.0, 0.0))
    kernel = _kernel(e, fine)[0].double()
    unit, height = f.one / given**0.5, kernel.max()
    x, y = (torch.gradient(kernel, dim=d)[0] for d in (1, 0))
    blank = e.variance[e.keep].double().median()
    photon = torch.as_tensor(e.photon).double().median()
    pixels = torch.linalg.inv(_cells(e, fine)).det().abs()  # in a cell
    total, count = (torch.zeros(6, dtype=torch.float64) for _ in range(2))
    for peak in torch.logspace(1, 3.3, 60, dtype=torch.float64) * unit:
        light = kernel / height * peak
        slopes = torch.stack([m / height * peak for m in (kernel, x, y)]).flatten(1)
        weight = given * pixels / (blank + photon * light).flatten()
        spread = torch.linalg.inv(slopes @ (slopes * weight).T)
        error = ((spread @ slopes) * slopes).sum(0) / unit**2
        kind = torch.bucketize(light.flatten() / unit, EDGES)
        total.index_add_(0, kind, error)
        count.index_add_(0, kind, torch.ones_like(error))
    return (total / count).tolist()


def scored(
    field: dict[str, Filter],
    made: dict[str, list[int]],
    halves: dict[str, tuple[list[int], list[int]]],
    target: Target,
    prior: Learned,
) -> dict[str, list[float]]:
    """The squared error of the final sky by class, for every filter."""
    some = {b: [field[b].exposures[k] for k in ks] for b, ks in made.items()}
    blur = {b: [empty(e) for e in field[b].exposures] for b in made}
    checks = {
        b: Check(field[b], halves[b], target, field[b].one / len(ks) ** 0.5)
        for b, ks in made.items()
        if all(halves[b])
    }
    for cells, bands in grids(target, field):
        sky = shown(gather(every(bands, some, blur), cells), field)
        for b in [b for b in bands if b in checks]:
            checks[b].show(only(sky, b))
    sky, out = final(every(made, some, blur), target, prior), {}
    for b, check in checks.items():
        row = check(only(sky, b))
        pixels, error = (row[k + summary.SHOWN] for k in ("pixels", "error2"))
        out[b] = [
            e / n if n >= summary.LEAST else math.nan
            for e, n in zip(error, pixels, strict=True)
        ]
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("field", "rule", "sure", "out", "scratch"):
        p.add_argument(name, type=Path)
    p.add_argument("--bands", nargs="+", required=True)
    p.add_argument("--given", type=int, nargs="+", default=[1, 3])
    p.add_argument("--square", type=int, default=0, help="which of the four")
    p.add_argument("--size", type=float, default=12.0, help="its side, arcsec")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    prior = Learned(rule=load(a.rule, a.device), sure=load_sure(a.sure, a.device))
    about, field = open_field(a.field, a.scratch, a.device)
    field = {b: field[b] for b in a.bands}
    cell, step = min(f.fwhm for f in field.values()) / SHARP, a.size * 0.75
    middle = step * (a.square % 2 * 2 - 1), step * (a.square // 2 % 2 * 2 - 1)
    target = square(about, cell, a.size, middle)
    there = {b: covering(f, target) for b, f in field.items()}
    made_up = invented(
        field, there, square(about, cell, a.size + MARGIN, middle), prior
    )
    rows = []
    print("squared error by class:", ", ".join(summary.CLASSES))
    for given in a.given:
        count = dict.fromkeys(field, given)
        made, halves = split(there, count, field, target, a.square)
        real = scored(field, made, halves, target, prior)
        perfect = scored(made_up, made, halves, target, prior)
        for b in real:
            f = field[b]
            e = f.exposures[made[b][0]]
            found = {
                "real exposures": real[b],
                "invented exposures": perfect[b],
                "fit of one point": point(f, e, given, about),
            }
            rows.append({"field": a.field.stem, "band": b, "given": given} | found)
            for name, values in found.items():
                print(b, given, name.ljust(18), *(f"{v:8.3g}" for v in values))
        a.out.write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
