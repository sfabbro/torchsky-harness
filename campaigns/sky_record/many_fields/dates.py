"""A patch of sky on two dates: one deep sky of both, which sources of the first date the second one confirms, and what
changed between them.

The fields of both dates come from ``patch.py fields`` with the same place and number, and ``patch.py skies`` has made the
final skies of the first date alone. Every field is judged in its middle, which no neighbour shares.

usage: dates.py places OLD.json NEW.json OLD_DIR NEW_DIR SKIES_DIR RULE.pt SURE.pt OUT_DIR SCRATCH_DIR [--wait 30]
           writes the sky of both dates, in the form that ``patch.py join`` reads, and tables; several can share the work
       dates.py report OUT_DIR OUT.json
           all tables together: how many sources are real, whether the errors of their fluxes hold, and the changes
       dates.py curves OLD.json NEW.json OLD_DIR NEW_DIR RULE.pt SURE.pt CHANGES.json OUT_DIR SCRATCH_DIR
           the fluxes of the clear changes on every visit; several can share the work
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from networks import fitted, load, load_sure, passes
from patch import STEP, WINDOW, cells_per_step, kept, window
from score import coadd, only, open_field
from torch import Tensor
from torch.nn import functional as F
from torchsky.experimental.learned import Learned
from torchsky.experimental.record import (
    Exposure,
    Record,
    Sky,
    _Blur,
    _curvature,
    _curve,
    _knots,
    _misplaced,
    _sample,
    gather,
    infer,
)

# the light of a usual faint galaxy, which weighs the filters when all of them look for a source together
COLOUR = {"Euclid VIS": 0.4, "Euclid Y": 0.8, "Euclid J": 0.9, "Euclid H": 1.0}
# side, in arcsec, of the square that holds as much noise as a point source
WIDTH = {"Euclid VIS": 0.32, "Euclid Y": 0.585, "Euclid J": 0.656, "Euclid H": 0.742}
LEAST = 1e-6  # of the largest weight, below which a cell holds nothing but rounding
NEAR = 1.0  # arcsec; the brightest peak within it stands for all
FOUND = 4.0  # standard deviations of a source that goes into the table
CHANGED = 5.0  # and of a change
AGREE = 3.0  # standard deviations that each half of the exposures must show of it
BLANK, BRIGHT = (
    0.3,
    100,
)  # light that a blur may move over the noise, below and above which one of them says it all
SOME = 20_000  # cells of a field that tell each of them
CHANCE = 1000  # places at random per field, which tell how often noise is confirmed
HALVES = "first", "second"
STAMP = 24  # cells on each side of a change that are kept to look at
# What is left of a bright star has both signs, and comes in crowds. A change is clear if the visible camera shows it with
# this signal-to-noise ratio, nothing else in a disc around it reaches half of that, and few others are near.
CLEARLY, DISC, FEW, AROUND = (
    7.0,
    22,
    8,
    15.0,
)  # the disc in cells, the last one in arcsec
ALONE = 1.0  # arcsec around a clear change where no other source is measured beside it
CLEAR = 10.0  # standard deviations that a source shows on the second date, for a test of the errors of its flux
# Every source is measured as a point on each date, and then what it has there beyond the common sky. A flux and its error
# follow each other.
FLUXES = "point before", "point after", "before", "after"
SNR = 1, 3, 10, 30, 100, 300, 1e9  # borders of the classes of that test


def filtered(record: Record) -> tuple[Tensor, Tensor]:
    """The matched filter for a point source on every cell, ``(B, H, W)`` each: the flux there is the first over the second,
    and its signal-to-noise ratio the first over the root of the second. The median flux of each filter is taken out, since
    every date has a background of its own."""
    r = record._lit(None)
    signal = _Blur(r.kernel, r.target.shape).back(r.data)
    norm = _curvature(_curve(r.weight, r.kernel), r.kernel)
    level = [
        (s[w > LEAST * w.max()] / w[w > LEAST * w.max()]).median()
        for s, w in zip(signal, norm, strict=True)
    ]
    return signal - torch.stack(level)[:, None, None] * norm, norm


def between(
    new: tuple[Tensor, Tensor], old: tuple[Tensor, Tensor]
) -> tuple[Tensor, Tensor]:
    """The matched filter for the difference of two fluxes, in the same form."""
    (s, w), (t, v) = new, old
    both = (w + v).clamp(min=1e-30)
    return (s * v - t * w) / both, w * v / both


def ratio(maps: tuple[Tensor, Tensor]) -> Tensor:
    signal, norm = maps
    there = norm > LEAST * norm.amax((-1, -2), keepdim=True)
    return torch.where(there, signal / norm.where(there, 1.0).sqrt(), 0.0)


def together(maps: tuple[Tensor, Tensor], bands: Sequence[str]) -> Tensor:
    """The signal-to-noise ratio of a source with the usual colour, from all filters."""
    signal, norm = maps
    c = signal.new_tensor([COLOUR[b] for b in bands])[:, None, None]
    return (c * signal).sum(0) / (c**2 * norm).sum(0).clamp(min=1e-30).sqrt()


def peaks(m: Tensor, least: float, cell: float) -> tuple[Tensor, Tensor]:
    """Row and column of the peaks above ``least``, the brightest first, without those near a brighter one."""
    top = m == F.max_pool2d(m[None, None], 5, 1, 2)[0, 0]
    y, x = (top & (m > least)).nonzero().T
    order = m[y, x].argsort(descending=True)
    y, x = y[order].tolist(), x[order].tolist()
    r = int(NEAR / cell)
    o = torch.arange(-r, r + 1)
    disk = o[:, None] ** 2 + o**2 <= r**2
    taken = torch.zeros(m.shape[0] + 2 * r, m.shape[1] + 2 * r, dtype=torch.bool)
    keep = []
    for k, (i, j) in enumerate(zip(y, x, strict=True)):
        if not taken[i + r, j + r]:
            keep.append(k)
            taken[i : i + 2 * r + 1, j : j + 2 * r + 1] |= disk
    return torch.tensor(y)[keep], torch.tensor(x)[keep]


def dither(file: str) -> int:
    """Which of the four exposures of its visit one is, by its name."""
    found = re.search(r"DET-\d+-(\d+)-|_[YJH]-\d+-(\d+)_", file)
    if not found:
        raise ValueError(f"{file} does not tell its place in a visit")
    return int(found[1] or found[2])


def halves(path: Path, field: dict) -> dict[str, list[list[Exposure]]]:
    """The exposures of each filter in two halves that share none, each with two of the four exposures of every visit."""
    report = json.loads(path.with_suffix(".json").read_text())["report"]
    out = {}
    for band, f in field.items():
        side = [dither(name) % 2 for name in report[band]["files"]]
        if len(side) != len(f.exposures):
            raise ValueError(f"{path.name} does not hold the files of {band}")
        out[band] = [
            [e for e, s in zip(f.exposures, side, strict=True) if s == k]
            for k in (0, 1)
        ]
    return out


def every(dates: list[dict[str, list[list[Exposure]]]]) -> list[Exposure]:
    return [e for date in dates for hs in date.values() for h in hs for e in h]


def compare(
    halves: list[list[list[Exposure]]],
    sky: Sky,
    at: tuple[Tensor, Tensor] | None = None,
) -> tuple[dict[str, Tensor], tuple[Tensor, Tensor], Tensor]:
    """What one filter shows of a sky that fits both dates: the matched filter of each date, of the change between them and
    of the change in each half of the exposures, ``(2, H, W)`` each, and the coadd of each date.

    Also the fluxes of sources ``at`` known places with their errors, ``(8, N)`` in the order of ``FLUXES``. If no places
    are given, those that the second date shows clearly are taken. The first date then has no part in the choice."""
    parts = [[gather(h, sky.target, sky=sky) for h in date] for date in halves]
    old, new = (a + b for a, b in parts)
    (band,), after = sky.bands, filtered(new)
    if at is None:
        found = new.detect(band, CLEAR / 2)
        at = found["ra_deg"], found["dec_deg"]
        x, y = (p.round().long() for p in sky.target.wcs.world_to_pixel(*at))
        # ``detect`` counts the background too, on which noise can look like a source
        clear = ratio(after)[0, y, x] > CLEAR
        at = at[0][clear], at[1][clear]
    fluxes = [r.measure(band, *at, sky=s) for s in (None, sky) for r in (old, new)]
    left = [[filtered(r.residual(sky)) for r in date] for date in parts]
    maps = {
        "change": between(*(filtered(r.residual(sky)) for r in (new, old))),
        "first half": between(left[1][0], left[0][0]),
        "second half": between(left[1][1], left[0][1]),
        "before": filtered(old),
        "after": after,
    }
    maps = {name: torch.cat(m) for name, m in maps.items()}
    maps |= {
        f"coadd {k}": coadd(r, WINDOW).mean[0, 0] for k, r in enumerate((old, new))
    }
    return maps, at, torch.stack([m for f in fluxes for m in (f.flux, f.error)]).cpu()


def one_place(
    old: Path, new: Path, alone: Path, prior: Learned, scratch: Path, device: str
) -> dict:
    (about, first), (_, second) = (open_field(p, scratch, device) for p in (old, new))
    bands = [b for b in first if b in second]
    step = cells_per_step(min(first[b].fwhm for b in bands))
    target, cell = window(about, step), STEP / step
    both = (old, first), (new, second)
    dates = [halves(p, {b: field[b] for b in bands}) for p, field in both]
    (sky,) = passes(every(dates), target, prior, 1)
    dates = [
        {b: [fitted(h, sky) for h in hs] for b, hs in date.items()} for date in dates
    ]
    sky = infer(gather(every(dates), target, sky=sky), prior)
    # one filter after the other, for the sake of memory
    found, fluxes, at = [], [], None
    for b in sky.bands:
        m, at, f = compare([d[b] for d in dates], only(sky, b), at)
        found.append(m)
        fluxes.append(f)
    maps = {name: torch.stack([f[name] for f in found]).cpu() for name in found[0]}
    del first, second, both, dates, found
    size = target.shape[0]
    inner = slice((size - step) // 2, (size + step) // 2)
    cells = torch.stack(target.wcs.world_to_pixel(*at)).cpu()
    mine = ((cells >= inner.start - 0.5) & (cells < inner.stop - 0.5)).all(0)

    def middle(m: Tensor) -> Tensor:
        return m[..., inner, inner]

    def pair(name: str) -> tuple[Tensor, Tensor]:
        signal, norm = middle(maps[name]).unbind(1)
        return signal, norm

    seen = [
        torch.cat([ratio(pair(name)), together(pair(name), sky.bands)[None]]).float()
        for name in ("before", "after")
    ]
    tables = {}

    def confirmed(name: str, m: Tensor, least: float) -> None:
        y, x = peaks(m, least, cell)
        tables[name] = torch.cat([m[y, x][None], seen[1][:, y, x]])

    for k, name in enumerate([*sky.bands, "all"]):
        confirmed(f"matched filter, {name}", seen[0][k], FOUND)
    d = torch.load(alone, weights_only=True)
    if d["step"] != step or d["bands"] != list(sky.bands):
        raise ValueError(f"{alone} has other cells or filters")
    for k, name in enumerate(d["bands"]):
        light = d["sky"][k] - d["sky"][k].median()
        light = light / (d["error"][k].float() * d["unit"][k])
        confirmed(f"final sky, {name}", middle(light), 1.0)
    y, x = torch.randint(0, step, (2, CHANCE), generator=torch.Generator())
    tables["chance"] = torch.cat([seen[0][-1:, y, x], seen[1][:, y, x]])

    plain = maps["coadd 0"], maps["coadd 1"]
    out = kept(about, step, sky, plain[1])
    unit = out["unit"][:, None, None]
    images = [m / unit for m in plain] + [ratio(tuple(maps["change"].unbind(1)))]
    snr = {n: ratio(pair(n)) for n in ("change", "first half", "second half")}
    flux = {n: pair(n) for n in ("change", "before", "after")}
    error = {n: cell**2 * w.clamp(min=1e-30) ** -0.5 for n, (_, w) in flux.items()}
    flux = {n: cell**2 * s / w.clamp(min=1e-30) for n, (s, w) in flux.items()}
    r = int(NEAR / cell)
    light = torch.maximum(flux["before"], flux["after"])[None]
    flux["brightest"] = F.max_pool2d(light, 2 * r + 1, 1, r)[0]  # so near
    rows, stamps = [], []
    for k, band in enumerate(sky.bands):
        for sign in (1, -1):
            y, x = peaks(sign * snr["change"][k], CHANGED, cell)
            ra, dec = target.wcs.pixel_to_world(
                *((p + inner.start).double() for p in (x, y))
            )
            for n, (i, j) in enumerate(zip(y.tolist(), x.tolist(), strict=True)):
                row = {"band": band, "ra": float(ra[n]), "dec": float(dec[n])}
                row |= {f"{q} snr": m[:, i, j].tolist() for q, m in snr.items()}
                row |= {f"{q} flux": m[:, i, j].tolist() for q, m in flux.items()}
                row |= {f"{q} error": m[:, i, j].tolist() for q, m in error.items()}
                rows.append(row)
                near = [slice(c - STAMP, c + STAMP + 1) for c in (i, j)]
                near = [
                    slice(s.start + inner.start, s.stop + inner.start) for s in near
                ]
                stamps.append(torch.stack([m[:, *near] for m in images]).half())
    noise = error["change"].flatten(1)
    noise = noise / (usual := noise.median(1).values[:, None])
    return out | {
        "tables": tables,
        "sources": torch.stack(at)[:, mine],  # degrees
        "fluxes": torch.stack(fluxes)[..., mine].float(),  # (B, 8, N)
        # in the middle of the field: the signal-to-noise ratio of the change, and the error of its flux
        "change": snr["change"].half(),
        "noise": noise.view(snr["change"].shape).half(),
        "usual noise": usual[:, 0].float(),
        "changes": rows,
        # the coadds of both dates in units of the error of the sky, and the signal-to-noise ratio of the change
        "stamps": torch.stack(stamps) if stamps else torch.zeros(0),
    }


def places(a: argparse.Namespace) -> None:
    """Every place is taken once, so several sessions can share the work. It can begin before the fields and skies are
    there, and ends when none has come for some minutes."""
    prior = Learned(rule=load(a.rule, a.device), sure=load_sure(a.sure, a.device))
    lists = [json.loads(p.read_text()) for p in (a.old, a.new)]
    where = {f["target"]: f["name"] for f in lists[1]}
    left = [(f["name"], where[f["target"]]) for f in lists[0]]
    last = time.time()

    def files(pair: tuple[str, str]) -> list[Path]:
        old, new = pair
        out = [a.old_fields / f"{old}.pt", a.new_fields / f"{new}.pt"]
        return [*out, a.skies / f"{old}.pt"]

    while left and time.time() - last < 60 * a.wait:
        pair = next((p for p in left if all(q.exists() for q in files(p))), None)
        if pair is None:
            time.sleep(20)
            continue
        left.remove(pair)
        try:
            (a.out / f"{pair[0]}.taken").mkdir()
        except FileExistsError:
            continue  # another session has it
        start = time.time()
        found = one_place(*files(pair), prior, a.scratch, a.device)
        part = a.out / f"{pair[0]}.part"
        torch.save(found, part)
        part.rename(a.out / f"{pair[0]}.pt")
        last = time.time()
        print(pair[0], round(last - start), "s", flush=True)
    print("not there:", *(p for p, _ in left) if left else ["none"])


def real(value: np.ndarray, sure: np.ndarray, most: float) -> tuple[int, float]:
    """How many real sources there are above the lowest threshold with at most this share of others, and that threshold."""
    order = np.argsort(-value)
    value, sure = value[order], sure[order]
    wrong = np.cumsum(~sure) / np.arange(1, len(value) + 1)
    good = np.nonzero(wrong <= most)[0]
    if not len(good):
        return 0, math.inf
    return int(sure[: good[-1] + 1].sum()), float(value[good[-1]])


def around(sky: Tensor, width: float) -> Tensor:
    """The light around every cell of a sky ``(H, W)`` that a wrong blur may bring there, as torchsky states it for a blur
    with the equivalent ``width``, in cells: the flux of a point source that would lose as much at its own place."""
    o = torch.arange(-math.ceil(1.5 * width), math.ceil(1.5 * width) + 1)
    kernel = torch.exp(-2 * math.pi * (o[:, None] ** 2 + o**2) / width**2)
    return _misplaced(sky[None], (kernel / kernel.sum())[None])[0].sqrt()


def moved(part: dict, k: int) -> Tensor:
    """The flux of :func:`around` for filter ``k`` of a field, with its margins."""
    cell = STEP / part["step"]
    return cell**2 * around(part["sky"][k].clone(), WIDTH[part["bands"][k]] / cell)


def ratios(part: dict) -> Tensor:
    """The light that a wrong blur may move over the error of the change, in the middle of a field, ``(B, h, w)``."""
    step, edge = part["step"], (part["sky"].shape[-1] - part["step"]) // 2
    out = []
    for k in range(len(part["bands"])):
        noise = part["noise"][k].float() * part["usual noise"][k]
        out.append(moved(part, k)[edge : edge + step, edge : edge + step] / noise)
    return torch.stack(out)


def spread(values: Tensor) -> float:
    """The robust standard deviation of values around zero."""
    return 1.4826 * float(values.abs().median()) if len(values) else 0.0


def allowances(parts: Sequence[dict]) -> dict[str, tuple[float, float]]:
    """By how much the noise of the change is larger than stated, and which share of the flux of a point source the blurs
    of both dates get wrong, for every filter. Blank sky tells the one and bright light the other. Changes are too few to
    matter for either."""
    found = {}
    draw = torch.Generator().manual_seed(0)
    for part in parts:
        over = ratios(part)
        for k, band in enumerate(part["bands"]):
            change = part["change"][k].float()
            for name, on in ("blank", over[k] < BLANK), ("bright", over[k] > BRIGHT):
                snr, by = change[on], over[k][on]
                some = torch.randint(max(1, len(snr)), (SOME,), generator=draw)
                some = some[: len(snr)]
                found.setdefault((band, name), []).append(
                    torch.stack([snr[some], by[some]])
                )
    out = {}
    for band in parts[0]["bands"]:
        (blank, _), (snr, by) = (
            torch.cat(found[band, name], 1) for name in ("blank", "bright")
        )
        noise = spread(blank)
        share = spread(snr / by)
        rest = noise * float((1 / by).median()) if len(by) else 0.0
        out[band] = noise, max(0.0, share**2 - rest**2) ** 0.5
    return out


def credible(row: dict, k: int, noise: float, share: float) -> bool:
    """Whether a peak of the change in filter ``k`` is more than the noise and a wrong blur can make, and both halves of
    the exposures show it. ``noise`` and ``share`` are the allowances of this filter."""
    snr = row["change snr"][k]
    least = min(math.copysign(1, snr) * row[f"{h} half snr"][k] for h in HALVES)
    return least > AGREE and abs(snr) > CHANGED * math.hypot(noise, share * row["over"])


def objects(part: dict, allowed: dict[str, tuple[float, float]]) -> list[dict]:
    """One entry for every place of a field that changed, whatever the number of filters that show it, the clearest one
    first."""
    rows, bands, step = part["changes"], part["bands"], part["step"]
    if not rows:
        return []
    ra, dec = (torch.tensor([r[c] for r in rows]).double() for c in ("ra", "dec"))
    edge = (part["sky"].shape[-1] - step) // 2
    x, y = (
        (p.round().long() - edge).clamp(0, step - 1)
        for p in window(part["about"], step).wcs.world_to_pixel(ra, dec)
    )
    over, good = ratios(part), []
    for n, r in enumerate(rows):
        k = bands.index(r["band"])
        # the light may be brightest beside the peak
        near = [slice(max(0, int(c) - 2), int(c) + 3) for c in (y[n], x[n])]
        r = r | {"stamp": n, "over": float(over[k][*near].max())}
        if credible(r, k, *allowed[r["band"]]):
            good.append(r)
    out: list[dict] = []
    for r in sorted(good, key=lambda r: -max(map(abs, r["change snr"]))):
        for q in out:
            across = (r["ra"] - q["ra"]) * math.cos(math.radians(r["dec"]))
            if 3600 * math.hypot(across, r["dec"] - q["dec"]) < NEAR:
                q["filters"].append(r["band"])
                break
        else:
            out.append({k: v for k, v in r.items() if k != "band"})
            out[-1]["filters"] = [r["band"]]
    return out


def clear(changes: Sequence[dict], stamps: Sequence[Tensor]) -> list[bool]:
    """Which changes are no remainders of a bright star, of a cosmic ray or of the background."""
    ra, dec = (np.array([o[c] for o in changes]) for c in ("ra", "dec"))
    y, x = np.mgrid[-STAMP : STAMP + 1, -STAMP : STAMP + 1]
    disc, beside = np.hypot(x, y) < DISC, np.hypot(x, y) > 9
    out = []
    for o, stamp in zip(changes, stamps, strict=True):
        snr, halves = o["change snr"][0], [o[f"{h} half snr"][0] for h in HALVES]
        m = np.nan_to_num(stamp[2, 0].float().numpy()) * math.copysign(1, snr)
        other = max(-m[disc].min(), m[disc & beside].max())
        across = (ra - o["ra"]) * math.cos(math.radians(o["dec"]))
        near = int((3600 * np.hypot(across, dec - o["dec"]) < AROUND).sum()) - 1
        # a half without any value says nothing
        apart = abs(halves[0] - halves[1]) / 2**0.5 if all(halves) else 0.0
        good = abs(snr) >= CLEARLY and other < abs(snr) / 2 and near < FEW
        out.append(bool(good and apart < 4 + abs(snr) / 4))
    return out


def curves(a: argparse.Namespace) -> None:
    """What every clear change shows on every visit: its flux as a point, and what of it is not in the sky of all visits.

    With ``--others`` the sources that did not change are measured too, with negative numbers: they show whether the visits
    agree at all."""
    prior = Learned(rule=load(a.rule, a.device), sure=load_sure(a.sure, a.device))
    old, new = (json.loads(p.read_text()) for p in (a.old, a.new))
    where, target_of = (
        {f["target"]: f["name"] for f in new},
        {f["name"]: f["target"] for f in old},
    )
    changes = [
        o | {"number": n}
        for n, o in enumerate(json.loads(a.changes.read_text())["changes"])
        if o["clear"]
    ]
    a.out = a.out / a.part
    a.out.mkdir(parents=True, exist_ok=True)
    for name in sorted({o["place"] for o in changes}):
        if a.names and name not in a.names.split(","):
            continue
        try:
            (a.out / f"{name}.taken").mkdir()
        except FileExistsError:
            continue  # another session has it
        start = time.time()
        (about, first), (_, second) = (
            open_field(p, a.scratch, a.device)
            for p in (
                a.old_fields / f"{name}.pt",
                a.new_fields / f"{where[target_of[name]]}.pt",
            )
        )
        bands = [b for b in first if b in second]
        target = window(about, cells_per_step(min(first[b].fwhm for b in bands)))
        every_one = {b: [*first[b].exposures, *second[b].exposures] for b in bands}
        flat = [e for es in every_one.values() for e in es]
        (sky,) = passes(flat, target, prior, 1)
        every_one = {b: fitted(es, sky) for b, es in every_one.items()}
        sky = infer(
            gather([e for es in every_one.values() for e in es], target, sky=sky), prior
        )
        mine = [o for o in changes if o["place"] == name]
        at = torch.tensor([[o["ra"], o["dec"]] for o in mine], dtype=torch.float64).T
        if a.others:
            sharp = min(bands, key=lambda b: first[b].fwhm)
            found = gather(every_one[sharp], target).detect(sharp, a.others)
            more = torch.stack([found["ra_deg"], found["dec_deg"]]).to(at)
            scale = at.new_tensor([[math.cos(math.radians(float(at[1, 0])))], [1.0]])
            far = torch.cdist((more * scale).T, (at * scale).T).amin(1) > ALONE / 3600
            mine += [
                {"number": -1 - k, "ra": ra, "dec": dec}
                for k, (ra, dec) in enumerate(more[:, far].T.tolist())
            ]
            at = torch.cat([at, more[:, far]], 1)
        at = at.to(sky.mean.device)
        rows = []
        for b, es in every_one.items():
            one = only(sky, b)
            days = sorted({round(e.time_mjd, 6) for e in es})
            firsts = [d for d, c in zip(days, [-math.inf, *days]) if d - c > a.apart]
            for k, day in enumerate(firsts):
                until = firsts[k + 1] if k + 1 < len(firsts) else math.inf
                some = [e for e in es if day - 1e-3 <= e.time_mjd < until - 1e-3]
                r = gather(some, target, sky=one)
                for way, given in ("point", None), ("beyond", one):
                    f = r.measure(b, *at, sky=given)
                    rows += [
                        {
                            "number": o["number"],
                            "ra": o["ra"],
                            "dec": o["dec"],
                            "band": b,
                            "way": way,
                            "mjd": sum(e.time_mjd for e in some) / len(some),
                            "exposures": len(some),
                            "flux": float(f.flux[n]),
                            "error": float(f.error[n]),
                        }
                        for n, o in enumerate(mine)
                    ]
        part = a.out / f"{name}.part"
        part.write_text(json.dumps(rows, indent=1))
        part.rename(a.out / f"{name}.json")
        print(name, len(mine), "changes", round(time.time() - start), "s", flush=True)


def pulls(
    flux: np.ndarray, wrong: np.ndarray | float = 0.0
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The signal-to-noise ratio that the first date should have by the light on the second, and the difference between both
    dates over its stated error for both ways to measure it, from fluxes ``(8, N)`` as in ``FLUXES``. For the last way
    this error also holds ``wrong``, the error by the blurs of both dates."""
    ok = np.isfinite(flux).all(0)
    flux, wrong = flux[:, ok], np.broadcast_to(wrong, ok.shape)[ok]
    of = dict(zip(FLUXES, zip(flux[::2], flux[1::2], strict=True), strict=True))

    def apart(before: str, after: str, more: np.ndarray | float = 0.0) -> np.ndarray:
        (old, old_error), (new, new_error) = of[before], of[after]
        return (new - old) / np.sqrt(old_error**2 + new_error**2 + more**2)

    return of["point after"][0] / of["point before"][1], {
        "as points": apart("point before", "point after"),
        "beyond the common sky": apart("before", "after"),
        "with the error of the blur": apart("before", "after", wrong),
    }


def hold(snr: np.ndarray, pull: np.ndarray) -> dict[str, dict]:
    """Whether stated errors cover the differences, by the signal-to-noise ratio of the source."""
    out = {}
    for low, high in itertools.pairwise(SNR):
        p = pull[(snr >= low) & (snr < high)]
        if len(p) < 100:
            continue
        middle = float(np.median(p))
        out[f"{low:g} to {high:g}"] = {
            "sources": len(p),
            "median": round(middle, 3),
            "width": round(1.4826 * float(np.median(np.abs(p - middle))), 3),
            "within one": round(float((np.abs(p) < 1).mean()), 3),
            "within two": round(float((np.abs(p) < 2).mean()), 3),
            "beyond five": int((np.abs(p) > 5).sum()),
        }
    return out


def report(a: argparse.Namespace) -> None:
    parts = [
        torch.load(p, weights_only=True, mmap=True) for p in sorted(a.out.glob("*.pt"))
    ]
    out = {"places": len(parts), "sources": {}}
    for name in parts[0]["tables"]:
        t = torch.cat([p["tables"][name] for p in parts], 1).numpy()
        sure = (
            np.maximum(t[1], t[-1]) > FOUND
        )  # in the visible camera, or in all filters
        if name == "chance":
            out["chance"] = round(float(sure.mean()), 4)
            continue
        out["sources"][name] = {
            str(most): real(t[0], sure, most) for most in (0.02, 0.05, 0.1, 0.2)
        }
        print(name, out["sources"][name])
    out["allowances"] = allowed = allowances(parts)
    print("noise over stated, and share of the light that a wrong blur moves:", allowed)
    out["fluxes"] = {}
    for k, band in enumerate(parts[0]["bands"]):
        flux = torch.cat([p["fluxes"][k] for p in parts], 1).double().numpy()
        light = []
        for p in parts:
            at = window(p["about"], p["step"]).wcs.world_to_pixel(*p["sources"])
            light.append(_sample(_knots(moved(p, k)[None]), *at)[0])
        snr, ways = pulls(flux, allowed[band][1] * torch.cat(light).numpy())
        out["fluxes"][band] = {way: hold(snr, pull) for way, pull in ways.items()}
        for way, table in out["fluxes"][band].items():
            print(f"{band}, {way}", *table.items(), sep="\n  ")
    out["changes"], stamps = [], []
    for p in parts:
        for o in objects(p, allowed):
            stamps.append(p["stamps"][o.pop("stamp")].clone())
            out["changes"].append(o | {"place": p["about"]["name"]})
    for o, good in zip(out["changes"], clear(out["changes"], stamps), strict=True):
        o["clear"] = good
    every = sum(len(p["changes"]) for p in parts)
    print("chance", out["chance"], "peaks", every, "changes", len(out["changes"]))
    print(sum(o["clear"] for o in out["changes"]), "of them clear")
    a.file.write_text(json.dumps(out, indent=1))
    if stamps:  # in the same order, for a look at them
        torch.save(torch.stack(stamps), a.file.with_suffix(".pt"))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    what = p.add_subparsers(required=True)
    q = what.add_parser("places")
    q.set_defaults(run=places)
    for name in ("old", "new", "old_fields", "new_fields", "skies", "rule", "sure"):
        q.add_argument(name, type=Path)
    q.add_argument("out", type=Path)
    q.add_argument("scratch", type=Path)
    q.add_argument("--wait", type=float, default=30, help="minutes")
    q.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    q = what.add_parser("report")
    q.set_defaults(run=report)
    q.add_argument("out", type=Path)
    q.add_argument("file", type=Path)
    q = what.add_parser("curves")
    q.set_defaults(run=curves)
    for name in ("old", "new", "old_fields", "new_fields", "rule", "sure", "changes"):
        q.add_argument(name, type=Path)
    q.add_argument("out", type=Path)
    q.add_argument("scratch", type=Path)
    q.add_argument("--apart", type=float, default=0.1, help="days between two visits")
    q.add_argument("--part", default="", help="a folder of OUT for the results")
    q.add_argument(
        "--others",
        type=float,
        default=0.0,
        metavar="SNR",
        help="all other sources above it too",
    )
    q.add_argument(
        "--names", default="", help="places, separated by commas, if not all"
    )
    q.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if "scratch" in a:
        for folder in (a.out, a.scratch):
            folder.mkdir(parents=True, exist_ok=True)
    a.run(a)


if __name__ == "__main__":
    main()
