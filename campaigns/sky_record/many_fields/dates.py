"""A patch of sky on two dates: one deep sky of both, which sources of the first date the second one confirms, and what
changed between them.

The fields of both dates come from ``patch.py fields`` with the same place and number, and ``patch.py skies`` has made the
final skies of the first date alone. Every field is judged in its middle, which no neighbour shares.

usage: dates.py places OLD.json NEW.json OLD_DIR NEW_DIR SKIES_DIR RULE.pt SURE.pt OUT_DIR SCRATCH_DIR [--wait 30]
           writes the sky of both dates, in the form that ``patch.py join`` reads, and tables; several can share the work
       dates.py report OUT_DIR OUT.json
           all tables together: how many sources are real, whether the errors of their fluxes hold, and the changes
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
from networks import load, load_sure, passes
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
    gather,
)

# the light of a usual faint galaxy, which weighs the filters when all of them look for a source together
COLOUR = {"Euclid VIS": 0.4, "Euclid Y": 0.8, "Euclid J": 0.9, "Euclid H": 1.0}
LEAST = 1e-6  # of the largest weight, below which a cell holds nothing but rounding
NEAR = 1.0  # arcsec; the brightest peak within it stands for all
FOUND = 4.0  # standard deviations of a source that goes into the table
CHANGED = 5.0  # and of a change
AGREE = 3.0  # standard deviations that each half of the exposures must show of it
SHARE = 0.1  # of the brightest light so near, below which differences of blur and pointing can look like a change
CHANCE = 1000  # places at random per field, which tell how often noise is confirmed
STAMP = 24  # cells on each side of a change that are kept to look at
CLEAR = 10.0  # standard deviations that a source shows on the second date, for a test of the errors of its flux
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


def compare(
    halves: list[list[list[Exposure]]],
    sky: Sky,
    at: tuple[Tensor, Tensor] | None = None,
) -> tuple[dict[str, Tensor], tuple[Tensor, Tensor], Tensor]:
    """What one filter shows of a sky that fits both dates: the matched filter of each date, of the change between them and
    of the change in each half of the exposures, ``(2, H, W)`` each, and the coadd of each date.

    Also the fluxes of sources ``at`` known places with their errors, on the first date and on the second, ``(4, N)``. If
    no places are given, those that the second date shows clearly are taken. The first date then has no part in the choice."""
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
    fluxes = [r.measure(band, *at) for r in (old, new)]
    left = [[filtered(r.residual(sky)) for r in date] for date in parts]
    maps = {
        "change": filtered(new.change(old, sky)),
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
    dates = [halves(p, f) for p, f in ((old, first), (new, second))]
    exposures = [e for b in bands for d in dates for h in d[b] for e in h]
    (*_, sky) = passes(exposures, target, prior)
    # one filter after the other, for the sake of memory
    found, fluxes, at = [], [], None
    for b in sky.bands:
        m, at, f = compare([d[b] for d in dates], only(sky, b), at)
        found.append(m)
        fluxes.append(f)
    maps = {name: torch.stack([f[name] for f in found]).cpu() for name in found[0]}
    del exposures, first, second, dates, found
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
    flux = {n: cell**2 * s / w.clamp(min=1e-30) for n, (s, w) in flux.items()}
    r = int(NEAR / cell)
    light = torch.maximum(flux["before"], flux["after"])[None]
    flux["brightest"] = F.max_pool2d(light, 2 * r + 1, 1, r)[0]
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
                rows.append(row)
                near = [slice(c - STAMP, c + STAMP + 1) for c in (i, j)]
                near = [
                    slice(s.start + inner.start, s.stop + inner.start) for s in near
                ]
                stamps.append(torch.stack([m[:, *near] for m in images]).half())
    return out | {
        "tables": tables,
        # (B, 4, N): flux and error on the first date, and the same on the second
        "fluxes": torch.stack(fluxes)[..., mine].float(),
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


def credible(row: dict, k: int) -> bool:
    """Whether both halves of the exposures show a change in filter ``k``, which a different blur cannot explain."""
    sign = 1 if row["change snr"][k] > 0 else -1
    least = min(sign * row[f"{h} half snr"][k] for h in ("first", "second"))
    return (
        least > AGREE and abs(row["change flux"][k]) > SHARE * row["brightest flux"][k]
    )


def objects(rows: list[dict], bands: Sequence[str]) -> list[dict]:
    """One entry for every place that changed, whatever the number of filters that show it, the clearest one first."""
    good = [
        r | {"stamp": n}
        for n, r in enumerate(rows)
        if credible(r, bands.index(r["band"]))
    ]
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


def hold(flux: np.ndarray) -> dict[str, dict]:
    """Whether the stated errors cover the difference between the fluxes ``(4, N)`` of two dates, by the signal-to-noise
    ratio that the first date should have by the light on the second."""
    old, old_error, new, new_error = flux[:, np.isfinite(flux).all(0)]
    pull = (new - old) / np.hypot(old_error, new_error)
    snr, out = new / old_error, {}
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
    out["fluxes"] = {}
    for k, band in enumerate(parts[0]["bands"]):
        out["fluxes"][band] = hold(
            torch.cat([p["fluxes"][k] for p in parts], 1).double().numpy()
        )
        print(band, *out["fluxes"][band].items(), sep="\n  ")
    out["changes"], stamps = [], []
    for p in parts:
        for o in objects(p["changes"], p["bands"]):
            stamps.append(p["stamps"][o.pop("stamp")].clone())
            out["changes"].append(o | {"place": p["about"]["name"]})
    every = sum(len(p["changes"]) for p in parts)
    print("chance", out["chance"], "peaks", every, "changes", len(out["changes"]))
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
    a = p.parse_args()
    if "scratch" in a:
        for folder in (a.out, a.scratch):
            folder.mkdir(parents=True, exist_ok=True)
    a.run(a)


if __name__ == "__main__":
    main()
