"""Is the list of a survey right? Its sources against each other, against the stars of Gaia, and against a deeper list.

usage: checks.py SOURCES.fits OUT.json --gaia GAIA.csv [--jades CATALOGUE.fits]

The list is that of ``survey.py report`` with ``--gaia``. What lies within the reach of a bright star does not count. The deeper
list is the catalogue of the field GOODS-South by JADES, of which the tables ``SIZE`` and ``CIRC`` are read:
https://archive.stsci.edu/hlsp/jades.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections.abc import Callable
from pathlib import Path

import torch
import torchfits
from torch import Tensor
from torchsky.catalogs import crossmatch_sky

from motions import NANOJANSKY, gaia_shifts, plain

BANDS = "VIS", "Y", "J", "H"
FALSE = 10.0  # standard deviations of the light of a point that has to be in the final sky too
BESIDE = 2.5  # arcsec to which the wings of a source ten times as bright leave light below zero
SAME = 0.25  # arcsec between two sources that are one
AWAY = 4.0  # arcsec by which one list is moved to see what chance makes
NOISE = (5, 6, 7, 10, 30, math.inf)  # of signal to noise
EXPECTED = (1, 3, 5, 10, 30, 100, math.inf)
GOOD = (
    (18.2, 20.3),
    (0.5, 3.2),
)  # magnitudes and colours of stars that do not saturate, and are not rare
# The filters of JADES whose light together is nearest to that of each filter of Euclid.
MIXES = {
    "VIS": ("F606W", "F775W", "F814W", "F850LP"),
    "Y": ("F850LP", "F090W", "F115W"),
    "J": ("F115W", "F150W"),
    "H": ("F150W", "F200W"),
}
JADES = 0.03  # arcsec, the pixels in which its boxes are given, with north up


def fitted(rows: Tensor, values: Tensor) -> tuple[Tensor, Tensor, float]:
    """The straight line through some values, what it leaves of them, and the usual size of that. The law of what is left has
    wide tails, so a few odd values do not count."""
    weight = torch.ones_like(values)
    for _ in range(50):
        line = torch.linalg.lstsq(rows * weight[:, None], values * weight).solution
        left = values - rows @ line
        size = float(1.4826 * (left - left.median()).abs().median())
        weight = (1 + (left / (2 * size)) ** 2) ** -0.5
    return line, left, size


def classes(edges: tuple) -> list[tuple[str, float, float]]:
    return [
        (f"{i:g} to {j:g}" if math.isfinite(j) else f"above {i:g}", i, j)
        for i, j in itertools.pairwise(edges)
    ]


# ------------------------------------------------------------------ the list alone, and with Gaia
def false_light(s: dict[str, Tensor], band: str, clear: Tensor) -> dict[str, int]:
    """Points of light in the exposures that the final sky does not have, and points far below zero."""
    point, unsure, wide, more = (
        s[f"{band}_{k}"].double()
        for k in ("POINT", "POINT_ERROR", "APERTURE", "APERTURE_ERROR")
    )
    snr, apart = point / unsure, (point - wide) / torch.hypot(unsure, more)
    lacks, below = (apart > FALSE / 2) & (wide < 0.6 * point), snr < -FALSE
    at = {k: s[k.upper()][below] for k in ("ra", "dec")}
    pair = crossmatch_sky(
        *at.values(), s["RA"], s["DEC"], radius_arcsec=BESIDE, find="all"
    )
    beside = torch.zeros(len(at["ra"]), dtype=torch.float64).scatter_reduce(
        0, pair.left_index, point[pair.right_index].nan_to_num(0.0), "amax"
    )
    dark = beside < 10 * point[below].abs()
    return {
        "sources above a signal to noise of 10": int((clear & (snr > FALSE)).sum()),
        "that the sky does not have": int((clear & (snr > FALSE) & lacks).sum()),
        "below zero by ten errors": int((clear & below).sum()),
        "and not beside a much brighter source": int((clear[below] & dark).sum()),
        "below zero within the reach of a star": int((~clear & below).sum()),
    }


def scale(light: Tensor, g: Tensor, colour: Tensor, block: Tensor) -> dict:
    """How the light of Gaia's stars changes from one block of tiles to another, beyond their magnitude and colour. By chance
    it does so too: this is what 95% of all ways to deal the stars to the blocks stay below."""
    if len(light) < 100:  # too few to learn how light goes with colour
        return {"stars": len(light)}
    c, m = colour - 1.5, g - 19
    rows = torch.stack([*(c**k for k in range(6)), m, m * c, m**2], 1)
    _, left, size = fitted(rows, light.log() + 0.4 * math.log(10) * m)
    keep = left.abs() < 4 * size
    left, which = left[keep], block[keep].unique(return_inverse=True)[1]
    count = which.bincount()
    inside = left - (which.bincount(left) / count)[which]
    noise = inside.square().sum() / (len(left) - len(count))

    def beyond(which: Tensor) -> float:
        some, mean = count >= 8, which.bincount(left) / count
        more = (count * mean**2 - noise)[some].sum() / count[some].sum()
        return float(more.clamp(min=0).sqrt())

    dice = torch.Generator().manual_seed(0)
    chance = [
        beyond(which[torch.randperm(len(which), generator=dice)]) for _ in range(400)
    ]
    return {
        "stars": len(left),
        "scatter of one": float(noise.sqrt()),
        "from block to block": beyond(which),
        "by chance below": sorted(chance)[380],
    }


def of_gaia(s: dict[str, Tensor], stars: dict[str, Tensor]) -> dict:
    lists = s["RA"], s["DEC"], stars["ra"], stars["dec"]
    pair = crossmatch_sky(*lists, radius_arcsec=0.2, find="mutual")
    i, j = pair.left_index, pair.right_index
    g, colour, block = stars["G"][j], stars["colour"][j], s["TILE"][i] // 64
    (bright, faint), (blue, red) = GOOD
    usual = (g > bright) & (g < faint) & (colour > blue) & (colour < red)
    out: dict = {}
    for band, kind in itertools.product(BANDS, ("APERTURE", "POINT")):
        light = s[f"{band}_{kind}"][i].double()
        some = usual & (light > 0) & light.isfinite()
        out.setdefault(band, {})[kind.lower()] = scale(
            light[some], g[some], colour[some], block[some]
        )
    return out


# ------------------------------------------------------------------ a deeper list
def beside(
    ra: Tensor, dec: Tensor, other: dict[str, Tensor], radius: float
) -> tuple[Tensor, Tensor]:
    """All pairs of a place and a source of another list within some arcsec."""
    lists = ra, dec, other["RA"], other["DEC"]
    pair = crossmatch_sky(*lists, radius_arcsec=radius, find="all")
    return pair.left_index, pair.right_index


def covered(ra: Tensor, dec: Tensor, other: dict[str, Tensor]) -> Tensor:
    """Which places lie in the area of another list: it has at least 40% as many sources around them as usual."""
    count = beside(ra, dec, other, 10.0)[0].bincount(minlength=len(ra))
    return count > 0.4 * count[count > 0].double().median()


def matched(
    ra: Tensor, dec: Tensor, other: dict[str, Tensor], boxes: bool = False
) -> Tensor:
    """Which places have a source of another list. With ``boxes`` it is also enough to lie in the box around the pixels of one,
    since two lists do not take a large galaxy apart in the same way."""
    hit = torch.zeros(len(ra), dtype=torch.bool)
    hit[beside(ra, dec, other, SAME)[0]] = True
    if boxes:
        i, j = beside(ra, dec, other, 8.0)
        west = (other["RA"][j] - ra[i]) * dec[i].deg2rad().cos() * 3600 / JADES
        north = (dec[i] - other["DEC"][j]) * 3600 / JADES
        inside = torch.ones(len(i), dtype=torch.bool)
        for k, off in (("X", west), ("Y", north)):
            at = other[k][j] + off
            inside &= at > other[f"BBOX_{k}MIN"][j] - 3
            inside &= at < other[f"BBOX_{k}MAX"][j] + 3
        hit[i[inside]] = True
    return hit


def beyond_chance(
    test: Callable[[Tensor, Tensor], Tensor], ra: Tensor, dec: Tensor
) -> tuple[Tensor, Tensor]:
    """Whether a test holds at some places, and how often it does a few arcsec away from each."""
    north = AWAY / 3600
    east = north / dec.deg2rad().cos()
    sides = [test(ra + k * east, dec) for k in (-1, 1)]
    sides += [test(ra, dec + k * north) for k in (-1, 1)]
    return test(ra, dec).double(), torch.stack(sides).double().mean(0)


def share(hit: Tensor, chance: Tensor, some: Tensor) -> dict[str, float]:
    """The share of some sources for which a test holds, without those for which chance alone makes it hold."""
    n, held, luck = int(some.sum()), float(hit[some].mean()), float(chance[some].mean())
    return {
        "sources": n,
        "share": (held - luck) / (1 - luck),
        "error": (held * (1 - held) / max(n, 1)) ** 0.5 / (1 - luck),
        "by chance": luck,
    }


def of_jades(s: dict[str, Tensor], clear: Tensor, deep: dict[str, Tensor]) -> dict:
    """Which sources of the map a deeper list has too, which of its sources the map has, and whether both agree on their
    light within half an arcsec as well as the errors say."""
    s = {k: v[clear] for k, v in s.items()}
    there = covered(s["RA"], s["DEC"], deep)
    s = {k: v[there] for k, v in s.items()}
    places, deeper = ((t["RA"], t["DEC"]) for t in (s, deep))
    real = beyond_chance(lambda *at: matched(*at, deep, boxes=True), *places)
    found = beyond_chance(lambda *at: matched(*at, s), *deeper)
    shown = covered(*deeper, s)
    pair = crossmatch_sky(*places, *deeper, radius_arcsec=0.15, find="mutual")
    i, j = pair.left_index, pair.right_index
    a, b = beside(deep["RA"][j], deep["DEC"][j], deep, 2.0)
    a, b = a[b != j[a]], b[b != j[a]]
    out: dict = {"sources in both areas": [len(s["RA"]), int(shown.sum())]}
    best = torch.stack([s[f"{b}_POINT"] / s[f"{b}_POINT_ERROR"] for b in BANDS])
    snr = dict(zip(BANDS, best.nan_to_num(0.0), strict=True))
    snr["any filter"] = best.nan_to_num(0.0).amax(0)
    out["real"] = {
        band: {
            name: share(*real, (v >= lo) & (v < hi)) for name, lo, hi in classes(NOISE)
        }
        for band, v in snr.items()
    }
    out["found"], out["light"] = {}, {}
    for band, names in MIXES.items():
        parts, unsure = (
            torch.stack([deep[f"{n}_CIRC6{k}"].double() for n in names], 1) / NANOJANSKY
            for k in ("", "_e")
        )
        light, error = (s[f"{band}_APERTURE{k}"][i].double() for k in ("", "_ERROR"))
        seen = (parts.isfinite() & unsure.isfinite() & (unsure > 0)).all(1)
        good = seen[j] & light.isfinite() & (error > 0)
        bright = good & (light > 30 * error) & (light < 3000 * error)
        bright &= (parts[j] > 0).all(1)
        rows, use = parts[j[bright]] / light[bright, None], list(range(len(names)))
        while (
            True
        ):  # two filters that are alike could get large shares of opposite signs
            some, _, size = fitted(rows[:, use], torch.ones_like(rows[:, 0]))
            if float(some.min()) >= 0:
                break
            use.pop(int(some.argmin()))
        mix = torch.zeros(len(names), dtype=torch.float64)
        mix[use] = some
        want = parts @ mix
        others = torch.zeros(len(j), dtype=torch.float64).index_add(
            0, a, want[b].nan_to_num(0.0).clamp(min=0)
        )
        alone = good & (others < 0.3 * want[j])
        both = torch.hypot(error, (unsure[j] * mix).norm(dim=1))
        off, expected = light - want[j], want[j] / error
        rows = {}
        for name, lo, hi in classes(EXPECTED):
            some = alone & (expected >= lo) & (expected < hi)
            if some.sum() < 30:
                continue
            middle, pull = off[some].median(), (off / both)[some]
            rows[name] = {
                "sources": int(some.sum()),
                "more light than there": float(middle / want[j][some].median()),
                "the same in nanojansky": float(middle * NANOJANSKY),
                "the same over the error": float(pull.median()),
                "scatter over both errors": float(
                    (pull - pull.median()).abs().quantile(0.683)
                ),
            }
        out["light"][band] = {
            "mix": dict(zip(names, mix.tolist(), strict=True)),
            "scatter of bright sources": size,
        } | rows
        faint = 23.9 - 2.5 * (want * NANOJANSKY / 1000).clamp(min=1e-9).log10()
        out["found"][band] = {
            f"{m / 2:g}": share(
                *found, shown & seen & (faint >= m / 2) & (faint < m / 2 + 0.5)
            )
            for m in range(46, 58)
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("sources", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--gaia", type=Path, required=True)
    p.add_argument("--jades", type=Path)
    a = p.parse_args()
    s = torchfits.read(str(a.sources), hdu=1)
    clear = s["GLARE"] > 1
    out: dict = {band: false_light(s, band, clear) for band in BANDS}
    out["scale of the light"] = of_gaia(s, gaia_shifts(a.gaia, 60600.0, 60600.0))
    if a.jades:
        size, light = (torchfits.read(str(a.jades), hdu=k) for k in ("SIZE", "CIRC"))
        if not torch.equal(size["ID"], light["ID"]):
            raise ValueError("The two tables of the catalogue list other sources")
        deep = {k: v.double() for k, v in (light | size).items()}
        out["JADES"] = of_jades(s, clear, deep)
    a.report.write_text(json.dumps(plain(out), indent=1) + "\n")
    print(json.dumps(plain(out), indent=1))


if __name__ == "__main__":
    main()
