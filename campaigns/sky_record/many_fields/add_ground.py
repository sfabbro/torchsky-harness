"""CFHT MegaCam's filters of a field, from the ground, on the frame of the filters that are already there.

Each of MegaCam's filters is compared with the filters nearest to it in wavelength, the sharper one blurred to the width of
the other. Gaia's stars have put all of them on one frame, but for the air: low over the horizon it moves blue light
against red. So a filter goes where the mean of all of them says, or where it finds itself if it can tell that better. It
is looked for only where the stars allow it, and does not count if it disagrees with most of the others. The result holds
the filters of all telescopes.

MegaCam sees far more than the field, so there is a second result, with ``g`` after the name of the field: twice its side,
and MegaCam's filters alone, each compared with the one of them that is nearest to the middle of the visible.

usage: add_ground.py MEGACAM.json NAME PREPARED_DIR OUT_DIR SCRATCH_DIR [--threads 4]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from add_hubble import NARROW, NEAREST, common
from batches import slip
from filters import FILTERS
from prepare import between, inner_part, one_band, pack
from score import open_field
from torch import Tensor
from torchsky.experimental.record import Sky

WIDER = 2  # side of the field from the ground over that of the others
PLACED = 0.03  # arcsec to which Gaia's stars place a filter
OFF = 0.2  # arcsec that the frame of the other telescopes may be off that of the stars; the most in 55 fields is 0.25
FAR = 7  # times its error, from which on a filter was found at a false place. Of 716 comparisons in these fields 14 were
# 12 to 420 times their error from where the rest agree, up to 69 arcsec, and all others within 5.5 times
AIR = 0.6  # arcsec micron^2; see ``apart``
MIDDLE = 0.64  # micron, the wavelength of the filter that the others are put on when there are only MegaCam's

Skies = dict[
    str, tuple[Sky, float]
]  # of filters, with the width of their blur in arcsec


def apart(name: str) -> float:
    """How far, in arcsec, a filter may be from the frame that Gaia's stars gave it.

    The air bends blue light more than red. So in a filter that spans a width ``w`` of wavelengths around ``l``, things
    move against the stars if their spectra differ from those of the stars: by an amount that goes as ``(w / l**2) ** 2``,
    and that is a tenth of an arcsec for the u filter, far from the zenith."""
    centre, width = FILTERS[name][:2]
    return math.hypot(PLACED, AIR * (width / centre**2) ** 2)


def compare(
    name: str, ground: Skies, others: Skies, size: float, side: float, reach: float
) -> dict[str, tuple[Tensor, float, int]]:
    """Where each of the filters nearest in wavelength to ``name`` has it, within ``reach`` arcsec: the linear map that
    puts it there, its error in arcsec, and how many tiles agree. Those that cannot tell are left out."""
    broad = [b for b in others if FILTERS[b][1] > NARROW * FILTERS[b][0]]
    away = {b: abs(math.log(FILTERS[b][0] / FILTERS[name][0])) for b in others}
    (sky, width), found = ground[name], {}
    for other in sorted(broad or others, key=away.get)[:NEAREST]:
        there, sharp = others[other]
        try:
            turn, seen = between(there, sky, size, (sharp, width), side, reach)
        except ValueError:
            continue
        found[other] = turn, slip(seen), seen["tiles"]
    return found


def agreeing(
    found: dict[tuple[str, str], tuple[Tensor, float, int]],
    stars: dict[str, float],
    off: float,
) -> set[tuple[str, str]]:
    """Which of the comparisons ``(filter, other)`` agree on where the frame of the stars is: those within ``FAR`` times
    their error of the place that most filters back. Each backs a place by ``FAR**2`` less its squared distance in errors,
    but never against it, and so does the frame of the ``others``, which is hardly ``off``."""
    at = {("", ""): (torch.zeros(2, dtype=torch.float64), off)}
    for (b, other), (turn, error, _) in found.items():
        at[b, other] = turn[0], math.hypot(error, stars[b])

    def backing(place: Tensor) -> dict[tuple[str, str], float]:
        return {
            k: FAR**2 - float(((p - place) / error).square().sum())
            for k, (p, error) in at.items()
        }

    def votes(place: Tensor) -> float:
        most = {"": 0.0}  # one of each filter, with however many others it was compared
        for (b, _), more in backing(place).items():
            most[b] = max(most.get(b, 0.0), more)
        return sum(most.values())

    best = max((place for place, _ in at.values()), key=votes)
    return {k for k, more in backing(best).items() if more > 0 and k[0]}


def frames(
    ground: Skies,
    others: Skies,
    size: float,
    side: float,
    stars: dict[str, float],
    off: float,
) -> dict[str, tuple[Tensor, dict]]:
    """The linear map that puts each filter of MegaCam on the frame of the ``others``, and how it was found.

    Gaia's stars have put all of them on one frame, each to the arcsec that ``stars`` says, and the frame of the ``others``
    may be ``off`` arcsec from that one. So each gets the mean of the map of that frame and of its own, by their variances.
    """
    names, found = [b for b in ground if b not in others], {}
    for b in names:
        reach = FAR * math.hypot(stars[b], off)
        one = compare(b, ground, others, size, side, reach)
        found |= {(b, other): match for other, match in one.items()}
    good = agreeing(found, stars, off)
    own = {}
    for b in names:
        mine = [match for k, match in found.items() if k in good and k[0] == b]
        if mine:
            trust = torch.tensor([e**-2 for _, e, _ in mine], dtype=torch.float64)
            turns = torch.stack([turn for turn, *_ in mine])
            # all see the same sky, so many of them do not know more than the best
            own[b] = (
                torch.einsum("f,fkd->kd", trust / trust.sum(), turns),
                min(e for _, e, _ in mine),
                max(tiles for *_, tiles in mine),
            )
    trust = {b: 1 / (e**2 + stars[b] ** 2) for b, (_, e, _) in own.items()}
    error = (off**-2 + sum(trust.values())) ** -0.5
    common = torch.zeros(3, 2, dtype=torch.float64)
    for b, (turn, *_) in own.items():
        common += trust[b] * error**2 * turn
    out = {}
    for b in names:
        turn, one = common, {"error_arcsec": math.hypot(error, stars[b])}
        if b in own:
            mine, e, tiles = own[b]
            share = stars[b] ** 2 / (stars[b] ** 2 + e**2)
            turn = common + share * (mine - common)
            one = {"error_arcsec": math.sqrt(share) * e, "own_tiles": tiles}
            one["own_error_arcsec"] = round(e, 5)
        for note, same in (("on", True), ("not_on", False)):
            there = {
                other: [round(v, 4) for v in match[0][0].tolist()]
                for (c, other), match in found.items()
                if c == b and ((c, other) in good) == same
            }
            one |= {note: there} if there else {}
        one["error_arcsec"] = round(one["error_arcsec"], 5)
        one["shift_arcsec"] = [round(v, 5) for v in turn[0].tolist()]
        out[b] = turn, one
    return out


def turned(band: dict, turn: Tensor) -> dict:
    """What ``pack`` gives with this ``turn``, from what it gives with none."""
    place = band["place"].double()
    flat = torch.stack([torch.ones_like(place[:, 0]), place[:, 0], place[:, 1]])
    return band | {"place": (place - torch.einsum("kevu,kd->edvu", flat, turn)).float()}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("fields", type=Path)
    parser.add_argument("name")
    parser.add_argument("prepared", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    options = parser.parse_args()
    torch.set_num_threads(options.threads)
    field = next(
        f for f in json.loads(options.fields.read_text()) if f["name"] == options.name
    )
    for folder in (options.scratch, options.out):
        folder.mkdir(parents=True, exist_ok=True)
    start, path = time.time(), options.prepared / f"{options.name}.pt"
    base = torch.load(path, weights_only=True)
    size = base["size"]
    options.size = WIDER * size  # that of ``one_band``
    report = json.loads(path.with_suffix(".json").read_text())
    about, filters = open_field(path, options.scratch, "cpu")
    skies, wide, rows, inner, parts = {}, {}, {}, {}, {}
    still = torch.zeros(3, 2, dtype=torch.float64)
    for name in field["bands"]:
        try:
            band = one_band(name, field, options)
        except (ValueError, RuntimeError, OSError) as error:
            rows[name] = parts[name] = {"failed": str(error)}
        else:
            skies[name], rows[name] = (band.sky, band.fwhm), band.report
            wide[name] = pack(band, still, options.size)
            band = inner_part(band, options.size, size)
            parts[name] = band.report
            if band.clean:
                inner[name] = pack(band, still, options.size, size)
        print(options.name, name, json.dumps(rows[name]), flush=True)
    if not wide:
        raise SystemExit("no filter could be prepared")

    # the images have put the exposures together, and the frame of the stars is where one of them stayed
    stars = {b: math.hypot(apart(b), min(rows[b]["moved_arcsec"])) for b in skies}
    one = min(skies, key=lambda b: abs(math.log(FILTERS[b][0] / MIDDLE)))
    middle = {one: skies[one]}
    found = frames(skies, middle, options.size, options.size, stars, stars[one])
    for b, (turn, frame) in found.items():
        wide[b], rows[b] = turned(wide[b], turn), rows[b] | {"frame": frame}
        print(f"{options.name}g", b, json.dumps(frame), flush=True)
    alone = {k: v for k, v in report.items() if k != "report"}
    alone |= {"name": f"{options.name}g", "programs": [], "detector": ""}
    whole = {"about": {k: alone[k] for k in base["about"]}, "size": options.size}
    write(options.out, whole | {"bands": wide}, alone | {"report": rows})

    others = {b: (common(f, about, size), f.fwhm) for b, f in filters.items()}
    found = frames(skies, others, size, options.size, stars, OFF)
    # all hang on the frame that one of them has found
    tiles = max(frame.get("own_tiles", 0) for _, frame in found.values())
    for b, (turn, frame) in found.items():
        parts[b] = parts[b] | {"frame": frame | {"tiles": tiles}}
        if b in inner:
            base["bands"][b] = turned(inner[b], turn)
        print(options.name, b, json.dumps(parts[b]["frame"]), flush=True)
    write(options.out, base, report | {"report": report["report"] | parts})
    print(options.name, "done in", round(time.time() - start), "s", flush=True)


def write(folder: Path, field: dict, report: dict) -> None:
    """The two files of a prepared field, in place of a link to an earlier one if there is one."""
    name = field["about"]["name"]
    parts = [folder / f"{name}{end}.part" for end in (".json", ".pt")]
    parts[0].write_text(json.dumps(report, indent=1))
    torch.save(field, parts[1])
    for part in parts:
        part.rename(part.with_suffix(""))


if __name__ == "__main__":
    main()
