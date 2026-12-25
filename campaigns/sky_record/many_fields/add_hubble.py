"""Hubble's filters of a field, on the frame of the NIRCam filters that ``prepare.py`` made ready.

Every filter is prepared as those are, from the reddest to the bluest, and put on another: of the three nearest to it in
wavelength, among NIRCam's and those already done, the one where its place comes out best. Narrow filters show other light
than their neighbours, so none is put on them. The result holds the filters of both telescopes.

usage: add_hubble.py HUBBLE.json NAME PREPARED_DIR OUT_DIR SCRATCH_DIR [--threads 4] [--files DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import torch
from batches import FEW, loose, slip
from filters import FILTERS, PIXEL, camera
from prepare import SHARP, between, grid, on_the_sky, one_band, pack
from score import Filter, open_field
from torchsky.experimental.record import Positive, Sky, gather, infer

NEAREST = 3  # filters that another may be put on
NARROW = 0.04  # width over wavelength; NIRCam's narrow filters have 0.01, its medium ones 0.05 or more


def common(f: Filter, about: dict, size: float) -> Sky:
    """The sky of all exposures of a prepared filter, all with one blur, as in ``prepare.one_blur_per_visit``."""
    pixel = PIXEL[camera(f.exposures[0].band)]
    target = grid(about["ra"], about["dec"], max(f.fwhm / SHARP, pixel / 2), size)
    one = on_the_sky(f.exposures[0], target)
    lit = (
        replace(e, response=one, variance=e.variance * (1 + f.light * sky.clamp(min=0)))
        for e, sky in zip(f.exposures, f.everything, strict=True)
    )
    return infer(gather(lit, target), Positive(30))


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
    parser.add_argument(
        "--files",
        type=Path,
        default=None,
        help="read the exposures from here, and keep them",
    )
    options = parser.parse_args()
    torch.set_num_threads(options.threads)
    field = next(
        f for f in json.loads(options.fields.read_text()) if f["name"] == options.name
    )
    for folder in (options.scratch, options.out):
        folder.mkdir(parents=True, exist_ok=True)
    start, path = time.time(), options.prepared / f"{options.name}.pt"
    base = torch.load(path, weights_only=True)
    options.size = base["size"]
    report = json.loads(path.with_suffix(".json").read_text())
    about, filters = open_field(path, options.scratch, "cpu")

    def apart(a: str, b: str) -> float:
        return abs(math.log(FILTERS[a][0] / FILTERS[b][0]))

    skies, turns = {}, {}
    errors = {b: slip(r["frame"]) for b, r in report["report"].items() if "frame" in r}
    for name in sorted(field["bands"], key=lambda b: -FILTERS[b][0]):
        there = [*filters, *turns]
        broad = [b for b in there if FILTERS[b][1] > NARROW * FILTERS[b][0]]
        near, row = sorted(broad or there, key=lambda b: apart(b, name))[:NEAREST], {}
        try:
            band = one_band(name, field, options)
            row, found, why = band.report, [], None
            for other in near:
                if other not in skies:
                    skies[other] = common(filters[other], about, options.size)
                try:
                    turn, frame = between(skies[other], band.sky, options.size)
                except ValueError as error:
                    why = error
                    continue
                wrong = math.hypot(slip(frame), errors.get(other, 0.0))
                frame = {"on": other} | frame | {"error_arcsec": round(wrong, 5)}
                found.append((wrong, turn + turns.get(other, 0.0), frame))
            if not found:
                raise why
            found.sort(key=lambda f: (f[2]["tiles"] < FEW, f[0]))
            errors[name], turn, row["frame"] = found[0]
            if loose(row):
                raise ValueError("its frame is too loose")
            skies[name], turns[name] = band.sky, turn
            base["bands"][name] = pack(band, turns[name], options.size)
        except (ValueError, RuntimeError, OSError) as error:
            row["failed"] = str(error)
        report["report"][name] = row
        print(options.name, name, json.dumps(row), flush=True)
    whole = options.out / f"{options.name}.pt"
    parts = [options.out / f"{options.name}{end}.part" for end in (".json", ".pt")]
    parts[0].write_text(json.dumps(report, indent=1))
    torch.save(base, parts[1])
    for part in parts:  # in place of a link to the prepared field, if there is one
        part.rename(part.with_suffix(""))
    print(
        options.name,
        "done in",
        round(time.time() - start),
        "s,",
        round(whole.stat().st_size / 1e6),
        "MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
