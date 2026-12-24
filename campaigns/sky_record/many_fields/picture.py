"""A picture of what the rule makes of one exposure per filter, on fields that it never saw.

One row per field. Left: one exposure of each of three filters, coadded. Middle: the final sky from the same exposures.
Right: the coadd of all other exposures, which made neither. The three have the same colours and the same stretch.

usage: picture.py FIELDS_DIR RULE.pt OUT.png SCRATCH_DIR --sure SURE.pt NAME:BLUE,GREEN,RED[:SIZE[:X,Y]][=TITLE] ...
where SIZE is the side of the square and X,Y its middle from the middle of the field, in arcsec. In the names of filters and
in TITLE an underscore may stand for a space, as in ACS_F814W.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from networks import load, load_sure, passes
from patch import alike, coloured
from score import SHARP, coadd, covering, empty, open_field, square
from torchsky.experimental.learned import Learned
from torchsky.experimental.record import gather

SOFT = 1.0  # cells, the window of the coadds
STRETCH = (
    0.08  # where it turns from linear to logarithmic, as a share of the brightest light
)
TITLES = (
    "One exposure per filter",
    "The final sky, from the same exposures",
    "All the others",
)
INK = "#1a1a1a"


def spoken(names: list[str]) -> str:
    """The filters in short: ``MegaCam u, g, r`` for three of one camera, without the numbers of the glass."""
    words, last = [], ""
    for camera, _, band in (name.rpartition(" ") for name in names):
        words.append(f"{camera if camera != last else ''} {band.split('.')[0]}".strip())
        last = camera
    return ", ".join(words)


def row(fields: Path, scratch: Path, prior: Learned, what: str):
    """What is known of the field, its filters, the side of the square, and the three pictures."""
    name, bands, *rest = what.split(":")
    names = bands.replace("_", " ").split(",")
    size = float(rest[0]) if rest else 12.0
    middle = tuple(map(float, rest[1].split(","))) if len(rest) > 1 else (0.0, 0.0)
    about, field = open_field(fields / f"{name}.pt", scratch, "cpu")
    if missing := [b for b in names if b not in field]:
        raise ValueError(f"{name} has {', '.join(field)}, not {', '.join(missing)}")
    field = {b: field[b] for b in field if b in names}
    cell = min(f.fwhm for f in field.values()) / SHARP
    target = square(about, cell, size, middle)
    first = {b: covering(f, target)[0] for b, f in field.items()}
    exposures = [field[b].exposures[k] for b, k in first.items()]
    others = [
        e for b, k in first.items() for i, e in enumerate(field[b].exposures) if i != k
    ]
    blurs = [empty(e) for f in field.values() for e in f.exposures]
    *_, final = passes([*exposures, *blurs], target, prior)
    one, all_ = (coadd(gather([*e, *blurs], target), SOFT) for e in (exposures, others))
    order = [final.bands.index(b) for b in names]
    maps = [sky.mean[order, 0] for sky in (one, final, all_)]
    # one stretch and one set of colours for the three, from the deepest one
    widths = [field[b].fwhm / cell for b in names]
    black = alike(maps[2], widths).flatten(1).quantile(0.02, 1)[:, None, None]
    white = (maps[2] - black).flatten(1).quantile(0.998, 1).tolist()
    pictures = [coloured(m - black, widths, white, STRETCH, 1.0) for m in maps]
    return about, names, size, pictures


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("fields", "rule", "out", "scratch"):
        p.add_argument(name, type=Path)
    p.add_argument("what", nargs="+")
    p.add_argument("--sure", type=Path)
    p.add_argument(
        "--targets", type=Path, default=Path(__file__).parent / "nircam.json"
    )
    a = p.parse_args()
    a.scratch.mkdir(parents=True, exist_ok=True)
    sure = load_sure(a.sure) if a.sure else None
    prior = Learned(rule=load(a.rule), sure=sure)
    known = {f["name"]: f["target"] for f in json.loads(a.targets.read_text())}
    figure, axes = plt.subplots(
        len(a.what), 3, figsize=(10.8, 3.75 * len(a.what)), squeeze=False
    )
    for line, what in zip(axes, a.what, strict=True):
        what, _, title = what.partition("=")
        about, names, size, pictures = row(a.fields, a.scratch, prior, what)
        for ax, picture in zip(line, pictures, strict=True):
            ax.imshow(picture.numpy(), origin="lower", interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        title = title.replace("_", " ") or known.get(about["name"]) or about["kind"]
        line[0].set_ylabel(
            f"{title}, {size:g}″\n{spoken(names)}", fontsize=11, color=INK
        )
    for ax, title in zip(axes[0], TITLES, strict=True):
        ax.set_title(title, fontsize=12, color=INK, loc="left")
    figure.tight_layout(pad=0.4, w_pad=0.5, h_pad=0.8)
    figure.savefig(a.out, dpi=150)


if __name__ == "__main__":
    main()
