"""The main result as one picture: the final sky against the best classical one, for every filter of every test field.

A point is one filter of one field in one class of brightness. Its height is the squared error of the final sky over that
of the best classical sky there, which is picked afterwards among all coadds and positive fits. A bar is the median of a
class. Every telescope has a column. The classes go by the light there is, or with --shown by what the exposures given
show (see score.py).

usage: chart.py [--shown] OUT.png SCORES.json [SCORES.json ...] [--only TELESCOPE SCORES.json ...]
where of the files after --only just the filters of that telescope count, such as CFHT.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from filters import telescope
from summary import CLASSES, SHOWN, best, error2, ratio, read

SKY = "rule, last solve"
LOW, HIGH = 0.04, 6.0  # points outside are drawn at the border
INK, SOFT, HUE = "#1a1a1a", "#6b6b6b", "#1f6fb2"
TELESCOPES = {
    "JWST": "JWST",
    "Hubble": "Hubble",
    "CFHT": "CFHT MegaCam",
    "WISE": "WISE",
    "Euclid": "Euclid",
}


def panel(ax: plt.Axes, rows: np.ndarray, rng: np.random.Generator) -> None:
    """One telescope and one number of exposures: a row for every filter, a column for every class of brightness."""
    ax.axhline(1, color=SOFT, lw=0.8, zorder=1)
    for k, column in enumerate(rows.T):
        values = column[np.isfinite(column)]
        if not len(values):
            continue
        shown = values.clip(LOW * 1.08, HIGH / 1.08)
        x = k + rng.uniform(-0.3, 0.3, len(values))
        for inside in (True, False):
            these = (shown == values) == inside
            ax.scatter(
                x[these],
                shown[these],
                s=8,
                facecolors=HUE if inside else "none",
                edgecolors="none" if inside else HUE,
                linewidths=0.7,
                alpha=0.45 if inside else 1,
            )
        if len(values) >= 3:
            ax.plot([k - 0.38, k + 0.38], [np.median(values)] * 2, color=INK, lw=2)
    values = rows[np.isfinite(rows)]
    won = f"lower in {(values < 1).sum()} of {len(values)}"
    ax.text(0, 1.02, won, transform=ax.transAxes, fontsize=7, va="bottom")


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("out", type=Path)
    p.add_argument("scores", type=Path, nargs="+")
    p.add_argument("--shown", action="store_true")
    p.add_argument("--only", nargs="+", action="append", default=[])
    a = p.parse_args()
    way = SHOWN if a.shown else ""
    scores = read(a.scores, way)
    for name, *paths in a.only:
        scores |= read([Path(q) for q in paths], way, name)
    there = {telescope(band) for _, band, _ in scores}
    names = [name for name in TELESCOPES if name in there]
    most = {}  # exposures given to a filter of a field, at most, if there was a test with more than one
    for field, band, given in scores:
        if given > 1:
            most[field, band] = max(given, most.get((field, band), 0))
    more = " or ".join(str(n) for n in sorted(set(most.values())))
    plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8, "text.color": INK})
    figure, axes = plt.subplots(
        2, len(names), figsize=(7.2, 4.4), sharex=True, sharey=True, squeeze=False
    )
    rng = np.random.default_rng(0)
    for column, name in enumerate(names):
        for row in range(2):
            rows = [
                ratio(error2(s, SKY), best(s, "coadd", "positive"))
                for (field, band, given), s in scores.items()
                if telescope(band) == name
                and given == (most.get((field, band)) if row else 1)
            ]
            panel(axes[row, column], np.array(rows), rng)
        axes[0, column].set_title(TELESCOPES[name], loc="left", fontsize=9, pad=15)
    ax = axes[0, 0]  # the others share its axes
    ax.set_yscale("log")
    ax.set_ylim(LOW, HIGH)
    ax.set_yticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5])
    ax.set_yticklabels(["1/20", "1/10", "1/5", "1/2", "1", "2", "5"])
    ax.minorticks_off()
    ax.set_xlim(-0.6, len(CLASSES) - 0.4)
    ax.set_xticks(np.arange(1, len(CLASSES)) - 0.5)
    ax.set_xticklabels([c.split()[0] for c in CLASSES[1:-1]] + ["200"])
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
    axes[0, 0].set_ylabel("1 exposure per filter", fontsize=9)
    axes[1, 0].set_ylabel(f"{more} exposures per filter", fontsize=9)
    told = "in the exposures given" if a.shown else "in all exposures together"
    figure.supxlabel(f"Signal to noise over one blur, {told}", fontsize=9)
    figure.supylabel("Squared error over that of the best classical sky", fontsize=9)
    figure.tight_layout(w_pad=0.6, h_pad=1.0)
    figure.savefig(a.out, dpi=200)
    for name in names:
        mine = {key[:2] for key in scores if telescope(key[1]) == name}
        print(name, len({f for f, _ in mine}), "fields,", len(mine), "filters of them")


if __name__ == "__main__":
    main()
