"""The scores of all test fields in a few short tables.

The unit of comparison is one filter of one field, because pixels of one field share their mistakes. In every class of
brightness, the squared error of a sky is divided by that of the best classical sky there: the best of all coadds and
positive fits, picked afterwards for that filter, field and class. A ratio below one means that the rule wins.

Classes go by the light there is, unless a title says that they go by what the exposures given show (see score.py).

usage: summary.py SCORES.json [SCORES.json ...] [--keep OUT.json] [--only TELESCOPE]
where OUT.json gets the numbers behind the tables, one row for every filter, field, number of exposures and way to sort,
and of all filters just those of one telescope count, such as CFHT, if it is named.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import numpy as np
from filters import is_long, telescope

CLASSES = "below 1", "1 to 3", "3 to 10", "10 to 50", "50 to 200", "above 200"
LEAST = 200  # pixels of a class that a filter of a field needs to count
FEWER = "rule, one filter", "rule, one telescope"
WHOLE = "rule", "rule, first solve", "rule, last solve"  # as in score.py
LAWS = "power law", "best constant"
SHOWN = ", by what is shown"  # as in score.py, which needs torchsky
BEFORE = ", with the pattern"  # as in score.py
ROWS = "pixels", "error2", "stated", "light2", "light", "kept"
SQUARES = 1, 3, 10, 30  # sides, in widths of the blur, of the squares of score.py
FEW = 20  # squares that a filter of a field needs to count
Sums = dict[str, np.ndarray]  # by sky: one row each


def scored(paths: list[Path], only: str = "") -> list[dict]:
    """The rows of these files. With ``only``, the name of a telescope, those of its filters alone. If two files have the
    same sky of the same square, it counts once, as in the later one."""
    found = {}
    for path in paths:
        for r in json.loads(path.read_text()):
            if only in ("", telescope(r["band"])):
                one = r["field"], r["square"], r["given"], r["band"], r["sky"]
                found[one] = r
    return list(found.values())


def read(
    paths: list[Path], way: str = "", only: str = ""
) -> dict[tuple[str, str, int], Sums]:
    """By field, filter and number of exposures given: the sums over all squares, in classes of one way to sort pixels."""
    out: dict = defaultdict(lambda: defaultdict(lambda: np.zeros((6, 6))))
    for r in scored(paths, only):
        rows = np.array([r[k + way] for k in ROWS])
        out[r["field"], r["band"], r["given"]][r["sky"]] += rows
    return out


def error2(sums: Sums, sky: str) -> np.ndarray:
    pixels, error = sums[sky][:2]
    return np.where(pixels >= LEAST, error / np.maximum(pixels, 1), np.nan)


def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a / b``, or nothing where ``b``, a squared error freed of its noise, came out at zero or below."""
    return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def those(sums: Sums, *kinds: str) -> list[str]:
    """The skies of these kinds."""
    return [k for k in sums if k.split()[0] in kinds and "not given" not in k]


def best(sums: Sums, *kinds: str) -> np.ndarray:
    """The least squared error in every class, over all skies of these kinds."""
    return np.min([error2(sums, k) for k in those(sums, *kinds)], axis=0)


def kept(sums: Sums, *skies: str) -> np.ndarray:
    """The share of the light that a sky keeps: of several, the one with the least squared error in the class."""
    pixels, light = sums[skies[0]][[0, 4]]
    which = np.argmin([sums[k][1] for k in skies], axis=0)
    has = np.array([sums[k][5] for k in skies])[which, np.arange(len(CLASSES))]
    return np.where(pixels >= LEAST, ratio(has, light), np.nan)


def relative(sums: Sums, sky: str, hidden: str = "filter") -> np.ndarray:
    """Root of the squared error over the root of the squared light, where this ``hidden`` filter had no exposure, or no
    filter of its telescope."""
    if (
        sky == "best constant"
    ):  # the error is a square in the constant: three values give its least
        zero, one, two = (
            sums[f"constant {c}, {hidden} not given"][1] for c in (0, 1, 2)
        )
        bend = (two - 2 * one + zero) / 2
        slope = one - zero - bend
        error = zero - slope**2 / (4 * np.where(bend > 0, bend, np.inf))
    else:
        error = sums[f"{sky}, {hidden} not given"][1]
    pixels, light = sums[f"rule, {hidden} not given"][[0, 3]]
    good = (pixels >= LEAST) & (light > 0)
    return np.sqrt(np.where(good, error / np.where(good, light, 1), np.nan).clip(min=0))


def middle(rows: list[np.ndarray]) -> list[str]:
    """The median over the filters of all fields, and the range that holds the middle two thirds of them."""
    out = []
    for column in np.array(rows).T:
        values = column[np.isfinite(column)]
        if len(values) < 5:
            out.append("")
            continue
        low, mid, high = np.quantile(values, [1 / 6, 1 / 2, 5 / 6])
        out.append(f"{mid:.2f} ({low:.2f} to {high:.2f})")
    return out


def again(rows: list[np.ndarray], fields: list[str], draws: int = 2000) -> list[str]:
    """How far the median could be off, if other fields of the same kind had been picked: 68% interval, from drawing
    whole fields again and again."""
    rows, names = np.array(rows), sorted(set(fields))
    of = [np.flatnonzero(np.array(fields) == name) for name in names]
    pick = np.random.default_rng(0)
    medians = []
    for _ in range(draws):
        drawn = pick.integers(len(of), size=len(of))
        some = rows[np.concatenate([of[i] for i in drawn])]
        medians.append(
            [
                np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else np.nan
                for c in some.T
            ]
        )
    out = []
    for column, values in zip(rows.T, np.array(medians).T, strict=True):
        if np.isfinite(column).sum() < 5:
            out.append("")
            continue
        low, high = np.nanquantile(values, [0.16, 0.84])
        out.append(f"{low:.2f} to {high:.2f}")
    return out


def won(rows: list[np.ndarray], low: float = -np.inf, high: float = 1.0) -> list[str]:
    """In how many filters the ratio is below one, or between two others, of those that have it."""
    rows = np.array(rows)
    good = (rows > low) & (rows < high)
    return [
        f"{a} of {b}"
        for a, b in zip(good.sum(0), np.isfinite(rows).sum(0), strict=True)
    ]


def table(
    title: str,
    first: list[str],
    rows: list[list[str]],
    columns: Sequence[str] = CLASSES,
) -> None:
    head = [*first, *columns]
    print(f"\n{title}\n")
    print("| " + " | ".join(head) + " |")
    print("| " + " | ".join(["---"] * len(head)) + " |")
    for row in rows:
        print("| " + " | ".join(row) + " |")


def against(scores: dict[tuple[str, str, int], Sums], way: str) -> None:
    """Every sky of ours against the best classical one."""
    ratios: dict[tuple[str, str], list[np.ndarray]] = {}
    fields: dict[tuple[str, str], list[str]] = {}
    for (field, _, given), s in sorted(scores.items(), key=lambda i: i[0][2]):
        for k in (*FEWER, *WHOLE):
            if k in s:
                row = ratio(error2(s, k), best(s, "coadd", "positive"))
                ratios.setdefault((str(given), k), []).append(row)
                fields.setdefault((str(given), k), []).append(field)
    first = ["Exposures", "Sky"]
    rows = [[*key, *middle(r)] for key, r in ratios.items()]
    table(f"Squared error over that of the best classical sky{way}", first, rows)
    rows = [[*key, *again(r, fields[key])] for key, r in ratios.items()]
    table(f"The same medians, if other fields had been picked{way}", first, rows)
    rows = [[*key, *won(r)] for key, r in ratios.items()]
    table(f"Filters where the rule has the smaller error{way}", first, rows)


def over_squares(
    paths: list[Path], only: str = ""
) -> dict[tuple[str, str, int], dict[str, tuple]]:
    """By field, filter and number of exposures given: for every sky, the number of squares of each width, and the squared
    error of the mean light over them."""
    sums: dict = defaultdict(lambda: defaultdict(lambda: np.zeros((2, len(SQUARES)))))
    for r in scored(paths, only):
        if "squares" in r:
            rows = np.array([r["squares"][k] for k in ("number", "error2")])
            sums[r["field"], r["band"], r["given"]][r["sky"]] += rows
    return {
        key: {
            sky: (n, np.where(n >= FEW, error / np.maximum(n, 1), np.nan))
            for sky, (n, error) in s.items()
        }
        for key, s in sums.items()
    }


def wider(paths: list[Path], only: str = "") -> None:
    """The mean light over squares: every sky of ours against the best classical one of each filter and width."""
    ratios: dict[tuple[str, str], list[np.ndarray]] = {}
    squares = over_squares(paths, only)
    for (*_, given), s in sorted(squares.items(), key=lambda i: i[0][2]):
        classical = np.min([s[k][1] for k in those(s, "coadd", "positive")], axis=0)
        for k in WHOLE:
            ratios.setdefault((str(given), k), []).append(ratio(s[k][1], classical))
    if not ratios:
        return
    first, columns = ["Exposures", "Sky"], [f"over {n} blurs" for n in SQUARES]
    columns[0] = "over 1 blur"
    title = "Squared error of the mean light over squares, over that of the best classical sky"
    rows = [[*key, *middle(r)] for key, r in ratios.items()]
    table(title, first, rows, columns)
    rows = [[*key, *won(r)] for key, r in ratios.items()]
    table("Filters where the rule has the smaller one", first, rows, columns)


def behind(paths: list[Path], only: str = "") -> list[dict]:
    """The squared errors that the tables are made of, with three digits; nothing where a class has too few pixels."""

    def short(values: np.ndarray) -> list[float | None]:
        return [float(f"{v:.3g}") if np.isfinite(v) else None for v in values]

    out = []
    for way, name in (("", "light there is"), (SHOWN, "light shown")):
        for (field, band, given), s in sorted(read(paths, way, only).items()):
            row = {"field": field, "filter": band, "exposures": given, "classes": name}
            row["pixels"] = s["rule"][0].astype(int).tolist()
            for sky in (*FEWER, *WHOLE, WHOLE[-1] + BEFORE):
                if sky in s:
                    row[sky] = short(error2(s, sky))
            for kind, what in (("coadd", "best coadd"), ("positive", "best positive")):
                row[what] = short(best(s, kind))
            last = s[WHOLE[-1]]
            enough = last[0] >= LEAST
            row["stated of the last solve"] = short(
                np.where(enough, last[2] / np.maximum(last[0], 1), np.nan)
            )
            out.append(row)
    return out


def cleaned(scores: dict[tuple[str, str, int], Sums]) -> None:
    """The last solve against the same from the exposures as they were before pattern.py took out what stays on the
    pixels of their detector."""
    last, rows, wins = WHOLE[-1], [], []
    for n in sorted({given for _, _, given in scores}):
        for name, of in (
            ("JWST, above 2.4 micron", lambda b: telescope(b) == "JWST" and is_long(b)),
            (
                "JWST, below 2.4 micron",
                lambda b: telescope(b) == "JWST" and not is_long(b),
            ),
            ("Hubble", lambda b: telescope(b) == "Hubble"),
        ):
            both = [
                ratio(error2(s, last), error2(s, last + BEFORE))
                for (_, band, given), s in scores.items()
                if given == n and of(band) and last + BEFORE in s
            ]
            if both:
                rows.append([str(n), name, *middle(both)])
                wins.append([str(n), name, *won(both)])
    if rows:
        first = ["Exposures", "Filters of"]
        title = "Squared error without the pattern of the detector over that with it"
        table(title + SHOWN, first, rows)
        table(f"Filters where it is smaller without{SHOWN}", first, wins)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("scores", type=Path, nargs="+")
    p.add_argument("--keep", type=Path)
    p.add_argument("--only", default="", help="a telescope")
    a = p.parse_args()
    paths, only = a.scores, a.only
    if a.keep:
        rows = ",\n ".join(json.dumps(row) for row in behind(paths, only))
        a.keep.write_text(f"[{rows}]\n")
    scores = read(paths, only=only)
    counts = sorted({given for _, _, given in scores})
    fields = {field for field, _, _ in scores}
    print(f"{len(fields)} fields, {len({key[:2] for key in scores})} filters of them")

    def every(given: int) -> list[Sums]:
        return [s for key, s in scores.items() if key[2] == given]

    against(scores, "")
    against(read(paths, SHOWN, only), SHOWN)
    cleaned(read(paths, SHOWN, only))
    wider(paths, only)
    apart, company = [], []
    for n in counts:
        for name in ("JWST", "Hubble", "CFHT", "WISE", "Euclid"):
            rows = [
                ratio(error2(s, "rule, last solve"), best(s, "coadd", "positive"))
                for (_, band, given), s in scores.items()
                if given == n and telescope(band) == name
            ]
            if rows:
                apart.append([str(n), name, "ratio", *middle(rows)])
                apart.append([str(n), name, "smaller in", *won(rows)])
            for alone in FEWER:
                rows = [
                    ratio(error2(s, "rule"), error2(s, alone))
                    for (_, band, given), s in scores.items()
                    if given == n and telescope(band) == name and alone in s
                ]
                if rows:
                    company.append([str(n), name, alone, *middle(rows)])
    table(
        "The rule and the last solve, by telescope",
        ["Exposures", "Telescope", "Error against the best classical sky"],
        apart,
    )
    table(
        "Squared error of the rule with all filters over that with fewer",
        ["Exposures", "Telescope", "Fewer"],
        company,
    )
    shares = []
    for n in counts:
        rows = [kept(s, *those(s, "coadd", "positive")) for s in every(n)]
        shares.append([str(n), "best classical sky", *middle(rows)])
        for k in WHOLE:
            shares.append([str(n), k, *middle([kept(s, k) for s in every(n)])])
    table("Share of the light that the sky keeps", ["Exposures", "Sky"], shares)
    stated: dict[tuple[str, str], list[np.ndarray]] = {}
    for (*_, given), s in sorted(
        read(paths, SHOWN, only).items(), key=lambda i: i[0][2]
    ):
        for k in WHOLE:
            row = np.where(s[k][0] >= LEAST, ratio(s[k][2], s[k][1]), np.nan)
            stated.setdefault((str(given), k), []).append(row)
    first = ["Exposures", "Sky"]
    for title, how in (
        ("Stated over real squared error", middle),
        ("Filters where it is within a factor of two", partial(won, low=0.5, high=2)),
        ("Filters where it is more than five times too small", partial(won, high=0.2)),
    ):
        rows = [[*key, *how(r)] for key, r in stated.items()]
        table(title + SHOWN, first, rows)
    for hidden, title in (
        ("filter", "A filter with no exposure, from the others"),
        ("telescope", "A telescope with no exposure, from the others"),
    ):
        absent = []
        for n in counts:
            for k in ("rule", *LAWS):
                name = "constant 0" if k == "best constant" else k
                rows = [
                    relative(s, k, hidden)
                    for s in every(n)
                    if f"{name}, {hidden} not given" in s
                ]
                if rows:
                    absent.append([str(n), k, *middle(rows)])
        if absent:
            first = ["Exposures of the others", "Sky"]
            table(f"{title}: error over light", first, absent)


if __name__ == "__main__":
    main()
