"""Scores of defect finders against labelled pixels and labelled trails.

Labels of pixels: 0 clean, 1 hit by a cosmic ray, 2 not sure, 3 not judged. Only 0 and 1
count. Every tool is judged on the same pixels.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

# Scores are kept as log odds in steps of 1/16, and their histograms have one bin for each.
STEPS, LEVELS = 16, 257
TOUCHING = np.ones((3, 3), bool)
# A trail counts as found where a tool marks pixels within NEAR of its centre line. A line
# farther than FAR from every labelled trail matches none of them. A mask counts as a line
# where a connected piece of it is longer than LONG. All in pixels.
NEAR, FAR, LONG = 10.0, 25.0, 200.0


def pack(answer: np.ndarray) -> np.ndarray:
    """Probabilities or a mask as log odds in steps of 1/16, in one byte per pixel."""
    if answer.dtype == bool:
        return np.where(answer, 127, -127).astype(np.int8)
    chance = np.clip(answer.astype(np.float64), 1e-9, 1 - 1e-9)
    odds = np.log(chance / (1 - chance))
    return np.clip(np.round(STEPS * odds), -127, 127).astype(np.int8)


def pixel_counts(score: np.ndarray, label: np.ndarray, star: np.ndarray) -> dict:
    """What one tool did on one frame, from which all scores follow.

    Args:
        score: packed log odds of a hit, as from :func:`pack`.
        label: labels of the pixels.
        star: pixels with the light of a star, where a flag costs photometry.

    Returns:
        Histograms of the score for hit, clean and star pixels and for the best pixel of
        each hit, and the number of groups of flagged pixels that touch no hit.
    """
    hit, clean = label == 1, label == 0
    level = score.astype(np.int16) + 128
    hits, count = ndi.label(hit, TOUCHING)
    best = ndi.maximum(level, hits, np.arange(1, count + 1)) if count else []
    groups, number = ndi.label(score > 0, TOUCHING)
    near_hit = ndi.binary_dilation(label > 0, TOUCHING)
    explained = np.zeros(number + 1, bool)
    explained[np.unique(groups[near_hit])] = True

    def histogram(values) -> list[int]:
        values = np.asarray(values, dtype=np.int64)
        return np.bincount(values, minlength=LEVELS).tolist()

    return {
        "hit": histogram(level[hit]),
        "clean": histogram(level[clean]),
        "star": histogram(level[star & ~hit]),
        "hits": histogram(best),
        "false_groups": int(number - explained[1:].sum()),
    }


def pixel_scores(frames: list[dict]) -> dict:
    """Scores over all frames of a camera, from their :func:`pixel_counts`.

    ``found`` is the share of the hit pixels that are flagged, ``pure`` the share of the
    flagged pixels that are hit. Tools that give a mask have only the two numbers at their
    default threshold. For the others the whole curve is known, so they are compared where
    each finds the same share, or where each is as pure as the others.
    """
    total = {
        name: np.sum([frame[name] for frame in frames], 0)
        for name in ("hit", "clean", "star", "hits")
    }
    pixels = {name: max(int(counts.sum()), 1) for name, counts in total.items()}
    above = {name: counts[::-1].cumsum()[::-1] for name, counts in total.items()}
    found = above["hit"] / pixels["hit"]
    pure = above["hit"] / np.maximum(above["hit"] + above["clean"], 1)
    judged = pixels["hit"] + pixels["clean"]
    default = 129  # the first bin above even odds
    result = {
        "frames": len(frames),
        "judged_pixels": judged,
        "hit_pixels": int(total["hit"].sum()),
        "hits": int(total["hits"].sum()),
        "star_pixels": int(total["star"].sum()),
        "found": float(found[default]),
        "pure": float(pure[default]),
        "hits_found": float(above["hits"][default] / pixels["hits"]),
        "star_pixels_flagged": int(above["star"][default]),
        "false_groups_per_million_pixels": 1e6
        * sum(frame["false_groups"] for frame in frames)
        / judged,
    }
    ranked = np.count_nonzero(total["hit"] + total["clean"]) > 3
    for share in (0.90, 0.95):
        enough = np.flatnonzero(found[1:] >= share) + 1
        good = np.flatnonzero((pure[1:] >= share) & (above["hit"][1:] > 0)) + 1
        name = f"{round(100 * share)}"
        result[f"pure_at_{name}_found"] = (
            float(pure[enough[-1]]) if ranked and len(enough) else None
        )
        result[f"found_at_{name}_pure"] = (
            float(found[good[0]]) if ranked and len(good) else None
        )
    return result


def inside(line, shape) -> tuple[float, float, float, float] | None:
    """The part of a line ``(x0, y0, x1, y1, ...)`` inside an image, or ``None``."""
    x0, y0, x1, y1 = (float(v) for v in line[:4])
    low, high = 0.0, 1.0
    for start, change, size in (
        (x0, x1 - x0, shape[1]),
        (y0, y1 - y0, shape[0]),
    ):
        if abs(change) < 1e-9:
            if not 0 <= start <= size - 1:
                return None
            continue
        a, b = sorted((-start / change, (size - 1 - start) / change))
        low, high = max(low, a), min(high, b)
    if low >= high:
        return None
    return (
        x0 + low * (x1 - x0),
        y0 + low * (y1 - y0),
        x0 + high * (x1 - x0),
        y0 + high * (y1 - y0),
    )


def along(line, step: float = 2.0) -> np.ndarray:
    """Points ``(N, 2)`` along a line, as x and y."""
    x0, y0, x1, y1 = line[:4]
    count = max(int(math.hypot(x1 - x0, y1 - y0) / step), 1) + 1
    t = np.linspace(0, 1, count)
    return np.stack((x0 + t * (x1 - x0), y0 + t * (y1 - y0)), 1)


def distance(points: np.ndarray, lines) -> np.ndarray:
    """Distance of each point to the nearest of the lines, which end where they end."""
    nearest = np.full(len(points), np.inf)
    for x0, y0, x1, y1, *_ in lines:
        run = np.array([x1 - x0, y1 - y0])
        t = ((points - (x0, y0)) @ run) / max(float(run @ run), 1e-9)
        foot = np.array([x0, y0]) + np.clip(t, 0, 1)[:, None] * run
        nearest = np.minimum(nearest, np.hypot(*(points - foot).T))
    return nearest


def pieces(mask: np.ndarray) -> list[tuple[float, float, float, float]]:
    """Connected pieces of a mask longer than ``LONG``, each as the line along it."""
    labels, _ = ndi.label(mask, TOUCHING)
    lines = []
    for number, box in enumerate(ndi.find_objects(labels), 1):
        if math.hypot(*(side.stop - side.start for side in box)) < LONG:
            continue
        y, x = np.nonzero(labels[box] == number)
        y, x = y + box[0].start, x + box[1].start
        centre = np.array([x.mean(), y.mean()])
        away = np.stack((x, y), 1) - centre
        axis = np.linalg.eigh(np.cov(away.T))[1][:, -1]
        reach = away @ axis
        ends = centre + reach.min() * axis, centre + reach.max() * axis
        lines.append((*map(float, ends[0]), *map(float, ends[1])))
    return lines


def trail_counts(
    mask: np.ndarray, lines: list | None, trails: list, unsure: list = ()
) -> dict:
    """What one tool did on one frame with labelled trails.

    Args:
        mask: the pixels that the tool marks.
        lines: its lines ``(x0, y0, x1, y1, strength)``, or ``None`` if it gives a mask only.
        trails: the labelled ones, ``(x0, y0, x1, y1, ...)``.
        unsure: lines that a tool may mark or not.

    Returns:
        For each labelled piece inside the frame the share of its centre line that is
        marked, and the strength of the weakest line that is needed to cover half of it
        (``None`` if all of them do not), the lines of the tool that match no label, and the
        number of pixels that it marks far from all trails.
    """
    trails = [part for trail in trails if (part := inside(trail, mask.shape))]
    given = pieces(mask) if lines is None else lines
    given = [
        (*part, *line[4:5]) for line in given if (part := inside(line, mask.shape))
    ]
    marked = np.argwhere(mask)[:, ::-1].astype(float)
    # The distance of every pixel to the nearest marked one.
    reach = ndi.distance_transform_edt(~mask) if trails and len(marked) else None
    shares = []
    for trail in trails:
        points = along(trail)
        covered = distance(points, given) <= NEAR
        if reach is not None:
            x, y = np.round(points).astype(int).T
            covered |= reach[y, x] <= NEAR
        shares.append(float(covered.mean()))
    known = [*trails, *unsure]
    unmatched = [
        line for line in given if (distance(along(line), known) > FAR).mean() > 0.5
    ]
    far = int((distance(marked, known) > FAR).sum())
    return {
        "covered": shares,
        "strengths": [_strength(trail, given) for trail in trails],
        "unmatched": unmatched,
        "pixels_off_trails": far,
        "pixels": int(mask.size),
    }


def _strength(trail, lines: list) -> float | None:
    """The strength of the weakest line that is needed to cover half of a trail, beginning
    with the strongest."""
    points = along(trail)
    covered = np.zeros(len(points), bool)
    for line in sorted((q for q in lines if len(q) > 4), key=lambda q: -q[4]):
        covered |= distance(points, [line]) <= NEAR
        if covered.mean() >= 0.5:
            return line[4]
    return None


def found_when_strict(frames: list[dict], rate: float = 0.1) -> int:
    """The pieces that a tool finds if its threshold is so high that no more than ``rate``
    lines per frame match no label. Its lines must hold what its threshold cuts."""
    wrong = sorted((q[4] for frame in frames for q in frame["unmatched"]), reverse=True)
    allowed = int(rate * len(frames))
    limit = wrong[allowed] if len(wrong) > allowed else -math.inf
    strengths = [value for frame in frames for value in frame["strengths"]]
    return sum(value is not None and value > limit for value in strengths)


def trail_scores(frames: list[dict]) -> dict:
    """Scores over all frames, from their :func:`trail_counts`. A piece is found when at
    least half of its centre line is marked."""
    shares = [share for frame in frames for share in frame["covered"]]
    return {
        "frames": len(frames),
        "trails": len(shares),
        "trails_found": sum(share >= 0.5 for share in shares),
        "unmatched_lines": sum(len(frame["unmatched"]) for frame in frames),
        "frames_with_unmatched_lines": sum(
            bool(frame["unmatched"]) for frame in frames
        ),
        "masked_off_trails": sum(frame["pixels_off_trails"] for frame in frames)
        / max(sum(frame["pixels"] for frame in frames), 1),
    }
