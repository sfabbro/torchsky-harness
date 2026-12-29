"""Public ramps of JWST, from the raw reads to groups in electrons.

``campaigns/ramps/exposures.json`` lists exposures of which each has three integrations or
more of the same sky, so that each can be judged by the others. The files stay outside Git:
:func:`stage` fetches them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks._defect_data import _alone, fetch

CAMPAIGN = Path(__file__).resolve().parents[1] / "campaigns" / "ramps"
MAST = "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/"
CRDS = "https://jwst-crds.stsci.edu/unchecked_get/references/jwst/"


@dataclass(frozen=True, eq=False)
class Ramp:
    """Some rows of one detector.

    Args:
        name: that of the file.
        groups: ``(K, N, H, W)`` electrons, without bias and linear, not fitted.
        usable: ``(K, N, H, W)`` groups that a method may use.
        read_noise: ``(H, W)`` electrons, of one read.
        reads: for each group the times of its reads in seconds.
        lines: the axis along which the detector is read, ``"x"`` or ``"y"``.
        amplifiers: first and last-plus-one place of each, across the lines.
        gain: electrons per unit of the raw data.
        entry: the entry of the list.
    """

    name: str
    groups: torch.Tensor
    usable: torch.Tensor
    read_noise: torch.Tensor
    reads: tuple[tuple[float, ...], ...]
    lines: str
    amplifiers: list[tuple[int, int]]
    gain: float
    entry: dict

    @property
    def steps(self) -> torch.Tensor:
        """``(K, N - 1, H, W)`` steps between two usable groups."""
        return self.usable[:, 1:] & self.usable[:, :-1]


def manifest() -> dict[str, dict]:
    """The exposures by name."""
    entries = json.loads((CAMPAIGN / "exposures.json").read_text())
    return {entry["name"]: entry for entry in entries}


def stage(name: str, folder: Path) -> list[Path]:
    """Fetch the raw file of an exposure and its reference files."""
    urls = {f"{name}_uncal.fits": MAST}
    urls |= {file: CRDS for file in manifest()[name]["references"].values()}
    out = []
    for file, place in urls.items():
        path = folder / file
        with _alone(path):
            out.append(fetch(place + file, path))
    return out


def _read(path: Path, extension: str, rows: slice) -> torch.Tensor:
    import torchfits

    return torchfits.read(str(path), hdu=extension)[..., rows, :]


def load(name: str, folder: Path) -> Ramp:
    """Take off the bias and the reference pixels, find full wells, make the ramps linear."""
    entry = manifest()[name]
    files = {key: folder / file for key, file in entry["references"].items()}
    first, last = entry["rows"]
    rows, edges = slice(first, last), (slice(0, 4), slice(-4, None))
    whole = _read(folder / f"{name}_uncal.fits", "SCI", slice(None)).float()
    raw = whole[..., rows, :].clone()
    count, groups, height, width = raw.shape

    good = torch.ones(height, width, dtype=torch.bool)
    for key in ("mask", "linear", "superb"):
        if key in files:
            flags = _read(files[key], "DQ", rows).view(height, width)
            good &= (flags.long() & 1) == 0
    limit = _read(files["satura"], "SCI", rows).float()
    limit = torch.where(torch.isfinite(limit) & (limit > 0), limit, torch.inf)
    # a full well stays full, and its charge spills on its neighbours
    full = (raw >= limit).cummax(1).values.float().view(-1, 1, height, width)
    full = F.max_pool2d(full, 3, 1, 1).view_as(raw) > 0

    data = raw
    if "superb" in files:
        data = raw - torch.nan_to_num(_read(files["superb"], "SCI", rows).float())
        if entry["fast_axis"] in (1, -1):
            # amplifiers side by side: reference rows below and above, odd and even columns
            bias = [torch.nan_to_num(_read(files["superb"], "SCI", e)) for e in edges]
            ends = torch.cat([whole[..., e, :] - b for e, b in zip(edges, bias)], -2)
            for at in range(0, width, 512):
                for odd in (0, 1):
                    column = slice(at + odd, at + 512, 2)
                    level = ends[..., column].flatten(-2).median(-1).values
                    data[..., column] -= level[..., None, None]
    del whole
    curve = torch.nan_to_num(_read(files["linear"], "COEFFS", rows).float())
    linear = curve[-1].expand_as(data).clone()
    for term in reversed(curve[:-1]):
        linear = linear * data + term
    gain = _read(files["gain"], "SCI", rows).float()
    good &= torch.isfinite(gain) & (gain > 0)
    gain = torch.where(good, gain, 1.0)
    # the file has the noise of the difference of two reads
    noise = torch.nan_to_num(_read(files["readno"], "SCI", rows).float(), nan=100.0)
    noise = noise * gain / 2**0.5
    data = linear * gain
    usable = good & ~full & torch.isfinite(data)
    if entry["detector"].startswith("MIR"):
        # as the pipeline: the first and the last group, and the first four after a reset
        usable[:, 0] = usable[:, -1] = False
        usable[1:, :4] = False

    across = height if abs(entry["fast_axis"]) == 2 else width
    offset = first % 512 if abs(entry["fast_axis"]) == 2 else 0
    cuts = sorted({0, across, *range(-offset % 512, across, 512)})
    if entry["detector"].startswith("MIR"):
        cuts = [0, across]
    each, time = entry["reads"] + entry["skipped"], entry["read_time"]
    return Ramp(
        name=name,
        groups=torch.where(usable, data, 0.0),
        usable=usable,
        read_noise=noise,
        reads=tuple(
            tuple(time * (g * each + k + 1) for k in range(entry["reads"]))
            for g in range(groups)
        ),
        lines="y" if abs(entry["fast_axis"]) == 2 else "x",
        amplifiers=[(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b - a > 16],
        gain=float(gain[good].median()),
        entry=entry,
    )
