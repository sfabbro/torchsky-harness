"""Public ramps of JWST, Hubble and Roman, from the files to groups in electrons.

The lists in ``campaigns/ramps``:

- ``exposures.json``: exposures of JWST. Each has three integrations or more of the same sky, so
  that each can be judged by the others.
- ``hubble.json``: three equal exposures of WFC3's infrared detector, taken for the integrations of
  one.
- ``roman.json``: exposures that the Roman team simulated. Their files say where a hit fell.

The files stay outside Git: :func:`stage` fetches them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks._asdf_rows import RemoteAsdf
from benchmarks._defect_data import _alone, fetch

CAMPAIGN = Path(__file__).resolve().parents[1] / "campaigns" / "ramps"
MAST = "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/"
CRDS = "https://jwst-crds.stsci.edu/unchecked_get/references/jwst/"
HUBBLE = "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:HST/product/"
HUBBLE_CRDS = "https://hst-crds.stsci.edu/unchecked_get/references/hst/"
ROMAN = "https://stpubdata.s3.amazonaws.com/roman/nexus/soc_simulations/"
ROMAN_CRDS = "https://roman-crds.stsci.edu/unchecked_get/references/roman/"
TELESCOPES = {"jwst": "exposures", "hubble": "hubble", "roman": "roman"}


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
        hits: ``(K, N, H, W)`` groups in which the file has a hit, if it says so.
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
    hits: torch.Tensor | None = None

    @property
    def telescope(self) -> str:
        return self.entry.get("telescope", "jwst")

    @property
    def steps(self) -> torch.Tensor:
        """``(K, N - 1, H, W)`` steps between two usable groups."""
        return self.usable[:, 1:] & self.usable[:, :-1]


def manifest(telescopes: tuple[str, ...] = tuple(TELESCOPES)) -> dict[str, dict]:
    """The exposures by name."""
    out = {}
    for telescope in telescopes:
        text = (CAMPAIGN / f"{TELESCOPES[telescope]}.json").read_text()
        out |= {entry["name"]: entry for entry in json.loads(text)}
    return out


def _urls(entry: dict) -> tuple[dict[str, str], dict[str, str]]:
    """The files of an exposure, and the reference files that others need as well."""
    telescope = entry.get("telescope", "jwst")
    if telescope == "hubble":
        raw = {f"{name}_ima.fits": HUBBLE for name in entry["exposures"]}
        return raw, {entry["flat"]: HUBBLE_CRDS} if entry["flat"] else {}
    if telescope == "roman":
        folder = f"{ROMAN}{entry['program']}/l1/"
        other = dict.fromkeys(entry["references"].values(), ROMAN_CRDS)
        return {f"{entry['name']}_uncal.asdf": folder}, other
    raw = {f"{entry['name']}_uncal.fits": MAST}
    return raw, dict.fromkeys(entry["references"].values(), CRDS)


def _local(file: str, folder: Path) -> Path:
    """Of the files of Roman only some rows are kept."""
    return folder / (f"{file}.npz" if file.endswith(".asdf") else file)


def raw_files(name: str, folder: Path) -> list[Path]:
    """The files that no other exposure needs."""
    return [_local(file, folder) for file in _urls(manifest()[name])[0]]


def stage(name: str, folder: Path) -> list[Path]:
    """Fetch the files of an exposure and its reference files."""
    entry = manifest()[name]
    raw, references = _urls(entry)
    out = []
    for file, place in (raw | references).items():
        path = _local(file, folder)
        with _alone(path):
            if path.suffix == ".npz":
                out.append(_fetch_rows(place + file, path, entry["rows"]))
            else:
                out.append(fetch(place + file, path))
    return out


def _fetch_rows(url: str, path: Path, rows: list[int]) -> Path:
    """Keep some rows of a raw or a reference file of Roman."""
    if path.exists():
        return path
    remote = RemoteAsdf(url)
    tree = remote.tree["roman"]
    if "coeffs" in tree:
        arrays = dict(data=remote.rows(tree["coeffs"], *rows))
    else:
        arrays = dict(data=remote.rows(tree["data"], *rows))
    if "romanisim" in remote.tree:
        arrays["dq"] = remote.rows(remote.tree["romanisim"]["dq"], *rows)
    part = path.with_suffix(".part.npz")
    np.savez(part, **arrays)
    return part.replace(path)


def _read(path: Path, extension: str, rows: slice) -> torch.Tensor:
    import torchfits

    return torchfits.read(str(path), hdu=extension)[..., rows, :]


def load(name: str, folder: Path) -> Ramp:
    """Groups in electrons that grow in a straight line, and which of them can be used."""
    entry = manifest()[name]
    maker = dict(jwst=_load_jwst, hubble=_load_hubble, roman=_load_roman)
    return maker[entry.get("telescope", "jwst")](entry, folder)


def _beside(full: torch.Tensor) -> torch.Tensor:
    """Full wells and their neighbours, on which their charge spills. ``(..., H, W)``"""
    x = full.float().view(-1, 1, *full.shape[-2:])
    return F.max_pool2d(x, 3, 1, 1).view_as(full) > 0


def _load_jwst(entry: dict, folder: Path) -> Ramp:
    """Take off the bias and the reference pixels, find full wells, make the ramps linear."""
    name = entry["name"]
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
    full = _beside((raw >= limit).cummax(1).values)  # a full well stays full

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


def _image(path: Path, hdu: int, header: dict) -> torch.Tensor:
    """An image of WFC3 without its reference pixels. One value may stand for all pixels."""
    import torchfits

    if int(header.get("NAXIS", 0)) == 0:
        return torch.full((1014, 1014), float(header.get("PIXVALUE", 0)))
    return torchfits.read(str(path), hdu=hdu)[5:1019, 5:1019]


def _load_hubble(entry: dict, folder: Path) -> Ramp:
    """The reads that Hubble's pipeline has made linear, as electrons that fell on the pixels.

    Its files have the light since the first read, per second and divided by the flat field, and
    say in which reads the pipeline has a hit (``CRCORR``).
    """
    import torchfits

    flat = torch.ones(1014, 1014)
    if entry["flat"]:
        path = folder / entry["flat"]
        flat = _image(path, 1, torchfits.read_header(str(path), hdu=1)).float()
    groups, flags, times = [], [], []
    for name in entry["exposures"]:
        path = folder / f"{name}_ima.fits"
        top = torchfits.read_header(str(path), hdu=0)
        gain = float(np.mean([float(top[f"ATODGN{a}"]) for a in "ABCD"]))
        reads = []
        for hdu in range(1, 1 + 5 * int(top["NSAMP"]), 5):  # the last read comes first
            header = torchfits.read_header(str(path), hdu=hdu)
            seconds, unit = float(header["SAMPTIME"]), header["BUNIT"].strip()
            scale = {"ELECTRONS/S": flat, "COUNTS/S": gain}[unit]
            image = _image(path, hdu, header).float() * seconds * scale
            quality = torchfits.read_header(str(path), hdu=hdu + 2)
            reads.append((seconds, image, _image(path, hdu + 2, quality).int()))
        reads.sort(key=lambda read: read[0])
        times.append([read[0] for read in reads])
        groups.append(torch.stack([read[1] for read in reads]))
        flags.append(torch.stack([read[2] for read in reads]))
    if np.abs(np.array(times) - times[0]).max() > 1e-3:
        raise ValueError(f"the exposures of {entry['name']} have different reads")
    data, quality = torch.stack(groups), torch.stack(flags)
    always = quality[0, 0]
    for image in quality.flatten(0, 1):
        always = always & image
    good = (always & (4 | 32)) == 0  # bad and unstable pixels
    full = _beside(((quality & 256) > 0).cummax(1).values)
    usable = good & ~full & torch.isfinite(data)
    return Ramp(
        name=entry["name"],
        groups=torch.where(usable, data, 0.0),
        usable=usable,
        # the pipeline's 20 electrons are those of the difference of two reads
        read_noise=torch.full((1014, 1014), 20.0 / 2**0.5),
        reads=tuple((float(t),) for t in times[0]),
        lines="x",
        amplifiers=[(0, 507), (507, 1014)],
        gain=2.35,
        entry=entry | dict(detector="IR"),
        hits=(quality & 8192) > 0,
    )


def _load_roman(entry: dict, folder: Path) -> Ramp:
    """Raw averages of reads, made linear, and the hits that the simulator put in."""
    names = {key: f"{file}.npz" for key, file in entry["references"].items()}
    read = {
        key: torch.from_numpy(np.load(folder / file)["data"])
        for key, file in names.items()
    }
    gain, noise = read["gain"].float(), read["readnoise"].float()
    file = np.load(folder / f"{entry['name']}_uncal.asdf.npz")
    raw = torch.from_numpy(file["data"].astype(np.int32)).float()
    flags = torch.from_numpy(file["dq"])
    many = torch.tensor([len(reads) > 1 for reads in entry["read_pattern"]])
    full = (raw >= read["saturation"]).cummax(0).values
    # an average in which the pixel fills up half way is too low, and still below the limit
    full[:-1] |= full[1:] & many[:-1, None, None]
    full = _beside(full)
    curve = read["linearity"].float()
    linear = curve[-1].expand_as(raw).clone()
    for term in reversed(curve[:-1]):
        linear = linear * raw + term
    good = torch.isfinite(gain) & (gain > 0) & torch.isfinite(noise) & (noise > 0)
    good &= torch.isfinite(linear).all(0) & (curve[1] != 0)
    # the last ones have no correction to a straight line
    usable = good & ~full & ((flags[0] >> 20) & 1 == 0)
    return Ramp(
        name=entry["name"],
        groups=torch.where(usable, linear * gain, 0.0)[None],
        usable=usable[None],
        read_noise=torch.where(good, noise * gain, 100.0),
        reads=tuple(
            tuple(entry["frame_time"] * read for read in reads)
            for reads in entry["read_pattern"]
        ),
        lines="x",
        amplifiers=[(a, a + 128) for a in range(0, 4096, 128)],
        gain=float(gain[good].median()),
        entry=entry,
        hits=((flags & 4) > 0)[None],
    )
