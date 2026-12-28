"""Public frames with labelled cosmic rays and labelled trails.

``campaigns/defects/frames.json`` lists the frames and where they come from. The labels lie
beside it, except those that come with the frames of Las Cumbres Observatory. The frames
themselves stay outside Git: :func:`stage` fetches them. To some exposures the hits of dark
frames of the same detector are added, see :func:`_with_hits`.
"""

from __future__ import annotations

import contextlib
import csv
import fcntl
import io
import json
import math
import os
import subprocess
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

import numpy as np
from scipy import ndimage as ndi

CAMPAIGN = Path(__file__).resolve().parents[1] / "campaigns" / "defects"
CADC = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/raven/files/cadc:CFHT/"
ESO = "https://dataportal.eso.org/dataPortal/file/"
LCO = "https://zenodo.org/api/records/5034763/files/LCO_CR_dataset.zip/content"
MEERLICHT = "https://zenodo.org/api/records/11642424/files/Processed.zip/content"
MAST = "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:HST/product/"
AGENT = {"User-Agent": "python-urllib"}
# The part of a MegaCam detector that sees the sky, and its two amplifiers.
MEGACAM = slice(0, 4612), slice(32, 2080)
MEGACAM_AMPLIFIERS = ((0, 1024), (1024, 2048))
# That of OmegaCAM starts at another row on half of its detectors. The columns before it
# show the bias.
OMEGACAM_SHAPE, OMEGACAM_BIAS = (4100, 2048), slice(5, 40)
# Raw frames of three more cameras of ESO: the rows and columns that see the sky, those that
# show the bias, and the amplifiers.
ESO_CAMERAS = {
    "FORS2": (
        (slice(5, 1029), slice(0, 2048)),
        (np.r_[0:4, 1030:1034], slice(None)),
        ((0, 1024), (1024, 2048)),
    ),
    "VIMOS": (
        (slice(None), slice(50, 2098)),
        (slice(None), slice(2110, 2145)),
        ((0, 2048),),
    ),
    "WFI": (
        (slice(0, 4098), slice(48, 2094)),
        (slice(0, 4090), slice(2100, 2138)),
        ((0, 2046),),
    ),
}
# Electrons per unit of the eight detectors of WFI, measured from pairs of flats, because
# half of the headers say 0, and the read noise, which none of them tells.
WFI_GAINS, WFI_READ_NOISE = (1.92, 1.97, 2.23, 2.62, 1.96, 2.11, 2.17, 2.15), 5.0
# An image of MeerLICHT has 10560 x 10560 pixels. The tools get a window as large as a CCD.
MEERLICHT_SHAPE = 4096, 2048
# Electrons from which a well of Hubble's two CCD cameras counts as full, and the part of a
# chip, inside one amplifier, whose cosmic rays are labelled.
HUBBLE_FULL = {"ACS": 76000.0, "WFC3": 62000.0}
HUBBLE_WINDOW = 1024, 2048
# The labels of Las Cumbres leave out ("ignore") with these reasons, one bit each.
SOURCE, HOT_PIXEL = 4, 8


@dataclass(frozen=True, eq=False)
class Frame:
    """One detector, its labels, and what a tool may know of it.

    Args:
        name: set and name, ``megacam/844489p_04``.
        image: ``(H, W)`` data with the sky on, single precision.
        gain: electrons per unit of the data.
        read_noise: in electrons.
        full: value from which a well counts as full.
        amplifiers: first and last-plus-one column of each.
        label: 0 clean, 1 cosmic ray, 2 not sure, 3 not judged.
        star: pixels with the light of a star.
        trails: labelled trails, ``(x0, y0, x1, y1, fwhm, signal to noise)``.
        unsure: lines that may be marked or not, such as stray light.
    """

    name: str
    image: np.ndarray
    gain: float
    read_noise: float
    full: float
    amplifiers: tuple[tuple[int, int], ...]
    label: np.ndarray | None = None
    star: np.ndarray | None = None
    trails: list[tuple[float, ...]] = field(default_factory=list)
    unsure: list[tuple[float, ...]] = field(default_factory=list)


def manifest() -> dict:
    """The sets of frames by name."""
    return json.loads((CAMPAIGN / "frames.json").read_text())


def names(which: str) -> list[str]:
    """The frames of a set."""
    return [f"{which}/{name}" for name in manifest()[which]["frames"]]


@contextlib.contextmanager
def _alone(path: Path):
    """Keep other processes that want the same file waiting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def fetch(url: str, path: Path, tries: int = 4) -> Path:
    """Download a file unless it is there."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers=AGENT)
            with urllib.request.urlopen(request, timeout=300) as answer:
                with part.open("wb") as stream:
                    while block := answer.read(1 << 20):
                        stream.write(block)
            return part.replace(path)
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


def _unpack(path: Path) -> Path:
    """ESO sends its older raw frames in the format of Unix ``compress``."""
    with path.open("rb") as stream:
        if stream.read(2) != b"\x1f\x9d":
            return path
    part = path.with_name(path.name + ".part")
    with path.open("rb") as packed, part.open("wb") as plain:
        subprocess.run(["gzip", "-dc"], stdin=packed, stdout=plain, check=True)
    return part.replace(path)


class _Remote(io.RawIOBase):
    """A file on a server that is read by ranges, so that single members of a large zip can
    be had without the rest."""

    def __init__(self, url: str) -> None:
        self.url, self.place = url, 0
        request = urllib.request.Request(url, headers={**AGENT, "Range": "bytes=0-0"})
        with urllib.request.urlopen(request, timeout=60) as answer:
            self.size = int(answer.headers["Content-Range"].split("/")[1])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        self.place = offset + (0, self.place, self.size)[whence]
        return self.place

    def tell(self) -> int:
        return self.place

    def readinto(self, buffer) -> int:
        last = min(self.place + len(buffer), self.size) - 1
        if last < self.place:
            return 0
        span = {"Range": f"bytes={self.place}-{last}"}
        for attempt in range(6):
            try:
                request = urllib.request.Request(self.url, headers={**AGENT, **span})
                with urllib.request.urlopen(request, timeout=150) as answer:
                    data = answer.read()
                break
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(3 * (attempt + 1))
        buffer[: len(data)] = data
        self.place += len(data)
        return len(data)


def _extension(url: str, path: Path, number: int) -> None:
    """Fetch the first header of a FITS file and one of its extensions, as a file of their
    own. A chip of Hubble is a fifth of its file."""
    if path.exists():
        return
    with io.BufferedReader(_Remote(url), 1 << 17) as remote:
        start, kept = 0, b""
        for hdu in range(number + 1):
            cards, stop = {}, start
            while "END" not in cards:
                remote.seek(stop)
                block = remote.read(2880).decode("ascii")
                stop += 2880
                for card in (block[k : k + 80] for k in range(0, 2880, 80)):
                    cards.setdefault(card[:8].strip(), card[10:].split("/")[0].strip())
            axes = [int(cards[f"NAXIS{k + 1}"]) for k in range(int(cards["NAXIS"]))]
            size = abs(int(cards["BITPIX"])) // 8 * math.prod(axes) if axes else 0
            stop += (size + int(cards.get("PCOUNT", 0)) + 2879) // 2880 * 2880
            if hdu in (0, number):
                remote.seek(start)
                kept += remote.read(stop - start)
            start = stop
    part = path.with_name(path.name + ".part")
    part.write_bytes(kept)
    part.replace(path)


def _raw(exposure: str, folder: Path) -> Path:
    """Where a raw frame of FORS2, VIMOS or WFI lies."""
    return folder / "eso" / f"{exposure}.fits"


def _place(name: str, folder: Path) -> Path:
    """Where the file of a frame lies."""
    which, key = name.split("/")
    entry = manifest()[which]["frames"][key]
    if which.startswith("darks-"):
        return _raw(entry["exposure"], folder)
    if which == "lco":
        return folder / which / entry["file"]
    if which == "trails-meerlicht":
        return folder / "meerlicht" / f"{key}.png"
    if which.endswith(("acs", "uvis")):
        return folder / "hubble" / f"{entry['exposure']}_{entry['extension']}.fits"
    if entry["exposure"].startswith("OMEGA"):
        return folder / "omegacam" / f"{entry['exposure']}.fits.fz"
    return folder / "megacam" / f"{key}.fits.fz"


def _members(missing: dict[str, Path]) -> None:
    """Fetch files out of the archive of Las Cumbres, each to its path."""
    if not missing:
        return
    with zipfile.ZipFile(io.BufferedReader(_Remote(LCO), 1 << 20)) as archive:
        for member in archive.infolist():
            path = missing.get(member.filename.rsplit("/", 1)[-1])
            if path is not None:
                part = path.with_name(path.name + ".part")
                part.write_bytes(archive.read(member))
                part.replace(path)


def _window(path: Path, entry: dict) -> None:
    """Fetch an image out of the archive of MeerLICHT, and keep the window that its entry
    names."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    with zipfile.ZipFile(io.BufferedReader(_Remote(MEERLICHT), 1 << 20)) as archive:
        packed = archive.read(f"Processed/{entry['exposure']}.fits_full.png")
    height, width = MEERLICHT_SHAPE
    first, left = entry["row"], entry["column"]
    part = path.with_name(path.name + ".part")
    with Image.open(io.BytesIO(packed)) as whole:
        window = whole.crop((left, first, left + width, first + height))
        window.save(part, format="PNG")
    part.replace(path)


def stage(which: str, folder: Path, keep=None) -> list[Path]:
    """Fetch the frames of a set into a folder. Several processes may do so at once.

    Args:
        which: name of the set.
        folder: where to put them.
        keep: names of frames; all if not given.

    Returns:
        Their paths.
    """
    entries = manifest()[which]["frames"]
    wanted = [n for n in names(which) if keep is None or n in keep]
    paths = {name: _place(name, folder) for name in wanted}
    if which == "lco":
        with _alone(folder / which / "members"):
            _members({p.name: p for p in paths.values() if not p.exists()})
        return list(paths.values())
    if which == "trails-meerlicht":
        entry = {path: entries[name.split("/")[1]] for name, path in paths.items()}
        with _alone(folder / "meerlicht" / "windows"), ThreadPoolExecutor(6) as pool:
            missing = [path for path in entry if not path.exists()]
            list(pool.map(lambda path: _window(path, entry[path]), missing))
        return list(paths.values())
    if which.endswith(("acs", "uvis")):
        chips = {path: entries[name.split("/")[1]] for name, path in paths.items()}

        def chip(path: Path) -> None:
            entry = chips[path]
            url = f"{MAST}{entry['exposure']}_flc.fits"
            _extension(url, path, entry["extension"])

        with _alone(folder / "hubble" / "chips"), ThreadPoolExecutor(6) as pool:
            list(pool.map(chip, chips))
        return list(paths.values())
    if which.startswith("darks-"):
        flats = manifest()[which]["flats"]
        need = {entries[name.split("/")[1]]["flat"] for name in wanted}
        files = {_raw(e, folder): e for flat in sorted(need) for e in flats[flat]}
        files |= {p: entries[n.split("/")[1]]["exposure"] for n, p in paths.items()}
        for path, exposure in files.items():
            with _alone(path):
                _unpack(fetch(ESO + exposure, path))
        return list(paths.values())
    for name, path in paths.items():
        entry = entries[name.split("/")[1]]
        with _alone(path):
            if entry["exposure"].startswith("OMEGA"):
                _unpack(fetch(ESO + entry["exposure"], path))
            else:
                cut = quote(f"[{entry['extension']}]")
                fetch(f"{CADC}{entry['exposure']}.fits.fz?SUB={cut}", path)
    return list(paths.values())


def load(name: str, folder: Path) -> Frame:
    """One frame with its labels, from a folder that :func:`stage` has filled."""
    which, key = name.split("/")
    entry = manifest()[which]["frames"][key]
    path = str(_place(name, folder))
    if which == "lco":
        return _las_cumbres(name, path, entry["frame"])
    if which == "trails-meerlicht":
        return _meerlicht(name, path, (entry["column"], entry["row"]))
    if which.endswith(("acs", "uvis")):
        return _hubble(name, path, entry.get("row"), entry.get("column"))
    if which.startswith("darks-"):
        flats = [_raw(e, folder) for e in manifest()[which]["flats"][entry["flat"]]]
        return _with_hits(name, path, entry["extension"], flats)
    if entry["exposure"].startswith("OMEGA"):
        return _omegacam(name, path, entry["extension"])
    return _megacam(name, path)


def _labels(name: str, shape, corner: tuple[int, int]) -> dict:
    """The labels of a detector whose first pixel is the ``corner`` (column, row) of the
    file: those of its pixels, or its trails."""
    which, key = name.split("/")
    if which.startswith("trails"):
        entry = manifest()[which]["frames"][key]
        return _trails(which, entry["exposure"], entry["extension"], corner)
    path = CAMPAIGN / "labels" / f"{name.replace('/', '_')}.npz"
    with np.load(path) as file:
        star = np.unpackbits(file["star"], axis=1, count=shape[1]).astype(bool)
        return {"label": file["label"], "star": star}


def _megacam(name: str, path: str) -> Frame:
    import torchfits

    header = torchfits.read_header(path, hdu=1)
    image = torchfits.read(path, hdu=1).float()[MEGACAM].contiguous().numpy()
    return Frame(
        name,
        image,
        gain=float(header.get("GAIN", 1.6)),
        read_noise=float(header.get("RDNOISE", 5)),
        full=0.95 * float(header.get("SATURATE", 65000)),
        amplifiers=MEGACAM_AMPLIFIERS,
        **_labels(name, image.shape, (MEGACAM[1].start, 0)),
    )


def _omegacam(name: str, path: str, number: int) -> Frame:
    import torchfits

    header = torchfits.read_header(path, hdu=number)
    raw = torchfits.read(path, hdu=number).float().numpy()
    bias = np.median(raw[:, OMEGACAM_BIAS])
    left, first = 48, 100 * ((number - 1) // 8 % 2)
    height, width = OMEGACAM_SHAPE
    image = raw[first : first + height, left : left + width] - bias
    return Frame(
        name,
        np.ascontiguousarray(image),
        gain=float(header["ESO DET OUT1 CONAD"]),
        read_noise=float(header.get("ESO DET OUT1 RON") or 5),
        full=60000.0 - float(bias),
        amplifiers=((0, width),),
        **_labels(name, image.shape, (left, first)),
    )


def _electrons(path: Path | str, number: int) -> tuple[np.ndarray, float, float]:
    """The part of a raw frame of FORS2, VIMOS or WFI that sees the sky, in electrons and
    without its bias, with the gain and the read noise of the detector."""
    import torchfits

    camera = Path(path).name.split(".")[0]
    sky, bias, amplifiers = ESO_CAMERAS[camera]
    if camera == "WFI":
        gain, noise = WFI_GAINS[number - 1], WFI_READ_NOISE
    else:
        header = torchfits.read_header(str(path), hdu=number)
        gain, noise = (float(header[f"ESO DET OUT1 {k}"]) for k in ("CONAD", "RON"))
    raw = torchfits.read(str(path), hdu=number).float().numpy()
    dark = raw[bias]
    halves = [raw[:, a:b] - np.median(dark[:, a:b]) for a, b in amplifiers]
    whole = np.concatenate(halves, 1) if len(halves) > 1 else raw - np.median(dark)
    return whole[sky] * gain, gain, noise


def _with_hits(name: str, path: str, number: int, flats: list[Path]) -> Frame:
    """An exposure of the sky with the hits of a dark frame of the same detector. The charge
    of the hits comes with the labels. Both go through the flat field, the median of some
    exposures of the bright sky."""
    electrons, gain, noise = _electrons(path, number)
    bright = [_electrons(flat, number)[0] for flat in flats]
    flat = np.median(np.stack([one / np.median(one) for one in bright]), 0)
    with np.load(CAMPAIGN / "labels" / f"{name.replace('/', '_')}.npz") as file:
        electrons.flat[file["place"]] += file["charge"]
    return Frame(
        name,
        np.ascontiguousarray(electrons / np.maximum(flat, 0.3) / gain, np.float32),
        gain=gain,
        read_noise=noise,
        full=0.95 * 64000.0,
        amplifiers=ESO_CAMERAS[Path(path).name.split(".")[0]][2],
        **_labels(name, electrons.shape, (0, 0)),
    )


def _las_cumbres(name: str, path: str, number: int) -> Frame:
    """One of the exposures of a file of the Las Cumbres set, which come aligned: first the
    images, then their cosmic rays, then what is to be ignored and why."""
    import torchfits

    header = torchfits.read_header(path, hdu=number)

    def read(hdu: int) -> np.ndarray:
        return torchfits.read(path, hdu=hdu).numpy()

    images = np.stack([read(k) for k in (1, 2, 3)]).astype(np.float32)
    rays, ignored = read(5 + number), read(8 + number).astype(int)
    image = images[number - 1]
    gain = float(header["GAIN"])
    steps = np.abs(np.diff(image, axis=1))
    sky = 1.4826 / math.sqrt(2) * float(np.median(steps))  # noise of the sky
    label = np.where(ignored > 0, 3, rays > 0).astype(np.uint8)
    # The pixels round a hit, or round a hot pixel that the authors ignore, hold a little of
    # its charge. They call these clean, we call them not sure, as in the other sets.
    core = (rays > 0) | ((ignored & HOT_PIXEL) > 0)
    label[(label == 0) & ndi.binary_dilation(core, np.ones((3, 3)))] = 2
    # Stars show on all exposures alike.
    level = images - np.median(images, axis=(1, 2), keepdims=True)
    typical, here = np.median(level, 0), level[number - 1]
    noise = sky**2 + np.clip(typical, 0, None) / gain + (0.1 * typical) ** 2
    star = (ignored == SOURCE) & (typical > 8 * sky)
    star &= np.abs(here - typical) < 3 * np.sqrt(noise)
    return Frame(
        name,
        image,
        gain=gain,
        read_noise=float(header["RDNOISE"]),
        full=0.95 * float(header["SATURATE"]),
        amplifiers=((0, image.shape[1]),),
        label=label,
        star=star,
    )


def _meerlicht(name: str, path: str, corner: tuple[int, int]) -> Frame:
    """A window of an image of MeerLICHT. Its authors took the sky off and stretched the rest
    over 8 bits: one unit of the noise is about 26 levels, and what is brighter than about six
    units has the highest one. A level is about an electron."""
    from PIL import Image

    with Image.open(path) as file:
        image = np.asarray(file, dtype=np.float32)
    return Frame(
        name,
        image,
        gain=1.0,
        read_noise=26.0,
        full=65000.0,  # no well is full in such an image, its bright pixels are cut off
        amplifiers=((0, image.shape[1]),),
        **_labels(name, image.shape, corner),
    )


def _hubble(name: str, path: str, row: int | None, column: int | None) -> Frame:
    """A chip of the Advanced Camera for Surveys or of the Wide Field Camera 3 of Hubble, or
    a window of it: calibrated by the archive, in electrons, with its sky still on."""
    import torchfits

    header = torchfits.read_header(path, hdu=0)
    image = torchfits.read(path, hdu=1).float().numpy()
    half = image.shape[1] // 2
    amplifiers = ((0, half), (half, 2 * half))
    if row is not None and column is not None:
        height, width = HUBBLE_WINDOW
        image = image[row : row + height, column : column + width]
        amplifiers = ((0, width),)
    noise = np.mean([float(header[f"READNSE{amplifier}"]) for amplifier in "ABCD"])
    # The dark current and the flash before the readout are taken off, their noise is not.
    own = torchfits.read_header(path, hdu=1)
    taken = sum(float(own.get(card, 0)) for card in ("MEANDARK", "MEANFLSH"))
    return Frame(
        name,
        np.ascontiguousarray(image),
        gain=1.0,
        read_noise=math.sqrt(noise**2 + taken),
        full=HUBBLE_FULL[header["INSTRUME"].strip()],
        amplifiers=amplifiers,
        **_labels(name, image.shape, (0, 0)),
    )


def _trails(which: str, exposure: str, detector: int, corner: tuple[int, int]) -> dict:
    """The trails that were seen on a detector, in pixels of the cut image."""
    found = {"trail": [], "unsure": []}
    left, first = corner
    with (CAMPAIGN / "trails.csv").open() as stream:
        for row in csv.DictReader(stream):
            place = row["set"], row["exposure"], int(row["ccd"])
            if place != (which, exposure, detector):
                continue
            x0, y0, x1, y1 = (float(row[name]) for name in ("x0", "y0", "x1", "y1"))
            size = float(row["fwhm"] or 5), float(row["snr"] or 0)
            line = x0 - left, y0 - first, x1 - left, y1 - first
            found[row["kind"]].append((*line, *size))
    return {"trails": found["trail"], "unsure": found["unsure"]}


def default_folder() -> Path:
    """Where the frames are kept if no folder is given."""
    root = os.environ.get("TORCHSKY_DEFECT_FRAMES", "~/.cache/torchsky-harness/defects")
    return Path(root).expanduser()
