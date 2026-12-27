"""Euclid, which maps a third of the sky from space: where the public exposures of its first data release and their blurs
are, how to open the part of one that shows a field, and the fields of a test.

An exposure is a file of several gigabytes with an image, its noise and its flags for every detector. Only the rows of
the detectors that lie on a field are fetched, and kept as a small file of the same form.

usage: euclid.py OUT.json
writes the fields: the middles of the 192 pixels of a division of the sky by HEALPix that the release covers in all four
filters, and those of its three deep fields. No other choice is made, and none of them is for training.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import torch
import torchfits
from archive import Opened, background, fetch, grow, patiently
from batches import SIDE
from filters import FILTERS
from torch.nn import functional as F
from torchsky.experimental.record import Exposure, Response
from torchsky.experimental.render import PSFModes
from torchsky.sphere.healpix import lonlat_to_xyz, pix2ang
from torchsky.wcs import WCS

ARCHIVE = "https://nasa-irsa-euclid-dr1.s3.us-east-1.amazonaws.com"
SEARCH = "https://irsa.ipac.caltech.edu/SIA"
RELEASE = "dr1"
# the public blur of the visible camera, and of one exposure of the other in each of its filters
BLURS = {
    "VIS": "calproductsDR1/VIS/EUC_VIS_MDL-PSF-000-000000-0000000__20240322T192915.424318Z.psf",
    "Y": "NIR/100/EUC_NIR_W-CAL-PSF-I_Y-100-0_20250618T024817.506005Z.fits",
    "J": "NIR/100/EUC_NIR_W-CAL-PSF-I_J-100-0_20250618T025540.043851Z.fits",
    "H": "NIR/100/EUC_NIR_W-CAL-PSF-I_H-100-0_20250618T025158.651639Z.fits",
}
FINE = {"VIS": 1, "Y": 6, "J": 6, "H": 6}  # values of a blur table per pixel
FINER = 4  # values per pixel to which that of the visible camera is brought
DETECTORS = {"VIS": 144, "NIR": 16}
COSMIC = 16  # the flag of a cosmic ray, which the visible camera has
DEEP = {
    "north": (269.733, 66.018),
    "fornax": (52.932, -28.088),
    "south": (61.241, -48.423),
}
MOST = 16  # exposures of a field in one filter
FAR = 0.6  # degrees from the middle of an exposure to a field that it may see
LEAST = 3
SIZE = 144.0  # arcsec, side of a field
APART = (
    1.5,
    9.0,
)  # degrees from the nearest field of the test to a field for the training
BLOCK, CARD = 2880, 80  # bytes of a FITS file


# ------------------------------------------------------------------ parts of a file
def ask(url: str, span: tuple[int, int] | None = None) -> bytes:
    headers = {"User-Agent": "python-client"}
    if span:
        headers["Range"] = f"bytes={span[0]}-{span[1] - 1}"
    request = urllib.request.Request(url, headers=headers)

    def once() -> bytes:
        with urllib.request.urlopen(request, timeout=120) as answer:
            return answer.read()

    return patiently(once)


def cards(url: str, at: int) -> bytes:
    """The header that starts at a byte of a FITS file, with its padding."""
    raw = b""
    while True:
        raw += ask(url, (at + len(raw), at + len(raw) + 4 * BLOCK))
        for k in range(0, len(raw), CARD):
            if raw[k : k + 8] == b"END     ":
                return raw[: (k // BLOCK + 1) * BLOCK]


def values_of(header: bytes) -> dict:
    """The keywords of a header that hold a number, a word or a truth value."""
    out = {}
    for k in range(0, len(header), CARD):
        card = header[k : k + CARD].decode("ascii", "replace")
        found = re.match(r"(\S+)\s*= +(?:'([^']*)'|([^\s/]+))", card)
        if not found:
            continue
        name, word, rest = found.groups()
        if word is not None:
            out[name] = word.rstrip()
        elif rest in "TF":
            out[name] = rest == "T"
        else:
            out[name] = int(rest) if re.fullmatch(r"[+-]?\d+", rest) else float(rest)
    return out


def length(header: dict) -> int:
    """Bytes of the data behind a header, with their padding."""
    if not header["NAXIS"]:
        return 0
    size = abs(header["BITPIX"]) // 8
    for k in range(header["NAXIS"]):
        size *= header[f"NAXIS{k + 1}"]
    return -(-size // BLOCK) * BLOCK


def observation(file: str) -> int:
    """The number of the observation that an exposure belongs to, by its name. Its four exposures are not turned."""
    return int(file.split("-")[2 if file.startswith("EUC_VIS") else 3])


def address(file: str) -> str:
    folder = "VIS_QUAD" if file.startswith("EUC_VIS") else "NIR"
    return f"{ARCHIVE}/{RELEASE}/{folder}/{observation(file)}/{file}.fits"


def exposure_file(name: str, folder: Path) -> Path:
    """The path of a part of a public exposure, such as ``EUC_NIR_W-CAL-IMAGE_H-100-0_20250618T025126.226953Z[5][320:800]``:
    the detector, counted from zero, and its rows. The three images of the detector are together in one small file."""
    file, detector, first, last = re.fullmatch(
        r"(.+)\[(\d+)\]\[(\d+):(\d+)\]", name
    ).groups()
    detector, first, last = int(detector), int(first), int(last)
    path = folder / f"{name}.fits"
    if path.exists():
        return path
    url, out = address(file), []
    out.append(cards(url, 0))
    if more := length(values_of(out[0])):
        out.append(ask(url, (len(out[0]), len(out[0]) + more)))
    at = sum(map(len, out))
    if detector:  # as many bytes from one detector to the next
        step = 0
        for _ in range(3):
            header = cards(url, at + step)
            step += len(header) + length(values_of(header))
        at += detector * step
    for _ in range(3):
        header = cards(url, at)
        about = values_of(header)
        if about.get("XTENSION") != "IMAGE":
            raise OSError(f"{file} has no detector {detector}")
        row = about["NAXIS1"] * abs(about["BITPIX"]) // 8
        start = at + len(header)
        data = ask(url, (start + first * row, start + last * row))
        # the same header, but for the rows that are left out
        for key, value in (
            ("NAXIS2", last - first),
            ("CRPIX2", about["CRPIX2"] - first),
        ):
            card = next(
                k
                for k in range(0, len(header), CARD)
                if header[k : k + 10] == f"{key:8}= ".encode()
            )
            new = f"{key:8}= {value!r:>20}".ljust(CARD).encode()
            header = header[:card] + new + header[card + CARD :]
        out += [header, data, bytes(-len(data) % BLOCK)]
        at = start + length(about)
    part = path.with_name(path.name + ".part")
    part.write_bytes(b"".join(out))
    part.rename(path)
    return path


# ------------------------------------------------------------------ an exposure
def short(band: str) -> str:
    """``VIS``, ``Y``, ``J`` or ``H``."""
    return band.split()[1]


def turned(file: str) -> bool:
    """Whether a cutout is of a detector that is mounted upside down, as half of those of the infrared camera are."""
    number = int(file.split("[")[1].rstrip("]"))
    return "_NIR_" in file and number % 4 > 1  # DET31, DET41, DET32 and so on


def blur(band: str, folder: Path, turn: bool = False) -> Response:
    """The public blur of a filter, the mean over the detectors, or how those see it that are ``turned``.

    The blur of the infrared camera has three corners, which half of the detectors see upside down. So their tables are
    turned before the mean is taken. The table of one detector alone comes from few stars, and explains the exposures
    less well than the mean does.

    That of the visible camera has one value per pixel, less than its blur needs, and is brought to more by the sum of
    sines and cosines through them."""
    name, tables = short(band), []
    path = folder / BLURS[name].rsplit("/", 1)[1]
    if not path.exists():
        patiently(lambda: fetch(f"{ARCHIVE}/{RELEASE}/{BLURS[name]}", path))
    for k in range(1, torchfits.read_num_hdus(str(path))):
        if (
            name == "VIS"
        ):  # terms of a polynomial over the detector, the first of them its middle
            n = torchfits.read_header(str(path), k)["PSFAXIS1"]
            terms = torchfits.read(str(path), hdu=k)["PSF_MASK"]
            tables.append(terms.reshape(-1, n, n)[0].double())
        else:
            table = torchfits.read(str(path), hdu=k).double()
            here = torchfits.read_header(str(path), k)["EXTNAME"]
            tables.append(table.flip(0, 1) if here[3] in "34" else table)
    table, fine = torch.stack(tables).mean(0), FINE[name]
    if name == "VIS":
        table, fine = finer(table, FINER), FINER
    if turn:
        table = table.flip(0, 1)
    # in units of the light of a source per pixel
    table = table / table.sum() * fine**2
    return Response(
        PSFModes(table.float()[None], oversample=fine, pixel_integrated=True)
    )


def finer(table: torch.Tensor, times: int) -> torch.Tensor:
    """The values between those of a table ``(n, n)`` with an odd ``n``, of the band-limited function through them."""
    n = len(table)
    wide = F.pad(
        table, [n // 2 + 1] * 4
    )  # an odd number again, and room for what the sines add at the edge
    m = len(wide)
    at = torch.arange(times * (n - 1) + 1, dtype=torch.float64) / times + n // 2 + 1
    wave = torch.arange(m // 2 + 1, dtype=torch.float64)
    away = at[:, None] - torch.arange(m, dtype=torch.float64)
    share = 2 * torch.cos(2 * math.pi / m * wave * away[..., None])
    share[..., 0] = 1.0
    share = share.sum(-1) / m
    return share @ wide @ share.T


def open_exposure(path: Path, band: str, response: Response) -> Opened:
    """An exposure in MJy/sr. Its variance is that of a blank pixel: the light's share is left to the caller."""
    file, header = str(path), dict(torchfits.read_header(str(path), 1))
    top = dict(torchfits.read_header(file, 0))
    values, noise, flags = (torchfits.read(file, hdu=k) for k in (1, 2, 3))
    rows, columns = (n // SIDE * SIDE for n in values.shape)
    values, noise, flags = (m[:rows, :columns] for m in (values, noise, flags))
    values, noise = values.float(), noise.float()
    # the first flag is set where any of those that spoil a value is
    spoiled = flags.long() & 1 > 0
    if short(band) == "VIS":
        # Only the pixels that a cosmic ray hit hardest have its flag, and those beside them hold a part of its charge:
        # one in 300 is above five standard deviations, and elsewhere one in 100,000 is.
        spoiled |= grow(flags.long() & COSMIC > 0)
    keep = ~spoiled & torch.isfinite(values) & (noise > 0) & torch.isfinite(noise)
    matrix = [header[name] for name in ("CD1_1", "CD2_2", "CD1_2", "CD2_1")]
    area = abs(matrix[0] * matrix[1] - matrix[2] * matrix[3]) * (math.pi / 180) ** 2
    if short(band) == "VIS":
        flux, share = header["FLXSCALE"], 1 / header["GAIN"]  # microjansky
    else:
        flux = 10 ** (-0.4 * (header["ZPAB"] - 23.9))
        # the noise map counts the photons of the time from the first reading to the last so
        share = top["EXPTIME"] / top["ELAPTIME"]
    unit = flux * 1e-12 / area
    level = background(values, keep)
    above = torch.where(keep, values - level, 0.0)
    variance = noise**2 - share * above
    usual = float(variance[keep].median())
    variance = torch.where(keep, variance, usual).clamp(min=usual / 2)
    exposure = Exposure(
        above * unit,
        variance * unit**2,
        header | {"NAXIS1": columns, "NAXIS2": rows},
        response,
        band,
        keep,
        float(top["MJD-OBS"]),
    )
    return Opened(exposure, unit * share, level * unit, exposure.time_mjd)


# ------------------------------------------------------------------ which exposures see a field
def observations(ra: float, dec: float, camera: str) -> list[int]:
    """The numbers of the observations that see a place, by the coadd that the archive has made of each."""
    kind = {"VIS": "DpdVisStackedFrame", "NIR": "DpdNirStackedFrame"}[camera]
    query = {
        "COLLECTION": f"euclid_{RELEASE}_{kind}",
        "POS": f"circle {ra} {dec} 0.001",
        "RESPONSEFORMAT": "CSV",
        "MAXREC": 2000,
    }
    text = ask(f"{SEARCH}?{urllib.parse.urlencode(query)}").decode()
    rows = csv.DictReader(io.StringIO(text))
    # a coadd of a deep field is of many observations, and has a number of its own
    found = {r["access_url"].split("/")[-2] for r in rows if "-STK-" in r["access_url"]}
    return sorted(int(n) for n in found if n.isdigit())


def files(number: int, camera: str) -> dict[str, list[str]]:
    """The exposures of an observation by filter: of the visible camera only the long ones."""
    folder = {"VIS": "VIS_QUAD", "NIR": "NIR"}[camera]
    query = {"list-type": 2, "prefix": f"{RELEASE}/{folder}/{number}/"}
    text = ask(f"{ARCHIVE}/?{urllib.parse.urlencode(query)}").decode()
    names = sorted(re.findall(r"<Key>[^<]*/([^</]*)\.fits</Key>", text))
    if camera == "VIS":
        return {"VIS": [n for n in names if re.match(r"EUC_VIS_SWL-DET-\d+-\d+-1-", n)]}
    start = "EUC_NIR_W-CAL-IMAGE_"
    return {b: [n for n in names if n.startswith(f"{start}{b}-")] for b in "YJH"}


@lru_cache(maxsize=None)
def first_header(file: str) -> tuple[int, dict]:
    """The bytes and the keywords of the first header of an exposure."""
    header = cards(address(file), 0)
    return len(header), values_of(header)


@lru_cache(maxsize=None)
def detector_headers(file: str) -> list[dict]:
    """The keywords of the images of all detectors of an exposure."""
    url, step, (top, _) = address(file), 0, first_header(file)
    for _ in range(3):
        header = cards(url, top + step)
        step += len(header) + length(values_of(header))
    with ThreadPoolExecutor(16) as pool:
        count = range(DETECTORS[file[4:7]])
        return [*pool.map(lambda k: values_of(cards(url, top + k * step)), count)]


def bent(header: dict) -> torch.Tensor:
    """How far 81 pixels of a detector are from where a flat sky would have them, ``(81, 2)`` in pixels."""
    n = torch.linspace(0, 1, 9, dtype=torch.float64)
    rows = torch.meshgrid(n * header["NAXIS2"], n * header["NAXIS1"], indexing="ij")
    y, x = (m.flatten() for m in rows)
    there = torch.stack(lonlat_to_xyz(*WCS(header).pixel_to_world(x, y)), 1)
    flat = there / (there @ there[40])[:, None]  # the plane that touches the sky there
    pixel = torch.stack([x, y], 1)
    return pixel - flat @ torch.linalg.lstsq(flat, pixel).solution


def misplaced(images: dict[str, tuple[tuple, dict]]) -> list[str]:
    """The names of the images whose place on the sky is wrong, from the filter and the detector of each and its header.

    The archive fits the distortion of a detector anew for every visit, some of them to six stars. It should be the same
    in all exposures of a filter. In twelve visits of the near-infrared camera it is so to 0.05 pixels as a rule and 0.7 at
    most, but for one of the 564 fits. That one bends by five pixels and is off by 18 arcsec at an end of the detector."""
    alike = defaultdict(dict)
    for name, (kind, header) in images.items():
        alike[kind][name] = bent(header)
    out = []
    for some in alike.values():
        each = torch.stack([*some.values()])
        far = (each - each.median(0).values).norm(dim=-1).amax(1)
        out += [name for name, most in zip(some, far.tolist(), strict=True) if most > 1]
    return out


def parts(file: str, ra: float, dec: float) -> list[str]:
    """The names of the parts of an exposure that lie on a field."""
    middle = first_header(file)[1]
    across = (middle["RA"] - ra + 180) % 360 - 180
    away = math.hypot(across * math.cos(math.radians(dec)), middle["DEC"] - dec)
    if away > FAR:
        return []
    a = torch.linspace(-SIZE / 2, SIZE / 2, 41, dtype=torch.float64) / 3600
    up, across = (m.flatten() for m in torch.meshgrid(a, a, indexing="ij"))
    there = ra + across / math.cos(math.radians(dec)), dec + up
    out = []
    for k, header in enumerate(detector_headers(file)):
        if not str(header.get("EXTNAME", "")).endswith(".SCI"):
            raise OSError(f"{file} is not laid out as expected")
        # a distortion means nothing far from the detector
        flat = {n: v for n, v in header.items() if not n.startswith("PV")}
        flat |= {n: header[n].replace("TPV", "TAN") for n in ("CTYPE1", "CTYPE2")}
        x, y = WCS(flat).world_to_pixel(*there)
        columns, rows = header["NAXIS1"], header["NAXIS2"]
        near = (x.abs() < 2 * columns) & (y.abs() < 2 * rows)
        if not bool(near.any()):
            continue
        x, y = WCS(header).world_to_pixel(*(m[near] for m in there))
        inside = (x > 0) & (x < columns - 1) & (y > 0) & (y < rows - 1)
        if int(inside.sum()) < 0.05 * len(up):
            continue
        first = max(0, int(y[inside].min()) // SIDE * SIDE - 2 * SIDE)
        last = min(rows // SIDE * SIDE, int(y[inside].max()) // SIDE * SIDE + 3 * SIDE)
        out.append(f"{file}[{k}][{first}:{last}]")
    return out


def sees(ra: float, dec: float) -> dict[str, list[str]]:
    """By filter, the parts of up to ``MOST`` exposures that see a field, or nothing if a filter has too few."""
    out: dict[str, list[str]] = {}
    for camera in ("VIS", "NIR"):
        found: dict[str, list[list[str]]] = {}
        for number in observations(ra, dec, camera):
            for b, names in files(number, camera).items():
                mine = found.setdefault(b, [])
                for name in names:
                    if len(mine) < MOST and (on := parts(name, ra, dec)):
                        mine.append(on)
        if not found or min(map(len, found.values())) < LEAST:
            return {}
        out |= {b: [part for on in mine for part in on] for b, mine in found.items()}
    return out


def places() -> list[tuple[str, float, float]]:
    """Name, ra and dec in degrees."""
    pixels = torch.arange(192)
    ra, dec = (x.tolist() for x in pix2ang(4, pixels, lonlat=True))
    out = [(name, *place) for name, place in DEEP.items()]
    return out + [(str(k), ra[k], dec[k]) for k in pixels.tolist()]


def others() -> list[tuple[str, float, float]]:
    """More places, for the training, in an order without meaning: the middles of smaller pixels, not near a field of the
    test, but near enough to one for the survey to have seen many of them."""
    pixels = torch.arange(12 * 16**2)
    ra, dec = pix2ang(16, pixels, lonlat=True)

    def unit(ra: torch.Tensor, dec: torch.Tensor) -> torch.Tensor:
        ra, dec = ra.deg2rad(), dec.deg2rad()
        return torch.stack([ra.cos() * dec.cos(), ra.sin() * dec.cos(), dec.sin()], -1)

    tests = json.loads(Path(__file__).with_name("euclid.json").read_text())
    at = torch.tensor([[f["ra"], f["dec"]] for f in tests], dtype=ra.dtype)
    apart = torch.acos((unit(ra, dec) @ unit(*at.T).T).clamp(-1, 1)).rad2deg()
    near = ((apart.amin(1) > APART[0]) & (apart.amin(1) < APART[1])).nonzero()[:, 0]
    order = torch.randperm(len(near), generator=torch.Generator().manual_seed(0))
    return [(f"{k}/16", float(ra[k]), float(dec[k])) for k in near[order].tolist()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--train", type=int, default=0, help="so many other fields, for the training"
    )
    options = parser.parse_args()
    fields = []
    chosen = others() if options.train else places()
    with ThreadPoolExecutor(4) as pool:
        for (where, ra, dec), found in zip(
            chosen, pool.map(lambda p: sees(*p[1:]), chosen), strict=True
        ):
            if not found:
                continue
            fields.append(
                {
                    "name": f"{'u' if options.train else 'e'}{len(fields):02d}",
                    "kind": "deep" if where in DEEP else "anywhere",
                    "test": not options.train,
                    "target": where,
                    "ra": ra,
                    "dec": dec,
                    "programs": ["Euclid"],
                    "detector": "",
                    "bands": {
                        b: {"files": found[short(b)]}
                        for b in FILTERS
                        if b.startswith("Euclid")
                    },
                }
            )
            count = {b: len(names) for b, names in found.items()}
            print(
                fields[-1]["name"],
                where,
                round(ra, 2),
                round(dec, 2),
                count,
                flush=True,
            )
            options.out.write_text(json.dumps(fields, indent=1))
            if len(fields) == options.train:
                pool.shutdown(wait=False, cancel_futures=True)
                break


if __name__ == "__main__":
    main()
