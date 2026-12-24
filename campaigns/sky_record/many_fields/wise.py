"""WISE, which saw the whole sky from space in four filters: where its public exposures and blur tables are, how to open
one exposure, and sixty fields spread evenly over the sky.

usage: wise.py OUT.json
writes the fields: the middles of the twelve pixels into which HEALPix divides the sky first, for tests, and of the 48 of
its next division, to train on. No other choice is made.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import tarfile
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torchfits
from archive import Opened, background, fetch, fetch_first, patiently
from batches import SIDE
from torchsky.experimental.record import Exposure, Response
from torchsky.experimental.render import PSFModes
from torchsky.sphere.healpix import pix2ang

ARCHIVE = "https://irsa.ipac.caltech.edu/ibe/{what}/wise/allsky/4band_p1bm_frm"
TABLES = "https://irsa.ipac.caltech.edu/data/WISE/docs/release/All-Sky/expsup/data/psf"
FINE = 8  # values of a blur table per pixel
# Explanatory supplement of the all-sky release, sections IV.4.h and IV.4.a
ZERO = {1: 309.540, 2: 171.787, 3: 31.674, 4: 8.363}  # Jy at magnitude zero
GAIN = {1: 3.20, 2: 3.83, 3: 6.83, 4: 24.50}  # electrons per unit of the data
MOST = 16  # exposures of a field


def number(band: str) -> int:
    """That of a filter: 1 to 4."""
    return int(band[-1])


def sees(ra: float, dec: float) -> list[str]:
    """The good exposures that see a place, by scan and number in the scan: up to ``MOST``, those whose middles are the
    nearest to it."""
    place = {"POS": f"{ra},{dec}", "INTERSECT": "CENTER", "ct": "csv"}
    url = f"{ARCHIVE.format(what='search')}?{urllib.parse.urlencode(place)}"
    request = urllib.request.Request(url, headers={"User-Agent": "python-client"})

    def ask() -> str:
        with urllib.request.urlopen(request, timeout=120) as answer:
            return answer.read().decode()

    rows = csv.DictReader(io.StringIO(patiently(ask)))
    found = {}
    for r in rows:
        if int(r["qual_frame"]) == 10 and r["band"] == "1":
            across = (float(r["crval1"]) - ra + 180) % 360 - 180
            across *= math.cos(math.radians(dec))
            away = math.hypot(across, float(r["crval2"]) - dec)
            found[f"{r['scan_id']}{int(r['frame_num']):03d}"] = away
    return sorted(sorted(found, key=found.get)[:MOST])


def exposure_file(name: str, folder: Path) -> Path:
    """The path of one filter of a public exposure, such as ``05693b153-w1``. Its noise and its flags lie beside it."""
    scan, frame = name[:6], name[6:9]
    place = f"{ARCHIVE.format(what='data')}/{scan[-2:]}/{scan}/{frame}"
    for end in ("unc-1b.fits.gz", "msk-1b.fits.gz", "int-1b.fits"):
        file = f"{name}-{end}"
        path = patiently(lambda f=file: fetch_first([f"{place}/{f}"], folder / f))
    return path


def blur(band: str, folder: Path) -> Response:
    """The public blur table of a filter, the mean over the detector."""
    k = number(band)
    kept = folder / f"wise-w{k}-psf.pt"
    if not kept.exists():
        whole, one = folder / f"pass2_w{k}_psf.tar.gz", folder / f"wise-w{k}-one.fits"
        patiently(lambda: fetch(f"{TABLES}/{whole.name}", whole))
        tables = []
        with tarfile.open(whole) as tar:
            for entry in tar:
                if re.fullmatch(
                    rf"wise-w{k}-psf-wpro-09x09-\d\dx\d\d\.fits", entry.name
                ):
                    one.write_bytes(tar.extractfile(entry).read())
                    tables.append(torchfits.read(str(one)).double())
        if len(tables) != 81:
            raise OSError(f"{whole.name} holds {len(tables)} tables, not 81")
        # in units of the light of a source per pixel
        torch.save((torch.stack(tables).mean(0) * FINE**2).float(), kept)
        whole.unlink()
        one.unlink()
    table = torch.load(kept, weights_only=True)[None]
    return Response(PSFModes(table, oversample=FINE, pixel_integrated=True))


def open_exposure(path: Path, band: str, response: Response) -> Opened:
    """An exposure in MJy/sr. Its variance is that of a blank pixel: the light's share is left to the caller."""
    k = number(band)
    if f"-w{k}-" not in path.name:
        raise ValueError(f"{path.name} was not taken in {band}")
    beside = [
        path.name.replace("int-1b.fits", f"{m}-1b.fits.gz") for m in ("unc", "msk")
    ]
    values = torchfits.read(str(path)).float()
    noise, flags = (torchfits.read(str(path.with_name(name))) for name in beside)
    rows, columns = (n // SIDE * SIDE for n in values.shape)
    values, noise, flags = (m[:rows, :columns] for m in (values, noise.float(), flags))
    keep = (flags.long() == 0) & torch.isfinite(values) & torch.isfinite(noise)
    keep &= noise > 0
    header = dict(torchfits.read_header(str(path), 0))
    matrix = [header[name] for name in ("CD1_1", "CD2_2", "CD1_2", "CD2_1")]
    area = abs(matrix[0] * matrix[1] - matrix[2] * matrix[3]) * (math.pi / 180) ** 2
    unit = ZERO[k] * 10 ** (-0.4 * header["MAGZP"]) / area / 1e6
    level = background(values, keep)
    above = torch.where(keep, values - level, 0.0)
    variance = noise**2 - above.clamp(min=0) / GAIN[k]
    usual = float(variance[keep].median())
    # what is left of a bright star, whose noise the archive knows to a part of it
    variance = torch.where(keep, variance, usual).clamp(min=usual / 2)
    # its frame is that of 2MASS, which is the international one to a tenth of an arcsec
    header = {k: v for k, v in header.items() if k not in ("EQUINOX", "RADECSYS")}
    exposure = Exposure(
        above * unit,
        variance * unit**2,
        header | {"RADESYS": "ICRS"},
        response,
        band,
        keep,
        float(header["MJD_OBS"]),
    )
    return Opened(exposure, unit / GAIN[k], level * unit, exposure.time_mjd)


def places() -> list[tuple[str, bool, float, float]]:
    """Name, whether it is for tests, ra and dec in degrees, of the middles of HEALPix's pixels of two divisions."""
    out = []
    for nside, letter in ((1, "w"), (2, "v")):
        pixels = torch.arange(12 * nside**2)
        ra, dec = (x.tolist() for x in pix2ang(nside, pixels, lonlat=True))
        out += [
            (f"{letter}{k:02d}", nside == 1, ra[k], dec[k]) for k in pixels.tolist()
        ]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("out", type=Path)
    options = parser.parse_args()
    fields = []
    with ThreadPoolExecutor(2) as pool:
        found = list(pool.map(lambda place: sees(*place[2:]), places()))
    for (name, test, ra, dec), names in zip(places(), found, strict=True):
        fields.append(
            {
                "name": name,
                "kind": "anywhere",
                "test": test,
                "target": "",
                "ra": ra,
                "dec": dec,
                "programs": ["WISE"],
                "detector": "",
                "bands": {
                    f"WISE W{b}": {"files": [f"{n}-w{b}" for n in names]} for b in ZERO
                },
            }
        )
        print(name, round(ra, 2), round(dec, 2), len(names), "exposures")
    options.out.write_text(json.dumps(fields, indent=1))


if __name__ == "__main__":
    main()
