"""Hubble's ACS and WFC3: where their public exposures and blur tables are, and how to open one exposure."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torchfits
from archive import Opened, background, fetch_first, mixed, read_table
from batches import SIDE
from filters import FILTERS, PIXEL, camera, neighbours
from torch import Tensor
from torchsky.experimental.record import Exposure, Response
from torchsky.wcs import WCS, DistortionLookupTable

TABLES = "https://www.stsci.edu/~jayander/HST1PASS/LIB/PSFs/STDPSFs"
FOLDERS = {"ACS": "ACSWFC", "UVIS": "WFC3UV", "IR": "WFC3IR"}
# The filters with a public blur table. That of UVIS F621M is left out: it holds a constant that adds a sixth of its light.
BLURS = {
    "ACS": "F435W F475W F606W F625W F658N F775W F814W F850LP",
    "UVIS": "F225W F275W F336W F390W F410M F438W F467M F475W F555W F606W F775W F814W F850LP",
    "IR": "F098M F105W F110W F125W F127M F139M F140W F153M F160W",
}
FILES = {  # tables that are not named after their filter alone
    "ACS F625W": "F625W_SM3",
    "ACS F658N": "F658N_SM3",
    "ACS F850LP": "F850L_SM3",
    "UVIS F475W": "F475Wx",
    "UVIS F850LP": "F850L",
    "IR F139M": "F139M_1x1",
}
# The repair of ACS changed its blur, and two filters have a table for the time after it.
REPAIR = 54967.0  # MJD
REPAIRED = {"ACS F606W": "F606W_SM4", "ACS F814W": "F814W_SM4"}
ARCHIVES = (
    "https://stpubdata.s3.us-east-1.amazonaws.com/hst/public/{program}/{visit}/{name}",
    "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:HST/product/{name}",
)
# Flags that do not spoil a value: warm pixels, whose dark current was taken out; in the infrared, light seen before the
# first read and jumps that the fit of the ramp took out; and the cosmic rays that the archive marked, because they are
# searched for anew.
FINE = {
    "ACS": 64 | 4096 | 8192,
    "UVIS": 64 | 4096 | 8192,
    "IR": 1024 | 2048 | 4096 | 8192,
}


def exposure_file(name: str, folder: Path) -> Path:
    """The path of a public exposure, downloaded if it is not there."""
    return fetch_first(
        [a.format(program=name[:4], visit=name[:9], name=name) for a in ARCHIVES],
        folder / name,
    )


def blur(band: str, folder: Path, repaired: bool = False) -> Response:
    """The public blur of a filter, the mean over the detector. ``repaired`` asks for that of ACS since May 2009."""
    detector = FOLDERS[camera(band)]

    def read(near: str) -> Tensor:
        name = FILES.get(near, near.split()[1])
        if repaired:
            name = REPAIRED.get(near, name)
        name = f"STDPSF_{detector}_{name}.fits"
        return read_table(f"{TABLES}/{detector}/{name}", folder / name)

    names = [f"{camera(band)} {name}" for name in BLURS[camera(band)].split()]
    return mixed(band, neighbours(band, names), read)


def _tables(path: str, header: dict, parts: dict) -> dict[str, DistortionLookupTable]:
    """The lookup tables of a chip's distortion, under the names that ``WCS`` gives them."""
    out = {}
    for name, extension, use, card in (
        ("cpdis", "WCSDVARR", "CPDIS", "DP"),
        ("det2im", "D2IMARR", "D2IMDIS", "D2IM"),
    ):
        for axis in (1, 2):
            if str(header.get(f"{use}{axis}", "")).upper() != "LOOKUP":
                continue
            version = int(float(str(header[f"{card}{axis}"]).split("EXTVER:")[1]))
            i = parts[extension, version]
            h = torchfits.read_header(path, i)
            out[f"{name}{axis}"] = DistortionLookupTable(
                torchfits.read(path, hdu=i).double(),
                *((h[f"{k}1"], h[f"{k}2"]) for k in ("CRPIX", "CRVAL", "CDELT")),
            )
    return out


def open_exposure(path: Path, band: str, response: Response) -> dict[str, Opened]:
    """The chips of a calibrated exposure, in MJy/sr. The variance is that of a blank pixel."""
    file, out = str(path), {}
    first = torchfits.read_header(file, 0)
    heads = {i: torchfits.read_header(file, i) for i in range(1, first["NEXTEND"] + 1)}
    parts = {(h.get("EXTNAME"), int(h.get("EXTVER", 1))): i for i, h in heads.items()}
    area = (PIXEL[camera(band)] / 3600 * math.pi / 180) ** 2
    for (name, chip), i in parts.items():
        if name != "SCI":
            continue
        header = dict(heads[i])
        pivot, sensitivity = (
            header.get(k, first.get(k)) for k in ("PHOTPLAM", "PHOTFLAM")
        )
        if not abs(pivot / 1e4 / FILTERS[band][0] - 1) < 0.02:
            raise ValueError(f"{path.name} was not taken in {band}")
        data, error, flags = (
            torchfits.read(file, hdu=parts[k, chip]) for k in ("SCI", "ERR", "DQ")
        )
        rows, columns = (n // SIDE * SIDE for n in data.shape)
        data, error, flags = (m[:rows, :columns] for m in (data, error, flags))
        # MJy/sr of one electron per second, and of one electron
        unit = 3.33564e4 * pivot**2 * sensitivity / area / 1e6
        seconds = float(first["EXPTIME"])
        light = unit / seconds
        if header["BUNIT"].strip().upper() == "ELECTRONS":
            unit = light
        data, error = data.float() * unit, error.float() * unit
        keep = ((flags.long() & ~FINE[camera(band)]) == 0) & (error > 0)
        keep &= torch.isfinite(data) & torch.isfinite(error)
        level = background(data, keep)
        # the stated error holds the photon noise of the value itself, which goes out in proportion
        photons, sky = light * data.clamp(min=0), light * max(level, 0.0)
        dark = keep & (data < data[keep][::17].median())
        read = float((error**2 - photons)[dark].median())
        # a flat field above one makes the stated error a little smaller than the photon noise
        read = max(read, 0.05 * float((error**2)[dark].median()))
        variance = error**2 * (sky + read) / (photons + read)
        tables = _tables(file, header, parts)
        exposure = Exposure(
            torch.where(keep, data - level, 0.0),
            variance,
            WCS(header, **tables) if tables else header,
            response,
            band,
            keep,
            float(first["EXPSTART"]),
        )
        out[f"{path.name}[{chip}]"] = Opened(
            exposure, light, level, float(first["EXPSTART"])
        )
    return out
