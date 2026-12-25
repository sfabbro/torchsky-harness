"""JWST's NIRCam: where its public exposures and blur tables are, and how to open one exposure."""

from __future__ import annotations

from pathlib import Path

import torch
import torchfits
from archive import Opened, background, fetch_first, mixed, read_table
from filters import is_long, neighbours
from torch import Tensor
from torchsky.experimental.record import Exposure, Response

TABLES = "https://www.stsci.edu/~jayander/JWST1PASS/LIB/PSFs/STDPSFs/NIRCam"
ARCHIVES = (
    "https://stpubdata.s3.us-east-1.amazonaws.com/jwst/public/{program}/{visit}/{name}",
    "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/{name}",
)
# The filters with a public blur table.
BLURS = {
    "short": "F070W F090W F115W F140M F150W F182M F200W F210M F212N",
    "long": "F250M F277W F356W F360M F410M F444W F480M",
}


def exposure_file(name: str, folder: Path) -> Path:
    """The path of a public exposure, downloaded if it is not there."""
    urls = [a.format(program=name[:7], visit=name[:13], name=name) for a in ARCHIVES]
    return fetch_first(urls, folder / name)


def blur(band: str, detector: str, folder: Path) -> Response:
    """The public blur of a filter, the mean over the detector."""
    long = is_long(band)

    def read(near: str) -> Tensor:
        name = f"STDPSF_{detector.replace('LONG', 'L')}_{near}.fits"
        place = "LWC" if long else f"SWC/{near}"
        return read_table(f"{TABLES}/{place}/{name}", folder / name)

    names = BLURS["long" if long else "short"].split()
    return mixed(band, neighbours(band, names), read)


def open_exposure(path: Path, band: str, response: Response) -> Opened:
    """A calibrated exposure. Its variance is that of a blank pixel: the light's share is left to the caller."""
    data, flags, photons, reads = (
        torchfits.read(str(path), hdu=i) for i in (1, 3, 5, 6)
    )
    data, photons, reads = data.float(), photons.float(), reads.float()
    keep = ((flags.long() & 1) == 0) & (reads > 0)
    for m in (data, photons, reads):
        keep &= torch.isfinite(m)
    some = data[keep][::17]
    bright = keep & (data > torch.quantile(some, 0.9)) & (data > 0)
    light = float((photons[bright] / data[bright]).median())
    level = background(data, keep)
    variance = reads + light * max(level, 0.0)
    header = dict(torchfits.read_header(str(path), 1))
    start = float(torchfits.read_header(str(path), 0)["EXPSTART"])
    exposure = Exposure(
        torch.where(keep, data - level, 0.0),
        variance,
        header,
        response,
        band,
        keep,
        start,
    )
    return Opened(exposure, light, level, start)
