"""CFHT's MegaCam, from the ground: where its public exposures are, and how to open those of one filter.

The air gives every exposure a blur of its own, clouds take some of its light, and the header can be wrong by tens of
arcsec. Its stars tell all three (see ``stars.py``)."""

from __future__ import annotations

import json
import math
import urllib.parse
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torchfits
from archive import BLOCK, Opened, background, fetch_first, patiently
from batches import SIDE
from filters import PIXEL
from stars import FINE, Stars, gaia, look
from torch import Tensor
from torchsky.experimental.record import Exposure, Response
from torchsky.experimental.render import PSFModes

ARCHIVE = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/raven/files/cadc:CFHT/{name}.fits.fz?CIRCLE={circle}"
RADIUS = 0.08  # degrees around the field that are read: the field, and enough stars for its blur
FULL = 0.8  # of the level at which a value saturates; closer to it the detector is not linear
ZERO = 3631.0  # Jy at magnitude zero
MOST = 8  # exposures of a filter
ALIKE = 1.12  # largest ratio between the widths of their blurs
# Of its distance ``r`` pixels from the axis, and times ``r**2``, a place is seen farther out. From 2,125 stars of Gaia on
# 16 detectors of exposures 1728685 and 3180833: a linear map of each detector leaves 0.3 to 1.8 pixels (rms along an axis),
# and with this 0.03 to 0.10.
BENT = -6.33e-11
ROWS, COLUMNS = (1, 4612), (33, 2080)  # of a detector, that see light
# What a header that nobody has calibrated has as the axis of the camera, in pixels of the whole detector; by how much it
# is wrong; and the matrix. The last two are what the archive found for exposures 1728685 and, from ccd36 on, 1852417.
LAYOUT = json.loads(Path(__file__).with_name("megacam_layout.json").read_text())


def exposure_file(name: str, ra: float, dec: float, folder: Path) -> Path:
    """The path of the part of a public exposure around a place, downloaded if it is not there."""
    url = ARCHIVE.format(
        name=name, circle=urllib.parse.quote(f"{ra:.6f} {dec:.6f} {RADIUS}")
    )
    return patiently(lambda: fetch_first([url], folder / f"{name}.fits"), 4)


def blurred_by(table: Tensor) -> Response:
    """The response with the blur ``table`` ``(K, K)`` of ``stars.look``."""
    return Response(PSFModes(table[None], oversample=FINE, pixel_integrated=True))


def laid_out(header: dict) -> dict:
    """The header of a detector with the distortion of the camera.

    The archive's headers are linear. They are the best over a whole detector, and wrong by up to an arcsec at its
    corners. A header that nobody has calibrated gets the known place of the detector first."""
    known = LAYOUT[header["EXTNAME"].strip()]
    crpix = torch.tensor([header["CRPIX1"], header["CRPIX2"]], dtype=torch.float64)
    names = [["CD1_1", "CD1_2"], ["CD2_1", "CD2_2"]]
    matrix = torch.tensor(
        [[header[k] for k in row] for row in names], dtype=torch.float64
    )
    if header["CD1_2"] == 0 and header["CD2_1"] == 0:
        crpix = crpix + torch.tensor(known["moved"])
        matrix = torch.tensor(known["matrix"], dtype=torch.float64).view(2, 2)
    # A linear header takes up a part of the distortion, the plane that fits it best. So it extends the map of its detector
    # to where the axis is not, and the two are found in turns
    beyond = torch.zeros(2, dtype=torch.float64)
    for _ in range(8):
        axis = torch.tensor(known["axis"]) + torch.tensor(known["moved"]) + beyond
        x, y = (
            torch.linspace(a, b, 25, dtype=torch.float64) - at
            for (a, b), at in zip((COLUMNS, ROWS), axis, strict=True)
        )
        u = torch.cartesian_prod(x, y)
        plane = torch.cat([u, torch.ones(len(u), 1)], 1)
        bent = BENT * u * u.square().sum(1, keepdim=True)
        fit = torch.linalg.lstsq(plane, bent).solution
        linear = torch.eye(2, dtype=torch.float64) + fit[:2].T
        beyond = torch.linalg.solve(linear, fit[2])
    crpix = crpix + beyond
    matrix = matrix @ torch.linalg.inv(linear)
    return (
        header
        | {f"CRPIX{k + 1}": float(crpix[k]) for k in (0, 1)}
        | {names[i][k]: float(matrix[i, k]) for i in (0, 1) for k in (0, 1)}
        | {
            "CTYPE1": "RA---TAN-SIP",
            "CTYPE2": "DEC--TAN-SIP",
            "A_ORDER": 3,
            "B_ORDER": 3,
        }
        | {"A_3_0": BENT, "A_1_2": BENT, "B_0_3": BENT, "B_2_1": BENT}
    )


def detectors(path: Path, band: str) -> dict[str, Opened]:
    """The detectors in a file, in MJy/sr, their blur not yet known. The variance is that of a blank value."""
    out = {}
    for i in range(1, torchfits.read_num_hdus(str(path))):
        header = dict(torchfits.read_header(str(path), i))
        if header["FILTER"].strip() != band.split()[1]:
            raise ValueError(f"{path.name} was not taken in {band}")
        header = laid_out(header)
        counts = torchfits.read(str(path), hdu=i).float()
        if header["CD1_1"] < 0:  # half of the detectors are upside down
            counts = counts.flip(0, 1)
            for axis in (1, 2):
                header[f"CRPIX{axis}"] = (
                    header[f"NAXIS{axis}"] + 1 - header[f"CRPIX{axis}"]
                )
                for k in (1, 2):
                    header[f"CD{k}_{axis}"] = -header[f"CD{k}_{axis}"]
        rows, columns = (n // SIDE * SIDE for n in counts.shape)
        if min(rows, columns) < BLOCK:  # the edge of the next detector
            continue
        counts = counts[:rows, :columns]
        keep = (
            torch.isfinite(counts) & (counts > 0) & (counts < FULL * header["SATURATE"])
        )
        if float(keep.float().mean()) < 0.05:
            continue
        # the magnitude of one count per second, above the air of that night
        zero = header["PHOT_C"] + header["PHOT_K"] * (header["AIRMASS"] - 1)
        area = (PIXEL["MegaCam"] / 3600 * math.pi / 180) ** 2
        unit = ZERO * 10 ** (-0.4 * zero) / header["EXPTIME"] / area / 1e6
        level, one = background(counts, keep), 1 / header["GAIN"]
        variance = max(level, 0.0) * one + (header["RDNOISE"] * one) ** 2
        exposure = Exposure(
            torch.where(counts > 0, counts - level, 0.0).nan_to_num() * unit,
            torch.full_like(counts, variance * unit**2),
            header,
            Response(torch.ones(1, 1, 1)),
            band,
            keep,
            float(header["MJD-OBS"]),
        )
        name = f"{path.stem}[{header['EXTNAME']}]"
        out[name] = Opened(exposure, one * unit, level * unit, exposure.time_mjd)
    return out


@dataclass(frozen=True)
class Night:
    """An exposure around a field: its detectors, and what the stars tell."""

    detectors: dict[str, Opened]
    stars: Stars

    def set_right(self, gain: float) -> dict[str, Opened]:
        """The detectors with the blur, the pointing and the zero point that the stars tell."""
        out = {}
        for (name, o), header in zip(
            self.detectors.items(), self.stars.headers, strict=True
        ):
            e = o.exposure
            fixed = replace(
                e,
                data=torch.where(e.keep, e.data / gain, 0.0),
                variance=e.variance / gain**2,
                wcs=header,
                response=blurred_by(self.stars.table),
            )
            out[name] = Opened(fixed, o.light / gain, o.level / gain, o.start)
        return out


def open_night(path: Path, band: str, stars: Tensor) -> Night:
    parts = detectors(path, band)
    return Night(parts, look([(o.exposure, o.light) for o in parts.values()], stars))


def alike(widths: Sequence[float], most: int = MOST) -> list[int]:
    """The exposures whose blurs are the most alike: as many as ``most`` with widths within ``ALIKE``, the sharpest such
    set."""
    order = sorted(range(len(widths)), key=lambda k: widths[k])
    sets = [
        [k for k in order[i:] if widths[k] <= ALIKE * widths[order[i]]][:most]
        for i in range(len(order))
    ]
    return max(sets, key=len, default=[])


def gains(nights: Sequence[Night]) -> list[float]:
    """The light that each exposure has of the stars that it shares with the others, over what they have of them.

    Every star has the mean of its brightness, and every exposure its median offset from these means, in turns."""
    logs = [{k: math.log(v) for k, v in n.stars.light.items() if v > 0} for n in nights]
    offsets = [0.0] * len(nights)
    for _ in range(20):
        found: dict[int, list[float]] = {}
        for own, offset in zip(logs, offsets, strict=True):
            for k, v in own.items():
                found.setdefault(k, []).append(v - offset)
        mean = {k: sum(v) / len(v) for k, v in found.items() if len(v) > 1}
        rest = [[v - mean[k] for k, v in own.items() if k in mean] for own in logs]
        # without a star in common the exposure keeps the zero point of its header
        medians = [float(torch.tensor(r).median()) if r else None for r in rest]
        known = [m for m in medians if m is not None]
        middle = float(torch.tensor(known).median()) if known else 0.0
        offsets = [0.0 if m is None else m - middle for m in medians]
    return [math.exp(v) for v in offsets]


def open_band(
    band: str, field: dict, folder: Path
) -> tuple[dict[str, Opened], Response, float, dict]:
    """The exposures of a filter whose blurs are the most alike, set right by their stars; the mean of their blurs; its
    width in arcsec; and what to report."""
    ra, dec, failed = field["ra"], field["dec"], {}
    stars = gaia(ra, dec, 1.2 * RADIUS, folder / f"{field['name']}.stars.json")

    def one(name: str) -> Night | None:
        try:
            path = exposure_file(name, ra, dec, folder)
            night = open_night(path, band, stars)
            path.unlink()
            return night
        except (KeyError, ValueError, RuntimeError, OSError) as error:
            failed[name] = f"{type(error).__name__}: {error}"
            return None

    with ThreadPoolExecutor(2) as pool:
        nights = [n for n in pool.map(one, field["bands"][band]["files"]) if n]
    nights = [nights[k] for k in alike([n.stars.fwhm for n in nights])]
    if len(nights) < 3:
        raise ValueError(f"{len(nights)} exposures with like blurs; {failed}")
    opened: dict[str, Opened] = {}
    scale = gains(nights)
    for night, gain in zip(nights, scale, strict=True):
        opened |= night.set_right(gain)
    table = torch.stack([n.stars.table for n in nights]).mean(0)
    report = {
        "seeing_arcsec": [round(n.stars.fwhm * PIXEL["MegaCam"], 3) for n in nights],
        "stars": [len(n.stars.light) for n in nights],
        "misfit": [round(n.stars.misfit, 3) for n in nights],
        "header_off_pixels": [round(n.stars.off, 1) for n in nights],
        "gain": [round(g, 4) for g in scale],
        "left_out": failed,
    }
    area = float(table.double().sum() ** 2 / (table.double() ** 2).sum()) / FINE**2
    fwhm = math.sqrt(area / (4 * math.pi) * 8 * math.log(2)) * PIXEL["MegaCam"]
    return opened, blurred_by(table), fwhm, report
