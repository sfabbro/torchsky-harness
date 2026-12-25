"""One way to ask for a blur or an exposure, whatever the camera."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import euclid
import hubble
import nircam
import wise
from archive import Opened
from filters import camera, is_hubble, is_long, telescope
from torchsky.experimental.record import Response

SURVEYS = {"WISE": wise, "Euclid": euclid}


def blur(band: str, detector: str, folder: Path) -> Response:
    """The public blur table of a filter. ``detector`` is the short-wave one of NIRCam that the field uses."""
    if is_hubble(band):
        return hubble.blur(band, folder)
    if telescope(band) in SURVEYS:
        return SURVEYS[telescope(band)].blur(band, folder)
    return nircam.blur(band, "NRCBLONG" if is_long(band) else detector, folder)


def own_blurs(
    band: str,
    files: list[str],
    detector: str,
    folder: Path,
    starts: Sequence[float] = (),
) -> list[Response]:
    """One public blur for all exposures of a filter, or that of each. Half of the infrared detectors of Euclid are mounted
    upside down, which the name of a file tells, and the repair of Hubble's ACS changed its blur, so there the time counts
    at which an exposure started (MJD)."""
    if telescope(band) == "Euclid":
        ways, make = [euclid.turned(f) for f in files], euclid.blur
    elif camera(band) == "ACS" and len(starts):
        ways, make = [t > hubble.REPAIR for t in starts], hubble.blur
    else:
        return [blur(band, detector, folder)]
    own = {way: make(band, folder, way) for way in set(ways)}
    return [own[way] for way in ways]


def exposure_file(name: str, folder: Path) -> Path:
    """The path of a public exposure, downloaded if it is not there."""
    if name.startswith("EUC"):
        owner = euclid
    elif "-w" in name:
        owner = wise
    else:
        owner = nircam if name.startswith("jw") else hubble
    return owner.exposure_file(name, folder)


def open_exposure(path: Path, band: str, response: Response) -> dict[str, Opened]:
    """What a file holds, by name: one exposure, or one for each chip of Hubble's cameras."""
    if is_hubble(band):
        return hubble.open_exposure(path, band, response)
    owner = SURVEYS.get(telescope(band), nircam)
    return {path.name: owner.open_exposure(path, band, response)}


def visit(name: str) -> str:
    """The visit that an exposure belongs to, over which the telescope does not turn. Its pointing holds from one exposure
    to the next, but not from the ground, nor for WISE, which never stopped."""
    if name.startswith("EUC"):
        return f"{name[:7]}{euclid.observation(name)}"
    if name[0].isdigit():
        return name.split("[")[0].split("-")[0]
    return name[:13] if name.startswith("jw") else name[:6]
