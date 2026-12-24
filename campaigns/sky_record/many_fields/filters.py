"""The filters of JWST's NIRCam, of ACS and WFC3 on Hubble, of MegaCam at CFHT, of WISE and of Euclid.

Their wavelengths and widths, in micron, are those that come with torchsky (``FILTERS``)."""

from collections.abc import Sequence

from torchsky.experimental.learned import FILTERS

# Side of a pixel (arcsec) of the two channels of NIRCam, of Hubble's cameras, of MegaCam, of WISE and of Euclid.
PIXEL = {
    "short": 0.031,
    "long": 0.063,
    "ACS": 0.05,
    "UVIS": 0.04,
    "IR": 0.128,
    "MegaCam": 0.186,
    "WISE": 2.75,
    "WISE W4": 5.5,
    "Euclid": 0.3,
    "Euclid VIS": 0.1,
}


def camera(band: str) -> str:
    """The camera of a filter, as in ``PIXEL``. Outside JWST the filters carry it in their name."""
    if band in PIXEL:
        return band
    if " " in band:
        return band.split()[0]
    return "long" if FILTERS[band][0] > 2.35 else "short"


def is_long(band: str) -> bool:
    """Whether a filter belongs to the long-wavelength detectors of NIRCam."""
    return camera(band) == "long"


def telescope(band: str) -> str:
    """The telescope of a filter: JWST, Hubble, CFHT, WISE or Euclid."""
    others = {"ACS": "Hubble", "UVIS": "Hubble", "IR": "Hubble", "MegaCam": "CFHT"}
    first = band.split()[0]
    return first if first in ("WISE", "Euclid") else others.get(first, "JWST")


def is_hubble(band: str) -> bool:
    return telescope(band) == "Hubble"


def is_ground(band: str) -> bool:
    """Whether the air blurs the exposures of a filter, each in its own way."""
    return telescope(band) == "CFHT"


def is_placed(band: str) -> bool:
    """Whether the archive has placed the exposures of a filter by their stars, better than a small field could."""
    return telescope(band) in ("WISE", "Euclid")


def neighbours(band: str, names: Sequence[str]) -> dict[str, float]:
    """The filters whose blur tables make that of ``band``, with their shares: its own table if it is among ``names``, or a
    straight line in wavelength between those on either side. Beyond the last table, that one."""
    if band in names:
        return {band: 1.0}
    wave = FILTERS[band][0]
    below = [n for n in names if FILTERS[n][0] <= wave][-1:]
    above = [n for n in names if FILTERS[n][0] > wave][:1]
    if not below or not above:
        return dict.fromkeys(below + above, 1.0)
    (a,), (b,) = below, above
    t = (wave - FILTERS[a][0]) / (FILTERS[b][0] - FILTERS[a][0])
    return {a: 1 - t, b: t}
