"""The check of an entry has to find what is wrong with it, and nothing wrong with a right one."""

import math

import pytest
import torch
from torchsky.experimental.record import Exposure, Response
from torchsky.experimental.render import PSFModes, Renderer

import check

SIDE, PIXEL, SIGMA = 420, 0.5, 1.1  # pixels, arcsec, pixels
WRONG = 0.04


def exposure(stars, seed, off=(0.0, 0.0), noise=1.0, wide=1.0, scale=1.0):
    """What a camera sees of the stars that lies ``off`` to the east and to the north by so many arcsec, and whose noise, blur
    and light are so many times those that it states. The light of each star is wrong by a share of its own, ``WRONG``."""
    ra, dec, flux = stars
    draw = torch.Generator().manual_seed(100 + seed)
    flux = flux * (1 + WRONG * torch.randn(len(flux), generator=draw, dtype=torch.float64))
    said = check.grid(150.0, 2.0, PIXEL, SIDE)
    true = check.grid(150.0 - off[0] / 3600 / math.cos(math.radians(2.0)), 2.0 - off[1] / 3600, PIXEL, SIDE)
    canvas = Renderer(PSFModes.gaussian(SIGMA * wide, oversample=4), (SIDE, SIDE), levels=1)
    at, point = torch.stack(true.wcs.world_to_pixel(ra, dec), 1), torch.zeros(len(ra), 2, 2)
    light = scale * canvas(at, point, flux[:, None] / PIXEL**2)
    data = light + noise * torch.randn(SIDE, SIDE, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    blur = Response(PSFModes.gaussian(SIGMA, oversample=4))
    return Exposure(data, torch.ones_like(data), said.wcs, blur, "r", pointing_error=0.1, gain_error=0.01)


def test_it_finds_what_is_wrong_with_an_entry_and_nothing_wrong_with_a_right_one():
    g, n = torch.Generator().manual_seed(5), torch.arange(196)
    at = (12 + 30 * k + 6 * torch.rand(196, generator=g, dtype=torch.float64) for k in (n % 14, n // 14))
    ra, dec = check.grid(150.0, 2.0, PIXEL, SIDE).wcs.pixel_to_world(*at)
    flux = 10 ** (0.5 + 2 * torch.rand(196, generator=g, dtype=torch.float64))
    listed = {k: torch.full((196,), math.nan) for k in ("pmra", "pmdec", "ref_epoch")}
    listed |= {"ra": ra, "dec": dec, "microjansky": check.MICROJANSKY * flux}
    stars, target = (ra, dec, flux), check.grid(150.0, 2.0, PIXEL / 2, 2 * SIDE)
    seen = exposure(stars, 0), exposure(stars, 1, off=(0.2, -0.1), noise=1.2, scale=1.06), exposure(stars, 2, wide=1.1)
    right, wrong, blurred = check.judge(seen, target, listed)
    assert check.table([right, wrong, blurred]).count("\n") == 2  # one line for the band

    assert right["noise"]["values"] == pytest.approx(1, abs=0.01)
    assert right["noise"]["points"] == pytest.approx(1, abs=0.08)
    assert right["place"]["east"] == pytest.approx(0, abs=0.01)
    assert right["light"]["over_list"] == pytest.approx(1, abs=0.015)
    assert right["light"]["wrong"] == pytest.approx(WRONG, abs=0.006)
    assert abs(right["blur"]["left"]) < 0.02

    assert wrong["noise"]["values"] == pytest.approx(1.2, abs=0.01)
    for k, truth in {"east": 0.2, "north": -0.1}.items():
        assert wrong["place"][k] == pytest.approx(truth, abs=0.01)
        assert wrong["light"][k] - right["light"][k] == pytest.approx(truth, abs=0.01)
    assert wrong["light"]["scale"] / right["light"]["scale"] == pytest.approx(1.05, abs=0.02)
    assert blurred["blur"]["left"] == pytest.approx(0.08, abs=0.02)
