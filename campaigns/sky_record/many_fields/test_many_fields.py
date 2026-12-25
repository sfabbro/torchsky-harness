"""Checks of the training on many fields, on a small made-up field. Run with an environment that has torchsky installed."""

import argparse
import gzip
import io
import json
import math
import re
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import archive
import blur_error
import dates
import euclid
import filters
import hidden
import hubble
import law
import limits
import megacam
import motions
import networks
import noise
import numpy as np
import patch
import pattern
import points
import prepare
import pytest
import reads
import score
import stars
import summary
import sums
import sure
import torch
import torchfits
import train
import wise
from add_ground import FAR, OFF, apart, frames
from archive import Opened, patiently
from batches import Draw, Fields, knots, lay, loose, nodes, spline
from cameras import exposure_file, open_exposure, own_blurs, visit
from networks import (
    fitted,
    levelled,
    load,
    load_squares,
    load_sure,
    own_sky,
    passes,
    read,
    some,
)
from prepare import (
    FRAME,
    FULL,
    Prepared,
    between,
    confirmed,
    grid,
    inner_part,
    lattice,
    moved,
    pack,
)
from torchsky.experimental import _sums
from torchsky.experimental.learned import (
    ABOUT,
    FWHM,
    NUMBERS,
    Learned,
    Rule,
    Squares,
    Sure,
    down,
    last_solve,
)
from torchsky.experimental.record import (
    Exposure,
    Positive,
    Response,
    Sky,
    _knots,
    gather,
    infer,
    predict,
)
from torchsky.experimental.render import PSFModes
from torchsky.wcs import WCS
from train import Team

RA, DEC, SIZE = 40.0, -30.0, 24.0
FILTERS = {"F150W": (0.031, 2.2), "F277W": (0.063, 1.9)}  # arcsec per pixel, pixels


def table(fwhm_pixels: float) -> PSFModes:
    o = (torch.arange(81) - 40.0) / 4
    g = torch.exp(-4 * math.log(2) * (o[:, None] ** 2 + o**2) / fwhm_pixels**2)
    return PSFModes(g[None] / g.sum(), oversample=4, pixel_integrated=True)


def wcs(pixel: float, angle: float, dx: float, dy: float, n: int) -> dict:
    c, s = math.cos(angle), math.sin(angle)
    cd = {
        "CD1_1": -pixel * c,
        "CD1_2": pixel * s,
        "CD2_1": pixel * s,
        "CD2_2": pixel * c,
    }
    header = {k: v / 3600 for k, v in cd.items()}
    header |= {
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRPIX1": (n + 1) / 2 + dx,
        "CRPIX2": (n + 1) / 2 + dy,
    }
    return header | {"CRVAL1": RA, "CRVAL2": DEC, "NAXIS": 2, "NAXIS1": n, "NAXIS2": n}


@pytest.fixture(scope="module")
def field(tmp_path_factory):
    """Two filters, six exposures each, of some stars; written as ``prepare.py`` writes a field."""
    torch.manual_seed(0)
    stars = torch.cat(
        [24 * torch.rand(60, 2) - 12, torch.exp(1.5 * torch.randn(60, 1) + 1)], 1
    )
    folder, bands, exposures = tmp_path_factory.mktemp("fields"), {}, {}
    for band, (pixel, fwhm) in FILTERS.items():
        n = 768 if pixel < 0.05 else 384
        target = grid(RA, DEC, pixel / 2, SIZE)
        truth = torch.zeros(1, 1, *target.shape)
        cells = target.shape[0]
        for x, y, f in stars.tolist():
            f *= 1.5 if band == "F277W" else 1.0
            r = [
                (torch.arange(cells) - (cells - 1) / 2) * SIZE / cells - c
                for c in (x, y)
            ]
            truth[0, 0] += f * torch.exp(
                -4
                * math.log(2)
                * (r[1][:, None] ** 2 + r[0] ** 2)
                / (fwhm * pixel) ** 2
            )
        clean, raw = {}, {}
        for k in range(6):
            shift = torch.rand(2) * 7
            header = wcs(pixel, 0.3, float(shift[0]), float(shift[1]), n)
            e = Exposure(
                torch.zeros(n, n),
                torch.full((n, n), 0.04),
                header,
                Response(table(fwhm)),
                band,
            )
            x, y = _positions(e, target, cells)
            model = _spline_read(truth[0, 0], x, y)
            e = replace(
                e, data=model + 0.2 * torch.randn(n, n), mask=torch.rand(n, n) > 0.01
            )
            clean[f"{band}{k}"] = raw[f"{band}{k}"] = e
        sky = Sky(target, (band,), truth, None, None)
        exposures[band] = target, clean, truth[0, 0]
        one = dict.fromkeys(clean, 0.0)
        bands[band] = pack(
            Prepared(sky, raw, clean, one, one, fwhm * pixel, {}),
            torch.zeros(3, 2).double(),
            SIZE,
        )
    about = {"name": "made", "kind": "stars", "test": False}
    about |= {"ra": RA, "dec": DEC, "detector": "NRCB1"}
    seen = {"moved_arcsec": [0.0] * 6, "moved_again_arcsec": {}, "noise": [1.0] * 6}
    torch.save({"about": about, "size": SIZE, "bands": bands}, folder / "made.pt")
    (folder / "made.json").write_text(
        json.dumps(
            about
            | {"report": {b: seen | {"files": list(exposures[b][1])} for b in bands}}
        )
    )
    return folder, exposures


def _positions(e, target, cells):
    v, u = torch.meshgrid(
        *(torch.arange(n, dtype=torch.float64) for n in e.data.shape), indexing="ij"
    )
    return target.wcs.world_to_pixel(*WCS(dict(e.wcs)).pixel_to_world(u, v))


def _spline_read(image, x, y):
    size = image.shape[-1]
    x, y = (p.clamp(2, size - 4).float().flatten() for p in (x, y))
    index, share = nodes(x, y, torch.zeros(len(x), dtype=torch.long), size, spline)
    return (
        (knots(image[None]).flatten()[index] * share)
        .sum(1)
        .view(*(int(math.sqrt(len(x))),) * 2)
    )


def _middle(folder, band, target, size):
    """A patch whose cells are those in the middle of ``target``, and where they are there."""
    fields, cell = Fields([folder / "made.pt"]), SIZE / target.shape[0]
    f = fields.fields[0]
    b = f.bands[band]
    near, _ = b.near(np.zeros(2), np.eye(2), size * cell / 2)

    def sample(rng, count, size, draw, given=None):
        role = np.array([0, 0, 0, 0, 1, 2])[b.owner[near]]
        return f, np.zeros(2), np.eye(2), cell, [(band, b, near, role, 4)]

    fields.sample = sample
    draw = Draw(cells=size**2, sizes=(size,), messy=0.0)
    batch = fields.batch(np.random.default_rng(3), draw, count=1)
    batch.level[:] = 0
    first = target.shape[0] // 2 - size // 2
    return batch, slice(first, first + size), b.sigma * float(batch.unit)


def test_a_batch_adds_exposures_as_the_library_does(field):
    folder, exposures = field
    for band, (target, clean, _) in exposures.items():
        batch, middle, unit = _middle(folder, band, target, 256)
        laid = lay(batch)
        record = gather(list(clean.values())[:4], target)
        inner = slice(8, -8)
        w = record.weight[0, 0, 0, middle, middle] * unit**2
        d = record.data[0, 0, middle, middle] * unit
        for mine, theirs in ((laid.weight, w), (laid.data, d)):
            off = (mine[0, 0] - theirs)[inner, inner].abs().max()
            assert float(off) < 0.02 * float(theirs[inner, inner].abs().max())


@pytest.mark.parametrize("band", ["F150W", "F277W"])
def test_the_loss_is_least_at_the_true_sky_and_the_true_error(field, band):
    folder, exposures = field
    target, _, truth = exposures[band]
    batch, middle, unit = _middle(folder, band, target, 256)
    sky = truth[None, None, middle, middle] / unit

    def slopes(off: float, stated: float) -> tuple[float, float, float]:
        a = torch.tensor(off, requires_grad=True)
        v = torch.tensor(math.log(stated), requires_grad=True)

        def rule(data, weight, bands, levels):
            return sky + a, v.exp().expand_as(sky), []

        loss, report = train.score(rule, batch)
        loss.backward()
        return a.grad.item(), v.grad.item(), report["e2"].mean().item()

    (left, _, below), (flat, _, at), (right, _, above) = (
        slopes(off, 1.0) for off in (-1.0, 0.0, 1.0)
    )
    assert left < 0 < right and abs(flat) < 0.1 * right
    assert (below + above) / 2 - at == pytest.approx(1, abs=1e-3)  # without noise
    assert slopes(1.0, 0.5)[1] < 0 < slopes(1.0, 2.0)[1]


def test_the_loss_sees_an_error_that_neighbours_share(field):
    """Two skies are wrong by as much in every pixel: one by the same amount everywhere, one up and down."""
    folder, exposures = field
    target, _, truth = exposures["F277W"]
    batch, middle, unit = _middle(folder, "F277W", target, 256)
    sky = truth[None, None, middle, middle] / unit
    cells = torch.arange(256) // 8 % 2
    stripes = torch.sign(cells[:, None] - 0.5).expand(256, 256) * torch.sign(
        cells - 0.5
    )

    def slope(pattern: torch.Tensor, much: float) -> float:
        """Of the loss, as the error grows."""
        size = torch.tensor(much, requires_grad=True)

        def rule(data, weight, bands, levels):
            light, maps, found = sky, weight, []
            for level in range(7):
                found.insert(0, (level, light, 1 / maps.clamp(min=1e-3)))
                light, maps = down(light) / 4, down(maps)
            return sky + size * pattern, torch.ones_like(sky), found

        train.score(rule, batch)[0].backward()
        return size.grad.item()

    alike = torch.ones_like(stripes)
    assert slope(alike, 0.5) > 2 * slope(stripes, 0.5) > 0
    # the least loss is at the true sky, to four times the noise of the mean of the patch
    assert slope(alike, -0.06) < 0 < slope(alike, 0.06)


def test_every_other_sample_is_said_to_be_larger_than_it_is(field):
    """All that is an angle changes by one factor."""
    whole = Fields([field[0] / "made.pt"])
    draw = Draw(cells=16 * 2 * 256**2, sizes=(256,), zoom=8.0)
    b = whole.batch(np.random.default_rng(3), draw, count=2, given=1)
    bands = [whole.fields[0].bands[n.split(" ", 1)[1]] for n in b.names]
    fwhm, area = (
        torch.tensor([getattr(k, name) for k in bands]).view(-1, 2)
        for name in ("fwhm", "area")
    )
    factor = b.about.fwhm / fwhm
    torch.testing.assert_close(b.pixel / area.sqrt(), factor)
    sharp = b.about.fwhm.amin(1) / b.about.cell[:, 0]
    assert ((sharp > draw.sharp[0]) & (sharp < draw.sharp[1])).all()
    torch.testing.assert_close(factor[:, 0], factor[:, 1])
    told = (factor[:, 0].log().abs() < 1e-5).float().mean()
    assert 0.2 < told < 0.8 and factor.max() > 2 and factor.min() < 0.5


def test_exposures_may_end_at_a_line_and_the_others_go_on(field):
    whole = Fields([field[0] / "made.pt"])
    draw = Draw(cells=8 * 2 * 256**2, sizes=(256,), edges=1.0)
    b = whole.batch(np.random.default_rng(3), draw, count=2, given=1)
    none = torch.tensor([0.0, 0.0, 1.0])
    laid, whole = lay(b), lay(replace(b, edge=none.expand_as(b.edge)))
    some, cut = b.given > 0, (b.edge != none).any(-1)
    assert cut.any() and (some & ~cut).any() and not (cut & ~some).any()
    cells = torch.arange(256.0)
    across, along, end = b.edge.permute(2, 0, 1)[..., None, None]
    beyond = across * cells + along * cells[:, None] - end
    # a pixel is shared between cells that are up to two away along both sides
    far, near = (
        cut[..., None, None] & (beyond > 3),
        ~cut[..., None, None] | (beyond < -3),
    )
    assert whole.weight[far].any() and not laid.weight[far].any()
    torch.testing.assert_close(laid.weight[near], whole.weight[near])
    torch.testing.assert_close(
        laid.x, whole.x
    )  # what is to be predicted is still there


def test_positions_between_the_corners_are_exact_enough(field):
    _, exposures = field
    target, clean, _ = exposures["F277W"]
    e = next(iter(clean.values()))
    place = lattice(e, target, SIZE)
    x, y = _positions(e, target, target.shape[0])
    cells = target.shape[0]
    middle = (
        place[:, :-1, :-1] + place[:, 1:, 1:] + place[:, :-1, 1:] + place[:, 1:, :-1]
    )
    for p, q in zip((x, y), middle / 4, strict=True):
        exact = (p - (cells - 1) / 2) * SIZE / cells
        block = exact.unfold(0, 32, 32).unfold(1, 32, 32).mean((-1, -2))
        assert float((block - q).abs().max()) < 1e-3 * 0.063


@pytest.mark.parametrize("dx, dy", [(0.05, -0.02), (2.6, -2.1), (-19.0, 8.0)])  # arcsec
def test_a_filter_finds_its_place_on_another_however_far_it_is_off(dx, dy):
    n = round(40 / FRAME)
    generator = torch.Generator().manual_seed(5)
    x, y = torch.rand(2, 1500, generator=generator) * n
    flux = 30 / torch.rand(1500, generator=generator).clamp(min=0.05)

    def seen(x: torch.Tensor, y: torch.Tensor, width: float) -> SimpleNamespace:
        cells = torch.arange(n, dtype=torch.float32)
        across, along = (
            torch.exp(-(((cells - m[:, None]) / width) ** 2) / 2) for m in (x, y)
        )
        image = torch.einsum("k,kv,ku->vu", flux / width**2, along, across)
        image += torch.randn(n, n, generator=generator)
        return SimpleNamespace(mean=image[None, None])

    turn = 5e-4  # radian
    u = x + dx / FRAME + turn * (y - n / 2)
    fit, frame = between(seen(x, y, 1.0), seen(u, y + dy / FRAME, 2.0), n * FRAME)
    assert frame["tiles"] > 20
    want = torch.tensor([[dx, dy], [0.0, 0.0], [turn, 0.0]], dtype=torch.float64)
    torch.testing.assert_close(fit[0], want[0], atol=4e-3, rtol=0)
    torch.testing.assert_close(fit[1:], want[1:], atol=2e-4, rtol=0)


def starry(size: float, side: float, fwhm: float, shift=(0.0, 0.0)) -> Sky:
    """The middle of the same made-up sky of stars, ``side`` arcsec wide, seen with a blur of ``fwhm`` arcsec."""
    generator = torch.Generator().manual_seed(5)
    x, y = (torch.rand(2, 1500, generator=generator) - 0.5) * size
    flux = 1 / torch.rand(1500, generator=generator).clamp(min=0.05)
    target = grid(RA, DEC, fwhm / 3, side)
    n = target.shape[0]
    cells, width = (torch.arange(n) - (n - 1) / 2) * side / n, fwhm / FWHM
    across, along = (
        torch.exp(-(((cells - m[:, None]) / width) ** 2) / 2)
        for m in (x + shift[0], y + shift[1])
    )
    image = torch.einsum("k,kv,ku->vu", flux / width**2, along, across)
    image += 0.01 * image.std() * torch.randn(n, n, generator=generator)
    return Sky(target, ("",), image[None, None], None, None)


def test_a_field_from_the_ground_finds_its_place_among_sharper_filters():
    """Its blur is ten times theirs, and it is twice as wide. The air has moved its bluest filter."""
    size, shift, blue = 72.0, (0.21, -0.13), (0.21, 0.07)
    others = {
        "UVIS F438W": (starry(2 * size, size, 0.08), 0.08),
        "F115W": (starry(2 * size, size, 0.05), 0.05),
        "F200W": (starry(2 * size, size, 0.08), 0.08),
    }
    ground = {
        "MegaCam u.MP9301": (starry(2 * size, 2 * size, 1.0, blue), 1.0),
        "MegaCam i.MP9702": (starry(2 * size, 2 * size, 0.7, shift), 0.7),
        "MegaCam z.MP9801": (starry(2 * size, 2 * size, 0.7, shift), 0.7),
    }
    stars = {b: apart(b) for b in ground}
    found = frames(ground, others, size, 2 * size, stars, OFF)
    for name, place in zip(ground, (blue, shift, shift), strict=True):
        turn, frame = found[name]
        want = torch.tensor([place, (0.0, 0.0), (0.0, 0.0)], dtype=torch.float64)
        assert frame["own_tiles"] > 20 and frame["error_arcsec"] < 0.06
        assert (turn - want)[0].norm() < 0.04
        torch.testing.assert_close(turn[1:], want[1:], atol=1e-3, rtol=0)
    # one that shows nothing goes with the rest
    empty = {
        b: (replace(sky, mean=torch.randn_like(sky.mean)), width)
        for b, (sky, width) in ground.items()
    }
    name = "MegaCam z.MP9801"
    seen = ground | {name: empty[name]}
    turn, frame = frames(seen, others, size, 2 * size, stars, OFF)[name]
    assert "on" not in frame and (turn[0, 0] - shift[0]).abs() < 0.04
    # if none shows anything, only the stars tell where they are: well enough among themselves, but not for the others
    lost = frames(empty, others, size, 2 * size, stars, OFF)
    assert all(loose({"fwhm_arcsec": 1.0, "frame": f}) for _, f in lost.values())
    middle = {"MegaCam i.MP9702": ground["MegaCam i.MP9702"]}
    off = stars["MegaCam i.MP9702"]
    same = frames(empty | middle, middle, 2 * size, 2 * size, stars, off)
    assert list(same) == ["MegaCam u.MP9301", "MegaCam z.MP9801"]
    assert all(
        t[0].norm() < 0.05 and not loose({"fwhm_arcsec": 1.0, "frame": f})
        for t, f in same.values()
    )


@pytest.mark.parametrize("dx, dy, near", [(-3.2, 2.4, False), (-0.4, 0.3, True)])
def test_a_filter_from_the_ground_does_not_go_where_the_stars_do_not_allow_it(
    dx, dy, near
):
    """Most of its light is that of something else, which only it shows, or it was put together at a false place."""
    size, shift, name = 72.0, (0.1, -0.06), "MegaCam z.MP9801"
    others = {
        "F115W": (starry(2 * size, size, 0.05), 0.05),
        "F200W": (starry(2 * size, size, 0.08), 0.08),
    }
    ground = {
        "MegaCam r.MP9602": (starry(2 * size, 2 * size, 0.7, shift), 0.7),
        "MegaCam i.MP9702": (starry(2 * size, 2 * size, 0.7, shift), 0.7),
        name: (starry(2 * size, 2 * size, 0.7, (dx, dy)), 0.7),
    }
    stars = {b: apart(b) for b in ground}
    turn, frame = frames(ground, others, size, 2 * size, stars, OFF)[name]
    assert "on" not in frame and ("not_on" in frame or not near)
    want = torch.tensor(shift, dtype=torch.float64)
    torch.testing.assert_close(turn[0], want, atol=0.03, rtol=0)
    # unless the images have moved it as far when they put it together
    stars[name] = math.hypot(dx, dy) / FAR * 2
    turn, frame = frames(ground, others, size, 2 * size, stars, OFF)[name]
    want = torch.tensor([dx, dy], dtype=torch.float64)
    assert set(frame["on"]) == set(others) and "not_on" not in frame
    torch.testing.assert_close(turn[0], want, atol=0.03, rtol=0)


def test_a_filter_is_kept_if_its_place_is_known_to_an_eighth_of_its_blur():
    def row(tiles: int, scatter: float, width: float, **more) -> dict:
        frame = {"tiles": tiles, "scatter_arcsec": scatter} | more
        return {"fwhm_arcsec": width, "frame": frame}

    assert not loose({"fwhm_arcsec": 0.05})  # the others are put on this one
    assert not loose(row(64, 0.06, 0.13))  # known to 9 milliarcseconds
    assert loose(row(64, 0.06, 0.05))
    assert loose(row(8, 0.001, 0.13))
    # with the error of the filter that it is put on
    assert loose(row(64, 0.06, 0.13, error_arcsec=0.02))


def test_a_square_knows_how_much_of_it_an_exposure_covers(field):
    """Also when it is smaller than a block, as with the large pixels of Hubble's infrared camera."""
    band = Fields([field[0] / "made.pt"]).fields[0].bands["F277W"]
    turn = np.array([[math.cos(0.5), -math.sin(0.5)], [math.sin(0.5), math.cos(0.5)]])
    for half in (0.4, 2.0):
        for place in ((0.3, 0.2), (1.1, -0.7), (-2.0, 1.4)):
            assert band.near(np.array(place), turn, half)[1] == pytest.approx(
                1, abs=0.1
            )
    # the exposures reach 12 arcsec from the middle, turned by 0.3
    edge = 12.1 * np.array([math.cos(0.3), math.sin(0.3)])
    share = band.near(edge, np.array([[1.0, 0.0], [0.0, 1.0]]), 1.0)[1]
    assert (share > 0.2).all() and (share < 0.8).all()


# ------------------------------------------------------------------ Hubble
def chip(path, rows: int, columns: int) -> tuple[torch.Tensor, dict]:
    """A file with one chip, as Hubble's pipeline writes it, and what one electron of it is worth in MJy/sr."""
    pixel, seconds, level, read = 0.04, 400.0, 60.0, 3.0
    torch.manual_seed(1)
    light = torch.full((rows, columns), level)
    light[40:60, 50:70] += 3000.0
    data = light + (light + read**2).sqrt() * torch.randn(rows, columns)
    error = (data.clamp(min=0) + read**2).sqrt()
    flags = torch.zeros(rows, columns, dtype=torch.int16)
    flags[3, 5], flags[4, 6], flags[7, 8] = 64, 4, 4096 + 4
    header = wcs(pixel, 0.3, 0.0, 0.0, columns) | {"CRPIX2": (rows + 1) / 2}
    header |= {"EXTNAME": "SCI", "EXTVER": 1, "BUNIT": "ELECTRONS"}
    header |= {"PHOTPLAM": 8039.0, "PHOTFLAM": 1.5e-19}
    header |= {"CPDIS1": "LOOKUP", "DP1": "EXTVER: 1.0"}
    table = {"EXTNAME": "WCSDVARR", "EXTVER": 1}
    table |= {f"CRPIX{k}": 1.0 for k in (1, 2)} | {f"CRVAL{k}": 1.0 for k in (1, 2)}
    table |= {"CDELT1": columns - 1.0, "CDELT2": rows - 1.0}
    parts = [
        torchfits.TensorHDU(
            torch.zeros(1), {"NEXTEND": 4, "EXPTIME": seconds, "EXPSTART": 59000.0}
        ),
        torchfits.TensorHDU(data, header),
        torchfits.TensorHDU(error, {"EXTNAME": "ERR", "EXTVER": 1}),
        torchfits.TensorHDU(flags, {"EXTNAME": "DQ", "EXTVER": 1}),
        torchfits.TensorHDU(torch.full((2, 2), 0.5), table),
    ]
    torchfits.write(str(path), torchfits.HDUList(parts))
    jansky = 1.5e-19 * 8039.0**2 / 2.99792458e18 * 1e23 / seconds
    return data * jansky / 1e6 / (pixel / 206264.806) ** 2, header


def test_a_chip_of_hubble_is_opened_as_a_blank_sky_would_be(tmp_path):
    path, response = tmp_path / "iabc01aaq_flc.fits", Response(table(2.0))
    data, header = chip(path, 130, 160)
    ((name, x),) = hubble.open_exposure(path, "UVIS F814W", response).items()
    e = x.exposure
    assert name == "iabc01aaq_flc.fits[1]" and e.data.shape == (128, 160)
    assert [bool(e.keep[p]) for p in ((3, 5), (4, 6), (7, 8))] == [True, False, False]
    assert torch.allclose((e.data + x.level)[e.keep], data[:128][e.keep], rtol=1e-5)
    # one variance for the whole chip, bright or dark: that of 60 electrons and a reading noise of 3
    one = float(data[0, 0] / (e.data[0, 0] + x.level)) * x.light
    assert e.variance[e.keep] / one**2 == pytest.approx(69, rel=0.02)
    with pytest.raises(ValueError, match="not taken in UVIS F555W"):
        hubble.open_exposure(path, "UVIS F555W", response)
    # the lookup table moves every pixel by half of one, and a new pointing keeps it
    target = grid(RA, DEC, 0.02, SIZE)
    plain = lattice(replace(e, wcs=header), target, SIZE)
    place = lattice(e, target, SIZE)
    assert (place - plain).norm(dim=0) == pytest.approx(0.02, abs=1e-4)
    there = lattice(moved(e, 0.3, -0.2), target, SIZE)
    assert (there - place)[0] == pytest.approx(0.3, abs=1e-4)
    assert (there - place)[1] == pytest.approx(-0.2, abs=1e-4)


def test_cosmic_rays_go_and_stars_stay(field):
    target, clean, _ = field[1]["F150W"]
    torch.manual_seed(5)
    opened, exposures, hits = {}, {}, {}
    for name, e in zip(("a", "b", "c"), clean.values(), strict=False):
        hit = torch.rand(e.data.shape) < 0.01
        # 15 to 165 times the noise
        data = e.data + hit * (3 + 30 * torch.rand(e.data.shape))
        name = f"iabc01{name}aq_flc.fits[1]"
        exposures[name] = replace(e, data=data, band="UVIS F814W")
        opened[name], hits[name] = Opened(exposures[name], 0.0, 0.0, 0.0), hit
    kept = confirmed(opened, exposures, target)
    middle = slice(100, -100), slice(100, -100)
    for name, e in exposures.items():
        k, h, before = (m[middle] for m in (kept[name].keep, hits[name], e.keep))
        bright = before & ~h & (e.data[middle] > 1)
        assert float((k & h).sum() / (before & h).sum()) < 0.02
        assert float(k[before & ~h].float().mean()) > 0.97
        assert int(bright.sum()) > 100 and float(k[bright].float().mean()) > 0.9


# ------------------------------------------------------------------ the ground
BLUR = (
    1.3,
    1.6,
)  # standard deviations of the core along the rows and across them, pixels
HALO = 0.2  # share of the light in a round halo that is 2.5 times wider


def spill(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """The share of a line of light with this blur that a pixel ``x`` away takes."""
    a, b = ((x + side) / sigma / math.sqrt(2) for side in (0.5, -0.5))
    return (torch.erf(a) - torch.erf(b)) / 2


def starlight(up: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Stars ``(S, V, U)`` of unit light at distances ``(S, V)`` and ``(S, U)`` from the rows and columns."""
    core, halo = (
        torch.einsum("sv,su->svu", spill(up, a), spill(right, b))
        for a, b in (BLUR, (2.5 * BLUR[0],) * 2)
    )
    return (1 - HALO) * core + HALO * halo


def night(n: int = 704) -> SimpleNamespace:
    """An exposure of 30 bright stars among 250 faint ones, whose header is wrong, and what is true of it."""
    generator = torch.Generator().manual_seed(1)
    header = wcs(0.186, 0.0, 0.0, 0.0, n)
    xy = 60 + (n - 120) * torch.rand(280, 2, generator=generator, dtype=torch.float64)
    magnitude = 14 + 3 * torch.rand(280, generator=generator, dtype=torch.float64)
    magnitude[30:] += 4
    ra, dec = WCS(header).pixel_to_world(*xy.T)
    still = torch.zeros_like(ra)
    catalogue = torch.stack([ra, dec, still, still, still + 2016, magnitude], 1)
    turn = torch.tensor([[1.0, -2e-3], [2e-3, 1.0]], dtype=torch.float64)
    true = (xy - n / 2) @ turn.T + n / 2 + torch.tensor([23.4, -51.7])
    # colours: the magnitude tells the light to a tenth
    colour = 1 + 0.1 * torch.randn(280, generator=generator, dtype=torch.float64)
    light = 10 ** (-0.4 * (magnitude - 18)) * 2000 * colour
    a, gain = torch.arange(n, dtype=torch.float64), 0.5
    image = torch.einsum(
        "s,svu->vu", light, starlight(a - true[:, 1:], a - true[:, :1])
    )
    noise = torch.randn(n, n, generator=generator, dtype=torch.float64)
    e = Exposure(
        (image + (1 + gain * image).sqrt() * noise).float(),
        torch.ones(n, n),
        header,
        Response(torch.ones(1, 1, 1)),
        "MegaCam r.MP9601",
        time_mjd=57388.0,
    )
    return SimpleNamespace(
        exposure=e, gain=gain, catalogue=catalogue, true=true, light=light
    )


def test_stars_tell_the_blur_the_pointing_and_the_zero_point():
    sky = night()
    seen = stars.look([(sky.exposure, sky.gain)], sky.catalogue)
    a = (torch.arange(len(seen.table), dtype=torch.float64) - len(seen.table) // 2)[
        None
    ]
    blur = starlight(a / stars.FINE, a / stars.FINE)[0].float()
    assert (seen.table - blur).abs().max() < 0.03 * blur.max()
    assert (seen.table - blur).square().mean().sqrt() < 2e-3 * blur.max()
    there = stars.places(replace(sky.exposure, wcs=seen.headers[0]), sky.catalogue)
    on = ((sky.true > 0) & (sky.true < len(sky.exposure.data))).all(1)
    assert (there - sky.true)[on].square().mean().sqrt() < 0.02
    ratio = torch.tensor([v / float(sky.light[k]) for k, v in seen.light.items()])
    assert len(ratio) >= 12 and ratio.mean() == pytest.approx(1, abs=0.02)
    assert ratio.std() < 0.03 and 0.8 < seen.misfit < 1.3
    # of two detectors, one may be wrong by itself
    parts = []
    for columns, off in ((slice(0, 352), 0), (slice(352, 704), 80)):
        header = dict(sky.exposure.wcs) | {"NAXIS1": 352}
        header["CRPIX1"] -= columns.start
        header["CRPIX2"] += off
        values = (sky.exposure.data[:, columns], sky.exposure.variance[:, columns])
        e = replace(
            sky.exposure, data=values[0], variance=values[1], wcs=header, mask=None
        )
        parts.append((e, sky.gain))
    both = stars.look(parts, sky.catalogue)
    for (e, _), header, columns in zip(parts, both.headers, (0, 352), strict=True):
        there = stars.places(replace(e, wcs=header), sky.catalogue)
        true = sky.true - torch.tensor([columns, 0])
        on = ((true > 0) & (true < torch.tensor([352, 704]))).all(1)
        assert (there - true)[on].square().mean().sqrt() < 0.03
    other = sky.catalogue.clone()
    other[:, 1] = 2 * DEC - other[:, 1]  # the stars of another place
    with pytest.raises(ValueError, match="cannot be told from the rest"):
        stars.look([(sky.exposure, sky.gain)], other)


def test_headers_go_to_where_the_stars_are():
    """Two detectors of an exposure that is shifted, turned and stretched. One star is a wrong one."""
    generator = torch.Generator().manual_seed(3)
    headers = [wcs(0.2, 0.0, side, 30.0, 2000) for side in (-1100.0, 1100.0)]
    origins = torch.tensor([[h["CRPIX1"] - 1, h["CRPIX2"] - 1] for h in headers])
    turn = torch.tensor([[1.0002, -1e-3], [1e-3, 1.0002]], dtype=torch.float64)
    seen, there = [], []
    for row in range(24):
        place = 2000 * torch.rand(2, generator=generator, dtype=torch.float64)
        origin = origins[row % 2].double()
        there.append((place - origin) @ turn.T + origin + torch.tensor([31.0, -12.0]))
        spot = float(place[0]), float(place[1])
        seen.append(stars.Star(row, row % 2, spot, (0, 0), 1.0, 1.0, None, None))
    moved = torch.stack(there) - torch.tensor([s.place for s in seen])
    moved += 0.02 * torch.randn(moved.shape, generator=generator)
    moved[5] += 3.0
    fixed = stars.set_right(headers, origins.double(), seen, moved)
    for star, true in zip(seen, there, strict=True):
        world = WCS(headers[star.part]).pixel_to_world(
            *torch.tensor(star.place)[:, None]
        )
        now = torch.cat(WCS(fixed[star.part]).world_to_pixel(*world))
        assert (now - true).norm() < 0.06


def test_a_distorted_image_can_be_turned():
    _, header = cut("ccd00", True)
    header = megacam.laid_out(header)
    turn = torch.tensor([[1.003, -2e-3], [4e-3, 0.998]], dtype=torch.float64)
    shift = torch.tensor([5.0, -7.0], dtype=torch.float64)
    xy = 4000 * torch.rand(50, 2, dtype=torch.float64)
    there = WCS(stars.turned(header, turn, shift)).pixel_to_world(
        *(xy @ turn.T + shift).T
    )
    for a, b in zip(there, WCS(header).pixel_to_world(*xy.T), strict=True):
        torch.testing.assert_close(a, b, atol=1e-9, rtol=0)  # degrees


def test_exposures_with_blurs_and_headers_of_their_own_come_out_with_one_blur(
    monkeypatch,
):
    """Their pixels differ in size and turn, like those of the detectors of a camera, and so does the mean blur on them."""
    name, n, generator = "MegaCam r.MP9601", 224, torch.Generator().manual_seed(4)
    ra, dec = (
        middle + 20 / 3600 * (2 * torch.rand(60, generator=generator).double() - 1)
        for middle in (RA, DEC)
    )
    flux = 3000 * torch.rand(60, generator=generator).double() ** 3
    widths, gain = [1.7, 1.75, 1.8, 1.85, 1.9], 0.5  # pixels, variance per unit
    a = (torch.arange(97, dtype=torch.float64) - 48) / stars.FINE

    def light(header: dict, width: float) -> torch.Tensor:
        x, y = WCS(header).world_to_pixel(ra, dec)
        o = torch.arange(n, dtype=torch.float64)
        across, along = (spill(o - at[:, None], width) for at in (x, y))
        return torch.einsum("s,sv,su->vu", flux, along, across).float()

    opened, seen = {}, {}
    for k, width in enumerate(widths):
        shift = 8 * torch.rand(2, generator=generator)
        header = wcs(0.186 * (1 + 0.004 * k), 0.008 * k, *shift.tolist(), n)
        own, table = light(header, width), spill(a, width)[:, None] * spill(a, width)
        e = Exposure(
            own + (1 + gain * own).sqrt() * torch.randn(n, n, generator=generator),
            torch.ones(n, n),
            header | {"CRPIX1": header["CRPIX1"] + 0.2 * (k - 2)},  # 0.04 arcsec
            megacam.blurred_by(table),
            name,
            time_mjd=57388.0 + k,
        )
        opened[f"{k}p[ccd22]"] = Opened(e, gain, 0.0, 57388.0 + k)
        mean = torch.stack([light(header, w) for w in widths]).mean(0)
        seen[f"{k}p[ccd22]"] = own, mean
    table = torch.stack([spill(a, w)[:, None] * spill(a, w) for w in widths]).mean(0)
    band = opened, megacam.blurred_by(table), 2.355 * 1.8 * 0.186, {}
    monkeypatch.setattr(prepare, "open_band", lambda *_: band)
    options = SimpleNamespace(size=36.0, scratch=None, files=None)
    field = {"name": "made", "ra": RA, "dec": DEC, "bands": {name: {"files": []}}}
    made = prepare.one_band(name, field, options)
    assert list(made.clean) == list(opened)
    for f, (own, mean) in seen.items():
        e, change = made.clean[f], own - mean
        left, blank = e.data - mean, e.keep & (mean < 0.1)
        assert left[blank].std() == pytest.approx(1, abs=0.03)
        if f[0] in "04":  # the sharpest and the most blurred
            share = (left * change)[e.keep].sum() / change[e.keep].square().sum()
            assert share.abs() < 0.35
    packed = prepare.pack(made, torch.zeros(3, 2, dtype=torch.float64), 36.0)
    assert (packed["weight"] > 0).any((1, 2, 3, 4)).all()


def test_a_blur_that_no_table_tells_comes_with_the_field(field, tmp_path):
    name, blur = "MegaCam r.MP9601", stars.round_profile(97, 4.0).float()
    whole = torch.load(field[0] / "made.pt", weights_only=True)
    whole["bands"] = {name: whole["bands"]["F277W"] | {"table": blur}}
    torch.save(whole, tmp_path / "made.pt")
    report = json.loads((field[0] / "made.json").read_text())
    report["report"] = {name: report["report"]["F277W"]}
    (tmp_path / "made.json").write_text(json.dumps(report))
    _, filters = score.open_field(tmp_path / "made.pt", tmp_path, "cpu")
    psf = filters[name].exposures[0].response.psf
    assert psf.oversample == stars.FINE and torch.equal(psf.modes[0], blur)


def cut(name: str, upside_down: bool) -> tuple[torch.Tensor, dict]:
    """A part of a detector of MegaCam, as the archive cuts it out of an exposure."""
    known, sign = megacam.LAYOUT[name], -1 if upside_down else 1
    pixel = 0.187 / 3600
    header = {"EXTNAME": name, "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN"}
    header |= {"CRVAL1": RA, "CRVAL2": DEC, "CUNIT1": "deg", "CUNIT2": "deg"}
    axis = (torch.tensor(known["axis"]) + torch.tensor(known["moved"])).tolist()
    header |= {"CRPIX1": axis[0] - 700, "CRPIX2": axis[1] - 900}
    header |= {"CD1_1": -sign * pixel, "CD1_2": 1e-8, "CD2_1": 1e-8}
    header |= {"CD2_2": sign * pixel, "FILTER": "r.MP9601", "MJD-OBS": 56507.6}
    header |= {"PHOT_C": 25.9, "PHOT_K": -0.1, "AIRMASS": 1.5, "EXPTIME": 100.0}
    header |= {"GAIN": 1.6, "RDNOISE": 4.0, "SATURATE": 60000.0}
    generator = torch.Generator().manual_seed(2)
    counts = 500 + (500 / 1.6 + 2.5**2) ** 0.5 * torch.randn(
        130, 170, generator=generator
    )
    counts[100:103, 40:43] += 5000.0
    counts[20, 30], counts[21, 31] = 0.0, 59000.0  # not seen, and nearly full
    return counts, header


def test_a_detector_of_megacam_is_opened_as_a_blank_sky_would_be(tmp_path):
    names = {"ccd00": True, "ccd22": False}
    parts = [cut(name, down) for name, down in names.items()]
    path = tmp_path / "1234567p.fits"
    images = [torchfits.TensorHDU(counts, header) for counts, header in parts]
    torchfits.write(
        str(path), torchfits.HDUList([torchfits.TensorHDU(torch.zeros(1)), *images])
    )
    opened = megacam.detectors(path, "MegaCam r.MP9601")
    assert list(opened) == [f"1234567p[{name}]" for name in names]
    # a count per second is a star of magnitude 25.9 - 0.1 * (1.5 - 1)
    jansky = 3631 * 10 ** (-0.4 * 25.85) / 100
    unit = jansky / 1e6 / (0.186 / 206264.806) ** 2
    for (counts, header), o in zip(parts, opened.values(), strict=True):
        e = o.exposure
        assert e.data.shape == (128, 160) and int((~e.keep).sum()) == 2
        assert o.level == pytest.approx(500 * unit, rel=0.02)  # of the darkest part
        variance = (500 / 1.6 + 6.25) * unit**2
        assert e.variance.mean() == pytest.approx(variance, rel=0.03)
        assert o.light == pytest.approx(unit / 1.6)
        # turned or not, the star is where the header of the archive has it, but for the distortion
        v, u = divmod(int(torch.where(e.keep, e.data, 0.0).argmax()), 160)
        assert e.wcs["CD1_1"] > 0
        where = (torch.tensor([float(c)]) for c in (u, v))
        x, y = WCS(megacam.laid_out(header)).world_to_pixel(
            *WCS(e.wcs).pixel_to_world(*where)
        )
        assert 40 <= round(float(x)) <= 42 and 100 <= round(float(y)) <= 102
    with pytest.raises(ValueError, match="not taken in MegaCam g.MP9401"):
        megacam.detectors(path, "MegaCam g.MP9401")


def test_a_linear_header_gets_the_distortion_of_the_camera():
    """The archive's header is the best linear one, so the rest has no linear part. In the corner of the
    camera it is up to 9 pixels."""
    _, header = cut("ccd00", True)
    x, y = (
        torch.linspace(float(a), float(b), 25)
        for a, b in (megacam.COLUMNS, megacam.ROWS)
    )
    xy = torch.cartesian_prod(x, y).double() - torch.tensor(
        [700.0, 900.0]
    )  # of the part
    world = WCS(megacam.laid_out(header)).pixel_to_world(*xy.T)
    off = torch.stack(WCS(header).world_to_pixel(*world), 1) - xy
    plane = torch.cat([torch.ones(len(xy), 1), xy], 1).double()
    assert (plane @ torch.linalg.lstsq(plane, off).solution).abs().max() < 0.02
    assert 8 < off.norm(dim=1).max() < 10
    # a header that nobody has calibrated gets the place of the detector first
    known = megacam.LAYOUT["ccd00"]
    blank = header | {"CD1_2": 0.0, "CD2_1": 0.0}
    right = blank | {
        f"CRPIX{k + 1}": blank[f"CRPIX{k + 1}"] + known["moved"][k] for k in (0, 1)
    }
    names = ("CD1_1", "CD1_2", "CD2_1", "CD2_2")
    right |= dict(zip(names, known["matrix"], strict=True))
    a, b = (megacam.laid_out(h) for h in (blank, right))
    assert [a[k] for k in (*names, "CRPIX1", "CRPIX2")] == pytest.approx(
        [b[k] for k in (*names, "CRPIX1", "CRPIX2")]
    )


def test_exposures_with_like_blurs_go_together_and_clouds_are_taken_out():
    assert megacam.alike([5.0, 9.0, 5.2, 5.5, 5.7]) == [0, 2, 3]
    assert megacam.alike([5.0, 5.1, 5.2, 5.3], most=3) == [0, 1, 2]
    light = {k: 10.0 ** (1 + k / 4) for k in range(9)}
    share = [1.0, 0.75, 1.0, 1.02]
    nights = [
        SimpleNamespace(
            stars=SimpleNamespace(
                light={k: g * v for k, v in light.items() if k % 4 != j}
            )
        )
        for j, g in enumerate(share)
    ]
    found = torch.tensor(megacam.gains(nights))
    assert found / found[0] == pytest.approx(torch.tensor(share), rel=1e-3)


# ------------------------------------------------------------------ surveys from space
def images(shape: tuple[int, int], level: float, share: float) -> list[torch.Tensor]:
    """Values with a star, on a level with a variance of 25, the noise that an archive states, and flags. A unit of
    light adds ``share`` to the variance, and the archive takes the light from the noisy value itself."""
    generator = torch.Generator().manual_seed(6)
    data = level + 5 * torch.randn(shape, generator=generator)
    data[100:103, 40:43] += 4000.0
    flags = torch.zeros(shape, dtype=torch.int32)
    flags[20, 30], flags[21, 31] = 1, 8
    return [data, (25 + share * (data - level)).sqrt(), flags]


def test_an_exposure_of_wise_is_opened_as_a_blank_sky_would_be(tmp_path):
    header = wcs(2.75, 0.4, 0.0, 0.0, 200) | {"MAGZP": 20.5, "MJD_OBS": 55300.5}
    header |= {"EQUINOX": 2000.0, "RADECSYS": "FK5"}
    data, noise, flags = images((200, 200), 30.0, 1 / 3.2)
    for end, image in (("int", data), ("unc", noise), ("msk", flags)):
        path = tmp_path / f"05693b153-w1-{end}-1b.fits"
        torchfits.write(
            str(path), torchfits.HDUList([torchfits.TensorHDU(image, header)])
        )
        if end != "int":
            packed = gzip.compress(path.read_bytes())
            path.with_name(f"{path.name}.gz").write_bytes(packed)
    path, response = tmp_path / "05693b153-w1-int-1b.fits", Response(table(2.0))
    x = wise.open_exposure(path, "WISE W1", response)
    e, unit = x.exposure, 309.540 * 10 ** (-0.4 * 20.5) / (2.75 / 206264.806) ** 2 / 1e6
    assert e.data.shape == (192, 192) and e.time_mjd == 55300.5
    assert not e.keep[20, 30] and not e.keep[21, 31] and int((~e.keep).sum()) == 2
    assert x.light == pytest.approx(unit / 3.2)
    assert x.level == pytest.approx(30 * unit, rel=0.05)
    assert torch.allclose((e.data + x.level)[e.keep], (data[:192, :192] * unit)[e.keep])
    assert e.variance.mean() / unit**2 == pytest.approx(25, rel=0.05)
    assert e.variance[101, 41] / unit**2 == pytest.approx(25, rel=0.05)
    with pytest.raises(ValueError, match="not taken in WISE W2"):
        wise.open_exposure(path, "WISE W2", response)


def euclid_file(camera: str, share: float) -> tuple[bytes, list[list[torch.Tensor]]]:
    """An exposure with two detectors, as the archive keeps it, and the images of these."""
    top = {
        "MJD-OBS": 60530.25,
        "RA": RA,
        "DEC": DEC,
        "EXPTIME": 87.2,
        "ELAPTIME": 112.0,
    }
    parts, seen = [torchfits.TensorHDU(torch.zeros(1), top)], []
    for k in range(2):
        header = wcs(0.3 if camera == "NIR" else 0.1, 0.2, 0.0, 0.0, 128)
        header |= {"CRVAL2": DEC + k / 60, "CRPIX2": 144.5}
        header |= {"ZPAB": 30.0} if camera == "NIR" else {"FLXSCALE": 1e-3, "GAIN": 4.0}
        seen.append(images((288, 128), 30.0 + k, share))
        for image, name in zip(seen[-1], ("SCI", "RMS", "DQ"), strict=True):
            about = header | {"EXTNAME": f"{k + 1}.{name}"}
            parts.append(torchfits.TensorHDU(image, about))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "whole.fits"
        torchfits.write(str(path), torchfits.HDUList(parts))
        return path.read_bytes(), seen


@pytest.mark.parametrize(
    "name, band, unit, share",
    [
        ("EUC_NIR_W-CAL-IMAGE_H-100-0_x", "Euclid H", 10 ** (-0.4 * 6.1), 87.2 / 112),
        ("EUC_VIS_SWL-DET-000100-00-1-0_x", "Euclid VIS", 1e-3, 1 / 4),
    ],
)
def test_some_rows_of_a_detector_of_euclid_are_fetched_and_opened(
    name, band, unit, share, tmp_path, monkeypatch
):
    whole, seen = euclid_file(name[4:7], share)
    asked = []

    def ask(url: str, span: tuple[int, int]) -> bytes:
        asked.append((url, span[1] - span[0]))
        return whole[slice(*span)]

    monkeypatch.setattr(euclid, "ask", ask)
    part = f"{name}[1][64:192]"
    path = exposure_file(part, tmp_path)
    folder = "NIR/100" if "NIR" in name else "VIS_QUAD/100"
    assert {url for url, _ in asked} == {f"{euclid.ARCHIVE}/dr1/{folder}/{name}.fits"}
    assert max(size for _, size in asked) < len(whole) / 6
    asked.clear()
    assert exposure_file(part, tmp_path) == path and not asked
    for k, image in enumerate(seen[1]):
        torch.testing.assert_close(torchfits.read(str(path), hdu=k + 1), image[64:192])
    ((_, x),) = open_exposure(path, band, Response(table(1.7))).items()
    e, pixel = x.exposure, 0.3 if "NIR" in name else 0.1
    unit = unit * 1e-12 / (pixel / 206264.806) ** 2
    assert e.keep.all() and e.time_mjd == 60530.25  # the flags are on other rows
    assert x.level == pytest.approx(31 * unit, rel=0.05)
    assert x.light == pytest.approx(share * unit, rel=1e-6)
    assert e.variance.std() < 0.001 * e.variance.mean()
    assert e.variance.mean() / unit**2 == pytest.approx(25, rel=0.05)
    # the star is where the header of the whole detector has it
    row, column = divmod(int(e.data.argmax()), 128)
    assert 36 <= row <= 38 and 40 <= column <= 42
    first = wcs(pixel, 0.2, 0.0, 0.0, 128) | {"CRVAL2": DEC + 1 / 60, "CRPIX2": 144.5}
    at = [torch.tensor([float(k)]) for k in (column, row)]
    mine = WCS(e.wcs).pixel_to_world(*at)
    whole_one = WCS(first).pixel_to_world(at[0], at[1] + 64)
    torch.testing.assert_close(mine, whole_one, atol=1e-9, rtol=0)


@pytest.mark.parametrize("band, name", [("Euclid VIS", "VIS"), ("Euclid H", "NIR")])
def test_the_pixels_beside_a_cosmic_ray_do_not_count(band, name, tmp_path):
    """The visible camera has a flag for it. Of any other flag that spoils a value, only the value itself is left out."""
    whole, _ = euclid_file(name, 0.25)
    (path := tmp_path / "whole.fits").write_bytes(whole)
    parts = [(torchfits.read(str(path), hdu=k), k) for k in range(4)]
    headers = [dict(torchfits.read_header(str(path), k)) for _, k in parts]
    flags = torch.zeros_like(parts[3][0])
    flags[50, 60], flags[80, 90], flags[120, 20] = 1 | euclid.COSMIC, 1 | 2, 64
    images = [m for m, _ in parts[:3]] + [flags]
    out = tmp_path / "marked.fits"
    hdus = map(torchfits.TensorHDU, images, headers)
    torchfits.write(str(out), torchfits.HDUList(list(hdus)))
    ((_, x),) = open_exposure(out, band, Response(table(1.7))).items()
    lost = {tuple(p) for p in (~x.exposure.keep).nonzero().tolist()}
    beside = {(50 + i, 60 + j) for i in (-1, 0, 1) for j in (-1, 0, 1)}
    assert lost == (beside if name == "VIS" else {(50, 60)}) | {(80, 90)}


def test_the_upside_down_detectors_of_euclid_see_the_blur_upside_down(
    field, tmp_path, monkeypatch
):
    """The blur of the infrared camera has three corners, which are lost if all tables are taken as they are."""
    o = torch.arange(25.0) - 12
    three = torch.cos(3 * torch.atan2(o[:, None] + 0 * o, o + 0 * o[:, None]))
    r2 = o[:, None] ** 2 + o**2
    upright = torch.exp(-r2 / 18) * (1 + three * (r2 / 200).clamp(max=0.1))
    names = [f"DET{row}{column}" for column in (1, 2) for row in (1, 2, 3, 4)]
    headers = [{}] + [{"EXTNAME": f"{name}.PSF"} for name in names]
    tables = [upright.flip(0, 1) if name[3] in "34" else upright for name in names]
    path = tmp_path / euclid.BLURS["H"].rsplit("/", 1)[1]
    hdus = map(torchfits.TensorHDU, [torch.zeros(1), *tables], headers)
    torchfits.write(str(path), torchfits.HDUList(list(hdus)))
    # in the exposures too, the detectors come in this order
    files = [f"EUC_NIR_W-CAL-IMAGE_H-100-0_x[{k}][0:96]" for k in range(8)]
    found = own_blurs("Euclid H", files, "", tmp_path)
    for blur, one in zip(found, tables, strict=True):
        mine = blur.psf.modes[0]
        torch.testing.assert_close(mine / mine.sum(), one / one.sum())
        assert blur.psf.oversample == euclid.FINE["H"]
    assert len({id(blur) for blur in found}) == 2  # which saves work
    monkeypatch.setattr(euclid, "blur", lambda *a: a)
    files = [f"EUC_VIS_SWL-DET-000100-00-1-0_x[{k}][0:96]" for k in range(8)]
    seen = own_blurs("Euclid VIS", files, "", tmp_path)
    assert seen == [("Euclid VIS", tmp_path, False)] * 8
    # each exposure of a field gets its own
    kinds = {b: [Response(table(w)) for w in (2.0, 2.5)] for b in FILTERS}
    monkeypatch.setattr(
        score,
        "own_blurs",
        lambda b, files, *_: [kinds[b][int(f[-1]) % 2] for f in files],
    )
    _, opened = score.open_field(field[0] / "made.pt", None, "cpu")
    for band, f in opened.items():
        for k, e in enumerate(f.exposures):
            assert e.response is f.exposures[k % 2].response
            assert torch.equal(e.response.psf.modes, kinds[band][k % 2].psf.modes)
    monkeypatch.setattr(score, "own_blurs", lambda b, *_: kinds[b])
    with pytest.raises(ValueError, match="does not hold the files"):
        score.open_field(field[0] / "made.pt", None, "cpu")


def test_a_filter_without_a_table_gets_a_mix_of_its_neighbours(tmp_path):
    """Its blur is as wide as its wavelength says. ACS has tables for the time before its repair and after it."""

    def write(name: str, width: float) -> None:
        o = torch.arange(101.0) - 50
        one = torch.exp(-(o[:, None] ** 2 + o**2) / (2 * width**2))
        torchfits.write(
            str(tmp_path / f"STDPSF_{name}.fits"), torch.stack([one, 3 * one])
        )

    def width(blur: Response) -> float:
        m, o = blur.psf.modes[0], torch.arange(101.0) - 50
        return float((m.sum(0) * o**2).sum() / m.sum()) ** 0.5

    for near in ("F277W", "F356W"):
        write(f"NRCBL_{near}", 4.0 * filters.FILTERS[near][0])
    (mixed,) = own_blurs("F335M", ["a", "b"], "NRCB1", tmp_path, [6e4, 6e4])
    assert width(mixed) == pytest.approx(4.0 * filters.FILTERS["F335M"][0], rel=0.01)
    write("ACSWFC_F606W", 6.0)
    write("ACSWFC_F606W_SM4", 7.0)
    files = ["a_flc.fits", "b_flc.fits", "c_flc.fits"]
    old, new, last = own_blurs("ACS F606W", files, "", tmp_path, [5.3e4, 5.6e4, 6e4])
    assert new is last
    assert [width(b) for b in (old, new)] == pytest.approx([6.0, 7.0], rel=0.01)


def test_a_first_sky_tells_the_noise_and_the_pointing_of_its_exposures(field):
    """Exposures that state too little noise get what there is, with one factor for all of a filter. One that points a
    little beside the others is moved back, and so is one whose pointing is no header."""
    for (target, clean, _), low in zip(field[1].values(), (0.6, 1.5), strict=True):
        few = [replace(e, variance=e.variance * low) for e in clean.values()][:3]
        (sky,) = passes(few, target, Learned(), 1)
        for e, now in zip(few, levelled(few, sky), strict=True):
            assert float(now.variance.mean()) == pytest.approx(0.04, rel=0.06)
            assert now.data is e.data and now.keep.equal(e.keep)
    off = 0.008
    few[1] = prepare.moved(few[1], 0.0, off)
    few[2] = replace(
        few[2], wcs=SimpleNamespace(pixel_to_world=WCS(few[2].wcs).pixel_to_world)
    )
    nothing = replace(few[0], mask=torch.zeros_like(few[0].keep))
    (sky,) = passes(few, target, Learned(), 1)
    x = torch.tensor([200.0]).double()
    first, second, third, none = fitted([*few, nothing], sky)
    here = [WCS(dict(e.wcs)) for e in (few[1], second)]
    north = [float(w.pixel_to_world(x, x)[1]) * 3600 for w in here]
    assert north[0] - north[1] == pytest.approx(off, abs=0.4 * off)
    for before, e in (few[0], first), (few[2], third):
        a, b = (
            getattr(q.wcs, "pixel_to_world", None) or WCS(q.wcs).pixel_to_world
            for q in (before, e)
        )
        assert abs(float(a(x, x)[1] - b(x, x)[1])) * 3600 < 0.4 * off
        assert float(e.variance.mean()) == pytest.approx(0.04, rel=0.06)
    assert none.wcs is nothing.wcs and fitted([], sky) == []


def test_the_noise_of_a_field_is_written_beside_it(field, tmp_path, monkeypatch):
    """The field may lie in another folder, with a link where it is read. What is there already stays. The light of a
    source adds the same noise as before."""
    here, there, scratch = (tmp_path / n for n in ("links", "prepared", "blur"))
    here.mkdir(), there.mkdir()
    for path in field[0].iterdir():
        shutil.copy(path, there)
        (here / path.name).symlink_to(there / path.name)
    monkeypatch.setattr(noise, "load", lambda *_: None)
    monkeypatch.setattr(noise, "load_sure", lambda *_: None)
    monkeypatch.setattr(noise, "Learned", lambda **_: Learned())
    monkeypatch.setattr(noise, "CELLS", 300)
    monkeypatch.setattr(
        score, "own_blurs", lambda b, *_: [Response(table(FILTERS[b][1]))]
    )
    before = score.open_field(here / "made.pt", scratch, "cpu")[1]
    words = ["noise.py", str(here), "rule.pt", "sure.pt", str(scratch)]
    monkeypatch.setattr(sys, "argv", words)
    noise.main()
    out = there / "made.noise"
    found = json.loads(out.read_text())
    assert found == {b: pytest.approx(1.0, rel=0.06) for b in FILTERS}
    out.write_text(json.dumps({"F277W": 1.5}))
    noise.main()
    assert json.loads(out.read_text()) == {"F277W": 1.5}
    after = score.open_field(here / "made.pt", scratch, "cpu")[1]
    for b, more in {"F150W": 1.0, "F277W": 1.5}.items():
        old, new = before[b].exposures[0], after[b].exposures[0]
        torch.testing.assert_close(new.variance, old.variance * more)
        torch.testing.assert_close(new.photon, old.photon)


def test_a_blur_with_few_values_gets_the_ones_between():
    """Waves with at least two values each are known everywhere, and this blur has hardly any that are shorter."""

    def light(o: torch.Tensor) -> torch.Tensor:
        return torch.exp(-(o[:, None] ** 2 + o**2) / (2 * 1.5**2))

    few = light(torch.arange(-10, 11, dtype=torch.float64))
    many = light(torch.arange(-40, 41, dtype=torch.float64) / 4)
    torch.testing.assert_close(euclid.finer(few, 4), many, atol=1e-4, rtol=0)


def test_what_passes_in_front_of_the_sky_is_marked():
    generator, width = torch.Generator().manual_seed(7), 1.2
    noise = torch.randn(300, 300, generator=generator)
    o = torch.arange(300) - 150.0
    faint = 4 * torch.exp(-(o[:, None] ** 2 + o**2) / (2 * width**2))
    one, sure = torch.ones(300, 300), torch.zeros(300, 300)
    marked = prepare.passing(noise + faint, one, sure, width)
    core = faint > 1.2
    assert marked[core].all() and int(marked.sum()) < 4 * int(core.sum())
    # not if the sky may be wrong by as much
    assert not prepare.passing(noise + faint, one, sure + 4.0**2, width).any()
    # and no value is no reason
    holes = torch.where(core, math.nan, noise)
    assert not prepare.passing(holes, one, sure, width).any()


def test_stray_light_in_one_exposure_is_left_out(field):
    target, clean, truth = field[1]["F150W"]
    exposures = {f: replace(e, band="Euclid VIS") for f, e in clean.items()}
    sky = Sky(target, ("Euclid VIS",), truth[None, None], None, None)
    strip = torch.zeros(768, 768, dtype=torch.bool)
    strip[640:704] = True
    bad = next(iter(exposures))
    e = exposures[bad]
    exposures[bad] = replace(e, data=e.data + 0.1 * strip)  # half of the noise
    prepare_patch = {"PIXEL": {"Euclid VIS": 0.031}, "camera": lambda band: band}
    with pytest.MonkeyPatch.context() as patch:
        for name, value in prepare_patch.items():
            patch.setattr(prepare, name, value)
        kept = prepare.outvoted(exposures, sky, target, SIZE)
    place = prepare.touched(lattice(e, target, SIZE), SIZE)
    for f, e in exposures.items():
        here = prepare.on_pixels(place, e)
        gone = here & ~kept[f].keep
        if f == bad:
            assert float(gone[here & strip].float().mean()) > 0.9
            assert float(gone[here & ~strip].float().mean()) < 0.05
        else:
            assert float(gone[here].float().mean()) < 0.01


@pytest.mark.parametrize("count", [2, 4])
def test_light_that_one_exposure_alone_shows_is_left_out(field, count):
    """A cosmic ray makes the common sky show a star, which would hide it from a comparison with that sky."""
    target, clean, _ = field[1]["F150W"]
    exposures = dict(list(clean.items())[:count])
    bad, *others = exposures
    e = exposures[bad]
    dark = predict(infer(gather(exposures.values(), target), Positive(25)), e) < 0.02
    near = torch.zeros_like(dark)
    near[300:460, 300:460] = True
    (v, u), (low_v, low_u) = (dark & near & e.keep).nonzero()[[1000, 9000]].tolist()
    data = e.data.clone()
    data[v, u : u + 2] += torch.tensor([10.0, 4.0])
    data[low_v, low_u] -= 6.0
    mask = e.mask.clone()
    mask[v, u : u + 2] = True
    exposures[bad] = replace(e, data=data, mask=mask)
    sky = infer(gather(exposures.values(), target), Positive(25))
    kept = prepare.contradicted(exposures, dict.fromkeys(exposures, 0.0), sky)
    gone = {f: e.keep & ~kept[f].keep for f, e in exposures.items()}
    assert gone[bad][v, u : u + 2].all()
    # of two exposures nothing tells that the lower value is wrong, and it takes the other one with it
    assert bool(gone[bad][low_v, low_u]) == (count > 2)
    assert int(gone[bad].sum()) <= 5
    assert sum(int(gone[f].sum()) for f in others) <= (2 if count > 2 else 12)


def test_surveys_stay_where_their_archive_has_them(field):
    target, clean, _ = field[1]["F277W"]
    levels = dict(zip(clean, (0.3, -0.2, 0.0, 0.1, 0.05, -0.1), strict=True))
    off = {
        f: replace(e, data=e.data + levels[f], band="WISE W1") for f, e in clean.items()
    }
    on = {f: prepare.touched(lattice(e, target, SIZE), SIZE) for f, e in off.items()}
    out, _, far = prepare.settle(off, on, [], target, False)
    assert not far and all(out[f].wcs is off[f].wcs for f in off)
    left = [float((out[f].data - clean[f].data).mean()) for f in off]
    assert max(left) - min(left) < 0.02  # a tenth of the noise


def test_a_visit_is_the_time_over_which_a_telescope_does_not_turn():
    of_one = {
        "jw01234001001_02101_00001_nrcb1_cal.fits": "jw01234001001",
        "iabc01aaq_flc.fits[1]": "iabc01",
        "1234567p[ccd22]": "1234567p",
        "05693b153-w1-int-1b.fits": "05693b153",
        "EUC_NIR_W-CAL-IMAGE_H-100-0_x[5][320:800].fits": "EUC_NIR100",
        "EUC_VIS_SWL-DET-000100-00-1-0_x[7][0:64].fits": "EUC_VIS100",
    }
    assert {name: visit(name) for name in of_one} == of_one


def test_the_places_of_the_surveys_are_spread_over_the_sky():
    chosen = wise.places()
    assert len({name for name, *_ in chosen}) == 60
    assert sum(test for _, test, *_ in chosen) == 12
    for at in ([p[2:] for p in chosen], [p[1:] for p in euclid.places()[3:]]):
        ra, dec = torch.tensor(at, dtype=torch.float64).deg2rad().T
        unit = torch.stack([ra.cos() * dec.cos(), ra.sin() * dec.cos(), dec.sin()])
        apart = torch.rad2deg(torch.acos((unit.T @ unit).clamp(-1, 1)))
        apart.fill_diagonal_(180)
        # degrees to the nearest other one
        assert apart.min() > 0.6 * math.degrees(math.sqrt(4 * math.pi / len(at)))
        assert apart.min(0).values.max() < 1.3 * math.degrees(
            math.sqrt(4 * math.pi / len(at))
        )


def test_euclid_trains_on_other_places_than_those_of_the_test():
    chosen, tests = euclid.others(), Path(euclid.__file__).with_name("euclid.json")
    assert chosen == euclid.others()
    assert len({name for name, *_ in chosen}) == len(chosen) > 100

    def unit(at: list) -> torch.Tensor:
        ra, dec = torch.tensor(at, dtype=torch.float64).deg2rad().T
        return torch.stack([ra.cos() * dec.cos(), ra.sin() * dec.cos(), dec.sin()], 1)

    at = [[f["ra"], f["dec"]] for f in json.loads(tests.read_text()) if f["test"]]
    nearest = (unit([p[1:] for p in chosen]) @ unit(at).T).amax(1).acos().rad2deg()
    # a field is 0.04 degrees wide
    assert nearest.min() > 1.4 and nearest.max() < 9.1


def test_only_exposures_on_the_inner_part_of_a_field_are_kept(field):
    target, clean, truth = field[1]["F277W"]
    clean = dict(clean)
    first = next(iter(clean))
    away = dict(clean[first].wcs)
    clean[first] = replace(clean[first], wcs=away | {"CRPIX1": away["CRPIX1"] + 290})
    one = dict.fromkeys(clean, 0.0)
    sky = Sky(target, ("F277W",), truth[None, None], None, None)
    report = {
        k: list(clean) for k in ("files", "moved_arcsec", "noise", "lost", "level")
    }
    whole = Prepared(sky, clean, clean, one, one, 0.12, report)
    part = inner_part(whole, SIZE, 8.0)
    assert list(part.clean) == part.report["files"] == list(clean)[1:]
    still = torch.zeros(3, 2, dtype=torch.float64)
    small, large = pack(part, still, SIZE, 8.0), pack(whole, still, SIZE)
    assert len(small["data"]) == 5
    assert small["data"][0].numel() < 0.3 * large["data"][0].numel()


def test_a_busy_server_is_asked_again(tmp_path, monkeypatch):
    waited, answers = [], []
    monkeypatch.setattr(archive.time, "sleep", waited.append)

    def server(request, timeout):
        answers.append(request)
        if len(answers) < 3:
            raise HTTPError("", 503 if waited else 400, "busy", None, None)
        return io.BytesIO(b"ra,dec,pmra,pmdec,ref_epoch,g\n40.0,-30.0,,,2016.0,15.5\n")

    monkeypatch.setattr(stars.urllib.request, "urlopen", server)
    for _ in range(2):  # the second time from the file
        found = stars.gaia(RA, DEC, 0.1, tmp_path / "stars.json")
        assert found.tolist() == [[40.0, -30.0, 0.0, 0.0, 2016.0, 15.5]]
    assert len(answers) == 3 and waited == [10.0, 20.0]

    def missing():
        answers.append(None)
        raise HTTPError("", 404, "not there", None, None)

    with pytest.raises(HTTPError, match="404"):
        patiently(missing)
    assert len(answers) == 4


def test_every_weight_learns(field):
    torch.manual_seed(0)
    fields, net = Fields([field[0] / "made.pt"]), Rule(8)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    draw = Draw(cells=4 * 128**2, sizes=(128,))
    rng = np.random.default_rng(0)
    for _ in range(3):  # the last layers of the small nets start at zero
        loss, _ = train.score(net, fields.batch(rng, draw, count=2))
        opt.zero_grad()
        loss.backward()
        opt.step()
    for name, p in net.named_parameters():
        assert bool(torch.isfinite(p.grad).all()) and bool(p.grad.any()), name


def test_a_batch_with_nothing_to_predict_does_no_harm(field):
    draw = Draw(cells=128**2, sizes=(128,))
    b = Fields([field[0] / "made.pt"]).batch(np.random.default_rng(0), draw, count=1)
    net = Rule(8)
    loss, _ = train.score(net, replace(b, role=torch.zeros_like(b.role)))
    loss.backward()
    assert float(loss.detach()) == 0
    assert all(
        p.grad is None or bool(torch.isfinite(p.grad).all()) for p in net.parameters()
    )


def test_the_stored_weights_keep_their_scale(field):
    folder, _ = field
    d = torch.load(folder / "made.pt", weights_only=True)["bands"]["F277W"]
    assert int(d["weight"].max()) == FULL
    assert float((d["scale"] * FULL).min()) == pytest.approx(1, rel=1e-3)


@pytest.fixture
def opened(field, monkeypatch):
    """The made field as ``score.py`` opens it, with the blur that its exposures have."""
    monkeypatch.setattr(
        score, "own_blurs", lambda b, *_: [Response(table(FILTERS[b][1]))]
    )
    return score.open_field(field[0] / "made.pt", None, "cpu")


def test_the_check_finds_the_true_error(field, opened):
    _, filters = opened
    for band, (target, _, truth) in field[1].items():
        f = filters[band]
        off, stated, unit = 0.1, 0.03, 0.05
        sky = Sky(
            target,
            (band,),
            truth[None, None] + off,
            torch.full((1, *target.shape), stated),
            gather(f.exposures, target).kernel,
        )
        found = score.Check(f, ([4], [5]), target, unit).compare(sky)
        noise = float(found["error2"].std()) / len(found["error2"]) ** 0.5
        real = float(found["error2"].mean())
        assert real == pytest.approx((off / unit) ** 2, abs=4 * noise)
        assert noise < 0.05 * real
        assert float(found["stated"].mean()) == pytest.approx(stated / unit**2)
        more = float((found["kept"] - found["light"]).mean())
        assert more == pytest.approx(off / unit, rel=0.05)


def test_a_stated_error_is_read_at_the_pixel_and_never_below_zero(opened):
    about, filters = opened
    f, target = filters["F277W"], score.square(about, 0.03, 4.0, (1.0, -2.0))
    check, n = score.Check(f, ([4], [5]), target, 1.0), target.shape[0]
    kernel = gather([score.empty(e) for e in f.exposures], target).kernel
    sky = Sky(target, ("F277W",), torch.zeros(1, 1, n, n), None, kernel)
    slope = ((torch.arange(n) + 0.5) / n).expand(1, n, n)
    for variance, place in (
        (slope, lambda bins: bins % check.count),
        (slope.mT, lambda bins: bins // check.count),
    ):
        found = check.compare(replace(sky, variance=variance))
        middle = (place(found["bin"]) + 0.5) * check.pixel / check.side
        assert float((found["stated"] - middle).abs().max()) < check.pixel / check.side
    peak = torch.zeros(1, n, n)
    peak[0, n // 2, n // 2] = 1
    found = check.compare(replace(sky, variance=peak))
    assert float(found["stated"].min()) >= 0 < float(found["stated"].max())


def test_pixels_are_also_sorted_by_what_the_exposures_show(field, opened):
    _, filters = opened
    target, _, truth = field[1]["F277W"]
    f, unit = filters["F277W"], 0.05
    kernel = gather(f.exposures, target).kernel
    check = score.Check(f, ([4], [5]), target, unit)
    sky = Sky(target, ("F277W",), truth[None, None], None, kernel)
    before = check(sky)
    assert not any(score.SHOWN in k or k == "squares" for k in before)
    # a sky with 5 units in the upper half and nothing in the lower one
    flat = torch.zeros_like(sky.mean)
    flat[..., target.shape[0] // 2 :, :] = 5 * unit
    check.show(replace(sky, mean=flat))
    after = check(sky)
    assert sum(after.pop("squares")["number"]) > 0
    assert {k: v for k, v in after.items() if score.SHOWN not in k} == before
    pixels = after["pixels" + score.SHOWN]
    assert sum(pixels) == sum(before["pixels"])
    assert pixels[0] == pytest.approx(pixels[2], rel=0.05)
    assert pixels[1] < 0.05 * pixels[0] and not any(pixels[3:])


def test_squares_show_the_errors_that_pixels_share(field, opened):
    """One that all pixels have is as large over every square, and one that comes and goes over two blurs cancels."""
    _, filters = opened
    target, _, truth = field[1]["F277W"]
    f, unit, off = filters["F277W"], 0.05, 0.2
    kernel = gather(f.exposures, target).kernel
    check = score.Check(f, ([4], [5]), target, unit)
    nothing = Sky(target, ("F277W",), 0 * truth[None, None], None, kernel)
    check.show(nothing)
    x = torch.arange(target.shape[1]) * target.header["CDELT2"] * 3600 / f.fwhm
    found = {}
    for name, error in (("shared", x * 0 + 1), ("stripes", torch.sin(math.pi * x))):
        sky = replace(nothing, mean=(truth + off * error)[None, None])
        squares = check(sky)["squares"]
        number = np.array(squares["number"])
        assert number[0] > number[1] > number[2] > 0
        few = np.maximum(number, 1)
        found[name] = np.array(squares["error2"]) / few * (unit / off) ** 2
    np.testing.assert_allclose(found["shared"][:3], 1, atol=0.05)
    half_a_wave = 0.5 * (2 / math.pi) ** 2
    assert found["stripes"][0] == pytest.approx(half_a_wave, abs=0.04)
    assert abs(found["stripes"][2]) < 0.05
    # where something bright is shown, nothing counts
    check.show(replace(nothing, mean=nothing.mean + 20 * unit))
    assert not any(check(nothing)["squares"]["number"])


def test_a_few_training_fields_are_always_the_same(tmp_path):
    for k in range(12):
        about = {"name": f"f{k:03d}", "test": k % 4 == 0}
        (tmp_path / f"f{k:03d}.json").write_text(json.dumps(about))
    names = train.some(tmp_path, {"f001"})
    left = {f"f{k:03d}" for k in range(12) if k % 4} - {"f001"}
    assert set(names) == left and len(names) == len(left)
    assert names == train.some(tmp_path, {"f001"}) != sorted(names)


def test_fields_come_in_while_the_training_goes_on(field, tmp_path, monkeypatch):
    whole, about = (
        (field[0] / "made.pt").read_bytes(),
        json.loads((field[0] / "made.json").read_text()),
    )
    for name in "abcd":
        (tmp_path / f"{name}.json").write_text(json.dumps(about | {"name": name}))
        # one is still being written
        (tmp_path / f"{name}.pt").write_bytes(whole[: 1000 if name == "c" else None])
    nap = train.time.sleep
    monkeypatch.setattr(train.time, "sleep", lambda _: nap(0.01))
    fields = train.Growing(tmp_path, {"b"}, 4)
    fields.wait(2)
    nap(0.2)
    assert len(fields.fields) == 2 and fields.seen == set("abd")
    (tmp_path / "c.pt").write_bytes(whole)
    fields.wait(3)
    assert len(fields.fields) == 3


def test_fields_take_turns_if_memory_does_not_take_them_all(
    field, tmp_path, monkeypatch
):
    monkeypatch.setattr(train, "Field", lambda p: SimpleNamespace(name=p.stem, bands=1))
    nap = train.time.sleep
    monkeypatch.setattr(train.time, "sleep", lambda _: nap(0.001))
    for name in "abcdef":
        (tmp_path / f"{name}.json").write_text(json.dumps({"test": name == "f"}))
        (tmp_path / f"{name}.pt").touch()
    team = [train.Growing(tmp_path, {"e"}, 6, most=2, member=k) for k in range(2)]
    # there are never more than two, so nobody waits for a third one
    slow = train.Growing(tmp_path, {"e"}, 10**9, most=2)
    slow.wait(3)
    assert len(slow.fields) == 2
    there: list[set] = [set(), set()]
    for _ in range(300):
        nap(0.001)
        for seen, member in zip(there, team, strict=True):
            now = [f.name for f in member.fields]
            assert len(now) <= 2
            seen.add(tuple(now))
    for seen, member in zip(there, team, strict=True):
        assert set(member.names) == set("abcd") == {n for pair in seen for n in pair}
    assert team[0].names != team[1].names


def test_a_team_takes_the_mean_and_leaves_out_who_stopped(tmp_path, monkeypatch):
    nets = [Rule(8) for _ in range(3)]
    team = [Team(tmp_path, i) for i in range(3)]
    first = [n.out.bias.detach().clone() for n in nets]
    with torch.no_grad():
        for i, b in enumerate(first):
            nets[i].out.bias.copy_(b.fill_(float(i)))
    assert [t.meet(n, "cpu") for t, n in zip(team, nets, strict=True)] == [1, 2, 3]
    # each goes on from the mean of its own weights and the last ones that the others left
    assert [n.out.bias[0].item() for n in nets] == [0.0, 0.5, 1.0]
    now = train.time.time()
    monkeypatch.setattr(train.time, "time", lambda: now + 2 * Team.PATIENCE)
    assert team[0].meet(nets[0], "cpu") == 1


def test_the_last_step_is_as_long_as_it_should_be_and_knows_its_error(
    tmp_path, monkeypatch
):
    """The rule and the solve err by themselves, with variances that depend on what the network is told. In each row of
    examples they are larger or smaller by a factor that nothing tells: a few rows are far harder than the others."""
    torch.manual_seed(0)
    unknown, count, shape, rows = 4, 400, torch.tensor(1.5), []
    for k in range(6 * 60):
        told = torch.randn(count, NUMBERS + unknown)
        least = torch.exp(torch.randn(count) / 2)
        both = least**2 * torch.exp(torch.stack([told[:, 0], -told[:, 0]]))
        information = 4 * torch.rand(2, count) / both.amin(0)
        factor = 1 / torch.distributions.Gamma(shape, shape).sample()
        rule, solve = (factor * both).sqrt() * torch.randn(2, count)
        noise = torch.randn(2, count) / information.sqrt()
        row = {"told": told, "before": both[0].sqrt(), "least": least, "class": k % 6}
        row |= {"rule": rule + noise, "solve": solve + noise, "of": 10**6}
        rows.append(row | {"information": information})
    torch.save(rows, tmp_path / "rows.pt")
    monkeypatch.setattr(sure, "STEPS", 600)
    out = tmp_path / "sure.pt"
    sure.learn(argparse.Namespace(rows=[tmp_path / "rows.pt"], out=out))
    told, before, least = (
        torch.cat([r[k] for r in rows]) for k in ("told", "before", "least")
    )
    share, after = load_sure(out)(told, least)
    stated = torch.lerp(before, after, share).square()
    both = least**2 * torch.exp(torch.stack([told[:, 0], -told[:, 0]]))
    best, error2 = both[0] / both.sum(0), both.prod(0) / both.sum(0)
    for part in (told[:, 0] < -1, told[:, 0].abs() < 1, told[:, 0] > 1):
        assert float((share - best)[part].abs().mean()) < 0.05
        # that of a usual row; the mean over all rows is three times as large
        assert 0.8 < float((stated / error2)[part].log().mean().exp()) < 1.4


def test_only_exposures_that_see_a_square_are_scored_on_it(opened):
    about, filters = opened
    f, plane = filters["F277W"], filters["F277W"].exposures[0].wcs.plane
    half = replace(  # as one of Hubble's two chips
        f.exposures[1],
        data=f.exposures[1].data[:192],
        variance=f.exposures[1].variance[:192],
        photon=f.exposures[1].photon[:192],
        mask=f.exposures[1].keep[:192],
        wcs=score.Lattice(f.exposures[1].wcs.place[:, :7], plane),
    )
    two = replace(f, exposures=[f.exposures[0], half])
    turned = np.array([[math.cos(0.3), -math.sin(0.3)], [math.sin(0.3), math.cos(0.3)]])
    below, above = (tuple(turned @ (0.0, y)) for y in (-5.0, 5.0))
    assert score.covering(two, score.square(about, 0.05, 6.0, below)) == [0, 1]
    assert score.covering(two, score.square(about, 0.05, 6.0, above)) == [0]


def test_every_sky_is_scored_with_the_filters_that_made_it(opened, monkeypatch):
    about, filters = opened
    monkeypatch.setattr(score, "ITERATIONS", (5,))
    monkeypatch.setattr(score, "WIDTHS", (1.0,))
    whose = {"F150W": "Hubble", "F277W": "JWST"}
    monkeypatch.setattr(score, "telescope", whose.get)
    target = score.square(about, 0.03, 4.0, (1.0, -2.0))
    made = {b: [0] for b in filters}
    found = {}
    prior = Learned(rule=Rule(8).eval(), sure=Sure(8).eval())
    for name, sky in score.skies(prior, filters, made, target):
        assert sky.mean.shape[0] == len(sky.bands) == len(sky.kernel)
        found.setdefault(name, []).extend(sky.bands)
        check = score.Check(filters[sky.bands[0]], ([4], [5]), target, 1.0)
        assert sum(check(score.only(sky, sky.bands[0]))["pixels"]) > 500
    assert all(sorted(bands) == ["F150W", "F277W"] for bands in found.values())
    assert next(iter(found)) == "shown"
    assert {
        "rule",
        "rule, one telescope",
        "rule, one filter",
        "rule, filter not given",
        "constant 1, telescope not given",
        "positive 5",
    } < set(found)
    assert "positive 5, second pass" in found
    some = {
        which: list(
            dict.fromkeys(
                n for n, _ in score.skies(prior, filters, made, target, which)
            )
        )
        for which in ("rule", "fewer", "classical")
    }
    assert some["rule"] == ["shown", *summary.WHOLE]
    assert some["fewer"][:2] == ["shown", "rule"]
    fits = [f"positive 5{how}" for how in ("", ", second pass", ", fine cells")]
    classical = ["coadd 1.0", *fits]
    assert some["classical"] == ["shown", "rule", *classical]
    # nothing is made twice, and nothing is left out
    assert {n for names in some.values() for n in names} == set(found)
    assert set(some["fewer"]) & set(some["rule"] + some["classical"]) == {
        "shown",
        "rule",
    }


def test_filters_are_wanted_by_their_telescope_or_one_by_one():
    names = "Euclid VIS", "Euclid Y", "F150W"
    for which, kept in (
        (None, names),
        ("Euclid", names[:2]),
        ("Euclid_Y", names[1:2]),
        ("JWST,Euclid_VIS", names[::2]),
    ):
        assert tuple(b for b in names if score.wanted(b, which)) == kept


def test_the_classical_skies_of_some_filters_do_not_need_the_others(
    opened, monkeypatch
):
    about, filters = opened
    monkeypatch.setattr(score, "ITERATIONS", (5, 10))
    monkeypatch.setattr(score, "WIDTHS", (1.0,))
    target = score.square(about, 0.03, 4.0, (1.0, -2.0))
    prior = Learned(rule=Rule(8).eval(), sure=Sure(8).eval())
    exposures = prior, filters, {b: [0] for b in filters}, target, "classical"
    every = {
        name: score.only(sky, "F277W").mean
        for name, sky in score.skies(*exposures)
        if "F277W" in sky.bands
    }
    count = 0
    for name, sky in score.skies(*exposures, ("F277W",)):
        assert sky.bands == ("F277W",) or name == "rule"
        mine = score.only(sky, "F277W").mean
        torch.testing.assert_close(mine, every[name], rtol=1e-4, atol=1e-4)
        count += 1
    assert count == len(every) >= 8


def test_the_skies_from_the_exposures_as_they_were_have_the_same_checks(
    field, tmp_path, monkeypatch
):
    """Twice the same field: with and without the pattern the final sky and its errors are the same."""
    monkeypatch.setattr(
        score, "own_blurs", lambda b, *_: [Response(table(FILTERS[b][1]))]
    )
    for name, net in (("load", Rule), ("load_sure", Sure)):
        net = net(8).eval().requires_grad_(False)
        monkeypatch.setattr(score, name, lambda *_, net=net: net)
    folder, out = str(field[0]), tmp_path / "scores.json"
    words = ["score.py", folder, "rule.pt", str(out), str(tmp_path / "blur")]
    words += ["--sure", "sure.pt", "--names", "made", "--before", folder]
    words += ["--skies", "rule"]
    words += ["--given", "2", "--squares", "1", "--size", "5"]
    monkeypatch.setattr("sys.argv", words)
    score.main()
    rows = {(r["band"], r["sky"]): r for r in json.loads(out.read_text())}
    old = {k + score.BEFORE for k in score.WHOLE}
    assert {sky for _, sky in rows} == {"shown", *score.WHOLE, *old}
    for (band, sky), row in rows.items():
        if sky in score.WHOLE:
            other = rows[band, sky + score.BEFORE]
            assert sum(row["pixels"]) > 1000
            np.testing.assert_allclose(row["error2"], other["error2"], rtol=1e-5)


def test_a_power_law_takes_its_slope_from_filters_that_do_not_overlap():
    names = ("F115W", "F150W", "IR F160W", "F277W")
    light = [score.FILTERS[b][0] ** -2.0 for b in names]
    light[1] *= (
        1.3  # with F160W, which overlaps it, this would give a slope of -13, not -2
    )
    target = grid(RA, DEC, 0.05, 0.8)
    mean = torch.tensor(light)[:, None, None, None].expand(-1, 1, 16, 16)
    kernel = torch.zeros(4, 1, 9, 9)
    kernel[:, :, 4, 4] = 1
    fwhm = dict.fromkeys(names, 0.1)

    def guess(band: str, *others: str) -> dict[str, torch.Tensor]:
        b = [names.index(n) for n in (*others, band)]
        sky = Sky(target, (*others, band), mean[b], None, kernel[b])
        return dict(score.laws(sky, band, fwhm, 1e-6))

    told = guess("F277W", "F115W", "F150W", "IR F160W")["power law"]
    torch.testing.assert_close(told, mean[3, 0])
    assert "power law" not in guess("F277W", "F150W", "IR F160W")
    mean = mean.clone()
    mean[0] = 1e30
    told = guess("F277W", "F115W", "IR F160W")["power law"]
    assert (told**2).isfinite().all()


def test_a_sky_that_two_files_have_counts_once(tmp_path):
    row = {"field": "f", "band": "F277W", "given": 1, "square": 0, "sky": "rule"}
    first, later = (row | dict.fromkeys(summary.ROWS, [n] * 6) for n in (300, 500))
    other = first | {"square": 1}
    paths = tmp_path / "one.json", tmp_path / "two.json"
    for path, rows in zip(paths, ([first, other], [later]), strict=True):
        path.write_text(json.dumps(rows))
    sums = summary.read(paths)["f", "F277W", 1]["rule"]
    np.testing.assert_array_equal(sums, np.full((6, 6), 800))


def test_the_summary_says_what_the_pattern_of_the_detector_costs(capsys):
    """Six long-wave filters gain a quarter without it, one of Hubble loses, and those without the comparison are left out."""
    n = np.full(6, 1000.0)

    def sums(error: float) -> np.ndarray:
        return np.stack([n, error * n, n, n, n, n])

    last = summary.WHOLE[-1]
    scores = {
        ("f001", band, 3): {last: sums(3), last + summary.BEFORE: sums(4)}
        for band in ("F277W", "F300M", "F335M", "F356W", "F410M", "F444W")
    }
    scores["f001", "ACS F814W", 3] = {last: sums(3), last + summary.BEFORE: sums(2)}
    scores["f001", "F200W", 3] = {last: sums(3)}
    summary.cleaned(scores)
    out = capsys.readouterr().out
    assert "| 3 | JWST, above 2.4 micron | 0.75 (0.75 to 0.75) |" in out
    assert "| 3 | JWST, above 2.4 micron | 6 of 6 |" in out
    assert "| 3 | Hubble | 0 of 1 |" in out and "below 2.4" not in out


def test_the_summary_holds_the_rule_against_the_best_classical_sky(tmp_path):
    """Each class has its own best one, a class with few pixels has none, and three constants give the best constant."""
    pixels = np.array([1000, 1000, 1000, 1000, 1000, 10])
    light2 = 100 * pixels
    errors = {
        "rule, last solve": [1, 2, 3, 4, 5, 6],
        "rule": [1, 1, 1, 1, 1, 1],
        "coadd 1.0": [2, 2, 2, 8, 8, 1],
        "positive 10": [4, 1, 6, 2, 10, 1],
        # a constant times another filter: 100 - 120 c + 50 c**2, which is least, 28, at c = 1.2
        "constant 0, filter not given": [100] * 6,
        "constant 1, filter not given": [30] * 6,
        "constant 2, filter not given": [60] * 6,
        "rule, filter not given": [25] * 6,
    }
    rows = []
    for sky, error in errors.items():
        sums = {k: pixels.tolist() for k in summary.ROWS}
        sums |= {"error2": (pixels * error).tolist(), "light2": light2.tolist()}
        where = {"field": "f001", "band": "F200W", "given": 1, "sky": sky}
        halves = {
            k + way: [v / 2 for v in values]
            for k, values in sums.items()
            for way in ("", summary.SHOWN)
        }
        number = [400, 100, 40, 4]
        squares = {"number": number, "error2": (error[0] * np.array(number)).tolist()}
        for square in (0, 1):
            rows.append(where | halves | {"square": square, "squares": squares})
    path = tmp_path / "scores.json"
    path.write_text(json.dumps(rows))
    ((_, sums),) = summary.read([path]).items()
    best = summary.best(sums, "coadd", "positive")
    np.testing.assert_allclose(best, [2, 1, 2, 2, 8, np.nan])
    ratio = summary.ratio(summary.error2(sums, "rule, last solve"), best)
    np.testing.assert_allclose(ratio, [0.5, 2, 1.5, 2, 0.625, np.nan])
    assert summary.won([ratio]) == [
        "1 of 1",
        "0 of 1",
        "0 of 1",
        "0 of 1",
        "1 of 1",
        "0 of 0",
    ]
    constant = summary.relative(sums, "best constant")
    np.testing.assert_allclose(constant, [0.28**0.5] * 5 + [np.nan])
    np.testing.assert_allclose(summary.relative(sums, "rule")[:5], 0.5)
    ((_, over),) = summary.over_squares([path]).items()
    np.testing.assert_allclose(over["positive 10"][1], [4, 4, 4, np.nan])
    kept = summary.behind([path])
    assert [r["classes"] for r in kept] == ["light there is", "light shown"]
    assert kept[0]["best coadd"] == [2, 2, 2, 8, 8, None]


def test_a_check_reads_a_sky_as_the_library_does(opened):
    """It keeps the places of its pixels for the next sky, also if that one is on other cells."""
    about, filters = opened
    f, fine = filters["F277W"], score.square(about, 0.03, 6.0, (1.0, -2.0))
    check = score.Check(f, ([4], [5]), fine, 1.0)
    for target in (fine, score.coarser(fine, 2), fine):
        record = gather(f.exposures, target)
        maps = torch.randn_like(record.data, generator=torch.Generator().manual_seed(1))
        sky = Sky(target, record.bands, maps, None, record.kernel)
        knots = replace(sky, mean=_knots(maps[0])[None])
        for reader, k in zip(check.read, (4, 5), strict=True):
            shown = predict(sky, f.exposures[k])[reader.pixels]
            assert shown.std() > 0.1
            torch.testing.assert_close(reader(knots), shown)


def test_invented_exposures_have_the_noise_that_they_state(opened):
    about, filters = opened
    f, target = filters["F277W"], score.square(about, 0.04, 14.0, (0.0, 0.0))
    only_it, order = {"F277W": f}, {"F277W": [0, 1, 2]}
    made = limits.invented(only_it, order, target, Learned())["F277W"]
    truth = limits.final([f.exposures[k] for k in range(3)], target, Learned())
    for k in range(3):
        e = made.exposures[k]
        pulls = ((e.data - predict(truth, e)) / e.variance.sqrt())[e.keep]
        assert float(pulls.mean()) == pytest.approx(0, abs=4 / len(pulls) ** 0.5)
        assert float(pulls.std()) == pytest.approx(1, abs=4 / len(pulls) ** 0.5)
    assert all(made.exposures[k] is f.exposures[k] for k in (3, 4, 5))


def test_points_that_stand_alone_are_found_and_painted_where_they_are():
    image = torch.zeros(60, 80)
    for x, y, height in ((20, 30, 50.0), (60, 30, 40.0), (66, 34, 9.0), (40, 45, 8.0)):
        image[y, x] = height
    found = points.alone(image, 12.0)
    assert found.tolist() == [[20, 30, 50]]  # one has a neighbour, one is too faint
    o = torch.arange(-10, 11.0)
    kernel = torch.exp(-(o[:, None] ** 2 + o**2) / 8)[None]
    maps = points.painted(kernel, torch.tensor([[20.3, 29.6, 2.0]]), (60, 80))
    y, x = torch.meshgrid(torch.arange(60.0), torch.arange(80.0), indexing="ij")
    exact = 2 * torch.exp(-((x - 20.3) ** 2 + (y - 29.6) ** 2) / 8)
    assert torch.allclose(maps[0].float(), exact, atol=2e-3)


def test_a_fit_of_points_is_as_good_as_the_noise_allows():
    pixel, fwhm, noise = 0.063, 2.2, 0.2  # arcsec, pixels, and the data's unit
    n, target = 256, grid(RA, DEC, pixel * fwhm / 3.3, 14.0)
    cell = 14.0 / target.shape[0]
    blank = Exposure(
        torch.zeros(n, n),
        torch.full((n, n), noise**2),
        wcs(pixel, 0.3, 0.2, 0.4, n),
        Response(table(fwhm)),
        "F277W",
    )
    kernel = gather([blank], target).kernel
    generator = torch.Generator().manual_seed(1)
    place = (torch.arange(6) - 2.5) * 2 / cell + target.shape[0] / 2
    y, x = (m.flatten() for m in torch.meshgrid(place, place, indexing="ij"))
    x, y = (m + torch.rand(36, generator=generator) for m in (x, y))
    # the noise of a flux, if the place is free: the root of what the squared blur sums to over the pixels
    much = float((kernel[0, 0].double() ** 2).sum()) * (cell / pixel) ** 2
    flux = 40 * noise / much**0.5
    truth = torch.stack([x, y, torch.full_like(x, flux)], 1).double()
    maps = points.painted(kernel[0], truth, target.shape).float()[None]
    sky = Sky(target, ("F277W",), maps, None, kernel)
    data = predict(sky, blank) + noise * torch.randn(n, n, generator=generator)
    seen = replace(blank, data=data, mask=torch.isfinite(data))
    guess = truth + torch.tensor([0.3, -0.2, 0.1 * flux])
    reach = 3 * pixel * fwhm / cell
    stars, level, explained = points.fitted([seen], sky, guess, reach)
    assert int(explained.sum()) > 33  # of 36
    wide = replace(seen, data=seen.data + predict(sky, blank).roll(2, 0))
    assert not points.fitted([wide], sky, guess, reach)[2].any()  # two stars in one
    off = stars - truth
    assert float(off[:, 2].square().mean().sqrt()) * 40 / flux == pytest.approx(
        1, abs=0.35
    )
    width = pixel * fwhm / 2.355 / cell
    assert float(off[:, :2].square().mean().sqrt()) == pytest.approx(
        2**0.5 * width / 40, rel=0.3
    )
    assert float(level.abs().mean()) < 0.1 * noise


def test_a_fit_of_points_beats_the_final_sky_where_the_blur_is_exact(opened):
    about, filters = opened
    f = {"F277W": filters["F277W"]}
    target = score.square(about, f["F277W"].fwhm / score.SHARP, 12.0, (0.0, 0.0))
    made, halves = {"F277W": [0, 3]}, {"F277W": ([1, 2], [4, 5])}
    row = points.tried(f, made, halves, target, Learned())["F277W"]
    assert len(row["heights"]) > 3 and all(row["explained"])
    assert sum(row["points"]) < 0.5 * sum(row["final sky"])


def test_one_long_positive_fit_gives_the_shorter_ones(opened, monkeypatch):
    about, filters = opened
    monkeypatch.setattr(score, "ITERATIONS", (5, 40, 80))
    target = score.square(about, 0.06, 6.0, (1.0, -2.0))
    record = gather([e for f in filters.values() for e in f.exposures[:3]], target)
    skies = dict(score.positive(record))
    assert tuple(skies) == score.ITERATIONS
    for k in (5, 40):
        torch.testing.assert_close(skies[k].mean, infer(record, Positive(k)).mean)


def test_a_blurry_filter_has_classical_skies_on_its_own_cells(opened):
    about, filters = opened
    target = score.square(about, 0.03, 4.0, (1.0, -2.0))
    wide = dict(filters) | {"F277W": replace(filters["F277W"], fwhm=1.0)}
    (same, first), (coarse, second) = score.grids(target, wide)
    assert (same, first, second) == (target, ["F150W"], ["F277W"])
    cell = coarse.header["CDELT2"] * 3600
    assert score.SHARP <= 1.0 / cell < 2 * score.SHARP
    # the corner of the square stays where it is
    at = [torch.tensor([-0.5], dtype=torch.float64)] * 2
    old, new = (t.wcs.pixel_to_world(*at) for t in (target, coarse))
    assert all(float((a - b).abs()) * 3600 < 1e-6 for a, b in zip(old, new))
    assert coarse.shape[0] * cell >= 4.0 - 1e-9


def test_the_rule_reads_what_the_exposures_say_of_a_filter(opened):
    """A hidden one is told by the noise of one exposure, and some filters of a record are read as if there were no more."""
    about, filters = opened
    torch.manual_seed(0)
    rule = Rule(8).eval().requires_grad_(False)
    target = score.square(about, 0.03, 6.0, (1.0, -2.0))
    record = gather([e for f in filters.values() for e in f.exposures[:3]], target)
    seen = read(rule, record)
    hidden = read(rule, score.without(record, "F277W"))
    for (b, f), found in zip(filters.items(), seen.unit.tolist(), strict=True):
        assert found == pytest.approx(f.one / 3**0.5, rel=0.1), b
    assert float(hidden.unit[1]) == pytest.approx(filters["F277W"].one, rel=0.2)
    part = some(record, "F277W")
    alone = own_sky(read(rule, part), part)
    assert alone.bands == ("F277W",)
    assert alone.mean.shape == (1, *record.data.shape[1:])
    both = own_sky(seen, record, "F277W")
    torch.testing.assert_close(
        both.mean, own_sky(seen, record).mean[1:], rtol=1e-3, atol=1e-4
    )
    # an exposure tells the photon noise that the preparation found
    for f in filters.values():
        e = f.exposures[0]
        torch.testing.assert_close(e.photon, f.light * e.variance)


def test_the_file_for_torchsky_holds_all_networks(opened, tmp_path):
    about, filters = opened
    torch.manual_seed(0)
    net, small, squares = Rule(8), Sure(8), Squares()
    with torch.no_grad():
        for p in (*net.parameters(), *small.parameters(), *squares.parameters()):
            p.add_(0.01 * torch.randn_like(p))
    told = torch.tensor([[-2.0] * ABOUT, [9.0] * ABOUT])
    torch.save(
        {"width": 8, "mean": train.weights(net), "told": told}, tmp_path / "rule.pt"
    )
    torch.save({"hidden": 8, "net": small.state_dict()}, tmp_path / "sure.pt")
    torch.save(squares.state_dict(), tmp_path / "squares.pt")
    paths = [tmp_path / f"{k}.pt" for k in ("rule", "sure", "squares")]
    networks.pack(tmp_path / "all.npz", *paths)
    saved = dict(np.load(tmp_path / "all.npz"))
    assert np.array_equal(saved["rule.known"], told)
    count = sum(p.numel() for m in (net, small, squares) for p in m.parameters())
    assert sum(v.size for v in saved.values()) == count + 2 * ABOUT + 2 * 3
    prior = Learned(
        rule=load(paths[0]), sure=load_sure(paths[1]), squares=load_squares(paths[2])
    )
    target = score.square(about, 0.03, 4.0, (1.0, -2.0))
    exposures = [e for f in filters.values() for e in f.exposures[:3]]
    one, two = passes(exposures, target, prior)
    assert one.bands == two.bands == ("F150W", "F277W")
    assert bool((two.variance > 0).all()) and not torch.equal(one.mean, two.mean)


def test_a_filter_without_exposures_is_told_by_the_others(field, opened, tmp_path):
    torch.manual_seed(0)
    net, small = Rule(8), Sure(8)
    told = torch.tensor([[-9.0] * ABOUT, [9.0] * ABOUT])
    torch.save(
        {"width": 8, "mean": train.weights(net), "told": told}, tmp_path / "rule.pt"
    )
    torch.save({"hidden": 8, "net": small.state_dict()}, tmp_path / "sure.pt")
    paths = {k: tmp_path / f"{k}.pt" for k in ("rule", "sure", "out")}
    a = argparse.Namespace(
        **paths, fields=field[0], scratch=None, device="cpu", names="made", dev=""
    )
    a.draws, a.member, a.of, a.seed, a.blocks = 3, 0, 1, 0, tmp_path / "b" / "own.pt"
    hidden.collect(a)
    beside = torch.load(a.blocks, weights_only=True)
    assert beside and all(sorted(r["given"])[0] == 0 for r in beside)
    rows = torch.load(paths["out"], weights_only=True)
    seen = {}
    for draw in sure.draws(a, hide=True):
        ((mine, _), (other, given)) = sorted(draw.made.items(), key=lambda i: i[1])
        check = {k for half in draw.halves[other] for k in half}
        assert not draw.made[mine] and given and check.isdisjoint(given)
        seen[draw.number] = mine, other
    assert {r["draw"] for r in rows} <= set(seen) and len(rows) > 3
    for r in rows:
        assert tuple(r["bands"]) == seen[r["draw"]]
        count = min(r["of"], hidden.MOST)
        assert r["others"].shape == (1, len(hidden.WIDTHS), count)
        assert r["left"].shape == (2, count) and bool((r["information"] > 0).all())
        assert r["place"].shape == (8, count)


def test_a_block_brings_the_mean_error_of_its_light(opened, monkeypatch):
    monkeypatch.setattr(sums, "MOST", 10**6)  # all blocks
    about, filters = opened
    torch.manual_seed(0)
    target = score.square(about, 0.04, 8.0, (1.0, -2.0))
    made = {"F150W": [0, 1], "F277W": []}  # one filter has no exposures
    exposures = [filters["F150W"].exposures[k] for k in made["F150W"]]
    exposures += [score.empty(e) for f in filters.values() for e in f.exposures]
    record = gather(exposures, target)
    solved = last_solve(read(Rule(8).eval().requires_grad_(False), record), record)
    sky = networks.final_sky(solved, Sure(8).requires_grad_(False))
    checks = {
        b: score.Check(filters[b], ([2, 3], [4, 5]), target, float(u))
        for b, u in zip(sky.bands, solved.seen.unit, strict=True)
    }
    draw = SimpleNamespace(made=made, name="made", number=7)
    y, x = (torch.arange(n) / n for n in target.shape)
    wave = torch.sin(3 * x) * y[:, None]
    wrong = replace(
        sky, mean=sky.mean + 9 * solved.seen.unit[:, None, None, None] * wave
    )
    one, other = (sums.blocks(draw, solved, s, checks) for s in (sky, wrong))
    assert [r["side"] for r in one] == [2, 4, 8, 16, 32, 64]
    for r, w in zip(one, other, strict=True):
        assert r["bands"] == ["F150W", "F277W"] and r["given"] == [2, 0]
        assert r["lead"] == 0 and not r["again"] and r["draw"] == 7
        assert r["kept"].shape[:2] == (2, len(sums.KEPT))
        on = r["enough"]
        assert on.shape == (2, r["kept"].shape[-1]) and bool(on.any(0).all())
        # beside the stars the halves differ by their noise, and that of a mean is known
        off = (r["left"][:, 0] - r["left"][:, 1])[on]
        error2 = (1 / r["information"]).sum(1)[on]
        if len(off) > 100:
            assert float((off**2 / error2).median()) == pytest.approx(0.455, abs=0.15)
        # what is added to the light of a block is missing in what the sky leaves there
        first, then = (m["at"].argsort() for m in (r, w))
        assert torch.equal(r["at"][first], w["at"][then])
        light, left = (
            w[k][..., then].float() - r[k][..., first].float() for k in ("kept", "left")
        )
        light, on = light[:, sums.KEPT.index("light")], on[:, first]
        torch.testing.assert_close(left.mean(1)[on], -light[on], rtol=0.05, atol=0.3)


def made_up_errors(rows: int, count: int, shape: float) -> tuple[torch.Tensor, ...]:
    """For rows of examples whose errors have a common size, which differs from row to row: the row of each, its error, and
    the information of both halves that see it."""
    row = torch.arange(rows).repeat_interleave(count)
    more = torch.distributions.Gamma(shape, shape).sample((rows,))[row] ** -0.5
    return row, more * torch.randn(len(row)), torch.full((2, len(row)), 4.0)


def seen_by_halves(error: torch.Tensor, information: torch.Tensor) -> torch.Tensor:
    return error + torch.randn_like(information) / information.sqrt()


def test_the_factor_that_a_stated_variance_needs():
    """A row in ten has far larger errors than the others, which must not decide."""
    torch.manual_seed(0)
    row, error, information = made_up_errors(600, 12, 2.0)
    left = seen_by_halves(1.5 * error, information)
    for stated in (0.3, 1.5**2, 8.0):
        found = law.factor(
            torch.full_like(error, stated), left.prod(0), information, row
        )
        assert found == pytest.approx(1.5**2 / stated, rel=0.15)


def test_a_network_learns_the_errors_of_blocks(tmp_path, capsys):
    """Blocks whose real variance is three times that of the plain formula, more so if they are wide."""
    torch.manual_seed(0)
    entries = []
    for draw in range(300):
        side, count = 2 ** (1 + draw % 5), 24
        plain = 1 / (1 / 0.5 + 0.2 * side**2)
        light = (2 + 0.5 * torch.rand(1, count)) * plain**0.5
        kept = torch.stack([light, torch.full_like(light, 0.5), 0 * light + 0.2], 1)
        _, error, information = made_up_errors(1, count, 3.0)
        information = information / plain
        error = error * (plain * 1.5 * side**0.4) ** 0.5
        entries.append(
            {
                "side": side,
                "fwhm": [2.0],
                "kept": kept,
                "left": seen_by_halves(error, information)[None],
                "information": information[None],
                "enough": torch.ones(1, count, dtype=torch.bool),
                "bands": ["F150W"],
                "given": [1],
                "again": True,
                "field": "made",
            }
        )
    path = tmp_path / "blocks.pt"
    torch.save(entries, path)
    a = argparse.Namespace(out=tmp_path / "squares.pt", blocks=[path], steps=250)
    sums.learn(a)
    sums.judge(argparse.Namespace(squares=a.out, blocks=[path], least=5))
    lines = capsys.readouterr().out.splitlines()[-5:]
    network, plain, _ = torch.tensor(
        [[float(v) for v in line.split()[-3:]] for line in lines]
    ).T
    assert bool(((network > 0.6) & (network < 1.6)).all()), network
    assert bool((plain[1:] > 1.7 * network[1:]).all())


def test_the_light_that_a_sky_leaves_in_an_aperture(field, opened):
    """A sky that is too bright everywhere: both halves find its error in every sum, beside their noise."""
    _, filters = opened
    target, _, truth = field[1]["F277W"]
    f, off, n = filters["F277W"], 0.3, target.shape[0]
    variance = torch.full((1, n, n), 0.04)
    squares, side = [], n
    for level in range(1, 6):
        side = -(-side // 2)
        squares.append(torch.full((1, side, side), 0.04 * 0.7**level))
    sky = Sky(
        target,
        ("F277W",),
        truth[None, None] + off,
        variance,
        gather(f.exposures, target).kernel,
        _sums.parts(variance, squares),
    )
    held = reads.Held(score.Check(f, ([4], [5]), target, 0.05), sky, "F277W")
    torch.manual_seed(0)
    size = held.step * n
    middle = 3 + (size - 6) * torch.rand(300, 2, dtype=torch.float64)
    for kind, radius in (("aperture", 0.7), ("aperture", 0.25), ("shape", 0.7)):
        light, *left, one, two, stated, alone, share = held(kind, radius, middle)
        # one exposure for each half: its pixels are turned, and miss some of the squares
        assert float(share.min()) > 0.75 and float(share.mean()) > 0.8
        seen = share.mean()
        z2 = (left[0] - left[1]) ** 2 / (one + two)
        assert float(z2.median()) == pytest.approx(0.455, abs=0.12)
        if kind == "aperture":
            area = math.pi * radius**2
            assert float(-torch.stack(left).mean()) == pytest.approx(
                off * area * float(seen), rel=0.06
            )
            assert bool((stated > 2 * alone).all())

            def inside(east, north, radius=radius):
                return (torch.hypot(east, north) < radius).double()

            places = target.wcs.pixel_to_world(*(middle / held.step - 0.5).T)
            whole, error = sky.sum("F277W", *places, inside, radius)
            more = (stated.sqrt() / error).median(), (light / whole).median()
            for ratio in more:  # what misses is missing in both
                assert float(ratio) == pytest.approx(float(seen), rel=0.05)


def test_sums_over_the_final_sky_are_made_and_judged(field, opened, tmp_path, capsys):
    torch.manual_seed(0)
    told = torch.tensor([[-9.0] * ABOUT, [9.0] * ABOUT])
    torch.save(
        {"width": 8, "mean": train.weights(Rule(8)), "told": told}, tmp_path / "rule.pt"
    )
    torch.save({"hidden": 8, "net": Sure(8).state_dict()}, tmp_path / "sure.pt")
    torch.save(Squares().state_dict(), tmp_path / "squares.pt")
    paths = {k: tmp_path / f"{k}.pt" for k in ("rule", "sure", "squares", "out")}
    a = argparse.Namespace(**paths, fields=field[0], scratch=tmp_path, device="cpu")
    a.names, a.given, a.many, a.bands = "made", [1], 1, 5
    reads.make(a)
    made = torch.load(a.out, weights_only=True)
    assert {e["lead"] for e in made} == {"F150W", "F277W"}
    for e in made:
        assert e["bands"] == ["F150W", "F277W"] and e["given"] == 1
        assert e["sums"].shape[:3] == (len(reads.KINDS), 2, 8)
        assert bool((e["sums"][:, :, 3:7] >= 0).all())
    capsys.readouterr()
    reads.judge(argparse.Namespace(made=[a.out], least=1))
    lines = capsys.readouterr().out.splitlines()[1:]
    assert {line.split("  ")[0].strip() for line in lines} >= {"aperture", "shape"}
    for line in lines:
        one, two = map(float, line.split()[-2:])
        assert 0 <= one <= two <= 1


def test_a_star_seen_through_a_wider_blur_loses_height(field):
    cell, own, fwhm = 0.02, 0.1, 0.16
    target = grid(RA, DEC, cell, 4.0)
    y, x = torch.meshgrid(
        *(torch.arange(n) - 100.0 for n in target.shape), indexing="ij"
    )
    star = torch.exp(-4 * math.log(2) * (x**2 + y**2) * (cell / own) ** 2)
    sky = Sky(target, ("F277W",), star[None, None], None, None)
    for width, seen in zip(
        hidden.WIDTHS, hidden.through(sky, "F277W", fwhm, own), strict=True
    ):
        assert float(seen[100, 100]) == pytest.approx((own / width / fwhm) ** 2, 2e-2)
        assert float(seen.sum()) == pytest.approx(float(star.sum()), rel=1e-3)
    # what is seen through a wider blur stays as it is
    assert torch.equal(hidden.through(sky, "F277W", own / 9, own)[0], star)


# ------------------------------------------------------------------ a patch of many fields
def about_patch(i, j, count=2):
    return {"target": f"{RA} {DEC} {count} {i} {j}"}


def test_the_fields_of_a_patch_share_their_cells():
    step = patch.cells_per_step(0.212)
    assert step % 2 == 0 and patch.STEP / step == pytest.approx(0.0642, abs=1e-4)
    one, other = (patch.window(about_patch(*at), step) for at in ((0, 1), (1, 1)))
    side = one.shape[1]
    x, y = torch.tensor([side - 1.0, side - 7.0]).double(), torch.tensor([3.0, 9.0])
    here = one.wcs.pixel_to_world(x, y.double())
    there = other.wcs.pixel_to_world(x - step, y.double())
    for a, b in zip(here, there, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-11)
    # what two neighbours have in common adds up to one
    share = patch.ramp(side, step)
    torch.testing.assert_close(
        share[step:] + share[: side - step], torch.ones(side - step)
    )
    assert float(share[side // 2]) == 1


def test_a_patch_becomes_one_map_without_steps(tmp_path, monkeypatch):
    """Four fields of one smooth sky, whose backgrounds were taken as different."""
    count, step = 2, 60
    side = patch.window(about_patch(0, 0), step).shape[0]
    size = (count - 1) * step + side
    y, x = torch.meshgrid(*[torch.arange(size) / size] * 2, indexing="ij")
    truth = torch.sin(4 * x) + y**2
    for k, (i, j) in enumerate(patch.corners(count)):
        cut = truth[j * step : j * step + side, i * step : i * step + side]
        one = torch.stack([cut + 0.3 * k, 2 * cut - 0.1 * k])
        found = {"sky": one, "coadd": one, "error": torch.ones(2, side, side).half()}
        found |= {"unit": torch.tensor([0.1, 0.2]), "step": step}
        found |= {"bands": ["Euclid VIS", "Euclid Y"], "about": about_patch(i, j)}
        torch.save(found, tmp_path / f"p{k}.pt")
    out = tmp_path / "skies.map"  # this folder is new
    monkeypatch.setattr("sys.argv", ["patch.py", "join", str(tmp_path), str(out)])
    patch.main()
    for band, times in ("VIS", 1), ("Y", 2):
        path = str(out / f"sky_Euclid_{band}.fits")
        whole = torchfits.read(path).double()
        off = whole - times * truth
        assert float(off.max() - off.min()) < 1e-5
        error = torchfits.read(str(out / f"error_Euclid_{band}.fits"))
        torch.testing.assert_close(error, torch.full((size, size), 0.1 * times))
        # the middle of the patch is where it should be
        wcs = WCS(dict(torchfits.read_header(path, 0)))
        middle = torch.tensor([(size - 1) / 2]).double()
        ra, dec = wcs.pixel_to_world(middle, middle)
        assert (float(ra), float(dec)) == pytest.approx((RA, DEC), abs=1e-9)


def test_sessions_share_the_skies_of_a_patch(tmp_path, monkeypatch, capsys):
    """Each field is taken once, also one that is prepared late. One that never comes is named in the end."""
    folder, out, made = tmp_path / "fields", tmp_path / "skies", []
    folder.mkdir(), out.mkdir()
    (tmp_path / "patch.json").write_text(
        json.dumps([{"name": n} for n in ("p0", "p1", "p2", "p3")])
    )
    for name in ("p0", "p1"):
        (folder / f"{name}.pt").touch()
    (out / "p0.taken").mkdir()  # by another session

    def one_sky(path, *_):
        made.append(path.stem)
        return {}

    def sleep(_):
        (folder / "p2.pt").touch()
        clock[0] += 61

    clock = [0.0]
    monkeypatch.setattr(patch, "one_sky", one_sky)
    monkeypatch.setattr(patch, "load", lambda *_: None)
    monkeypatch.setattr(patch, "load_sure", lambda *_: None)
    monkeypatch.setattr(patch, "Learned", lambda **_: None)
    monkeypatch.setattr(patch.time, "time", lambda: clock[0])
    monkeypatch.setattr(patch.time, "sleep", sleep)
    names = dict.fromkeys(("rule", "sure", "scratch"), tmp_path) | {"device": "cpu"}
    patch.skies(
        argparse.Namespace(
            list=tmp_path / "patch.json", fields=folder, out=out, wait=2, **names
        )
    )
    assert made == ["p1", "p2"] == sorted(p.stem for p in out.glob("*.pt"))
    assert "not prepared: p3" in capsys.readouterr().out


def test_a_picture_of_a_patch_shows_the_colour_of_a_star(tmp_path, monkeypatch):
    """A star with the light that looks white is white at every zoom, though the filters have different blurs, and it is
    where it should be: near the north-western corner."""
    image = pytest.importorskip("PIL.Image")
    monkeypatch.setattr(patch, "TILE", 64)
    size, blurs, white = 150, [3.0, 6.0, 8.0], [0.4, 0.8, 1.0]
    header = dict(prepare.grid(RA, DEC, 1.0, size).header)
    up, across = torch.meshgrid(*[torch.arange(size) * 1.0] * 2, indexing="ij")
    r2 = (across - 129) ** 2 + (up - 140) ** 2
    for band, blur, light in zip("abc", blurs, white, strict=True):
        s = blur / patch.FWHM
        star = 60 * light * torch.exp(-r2 / 2 / s**2) / s**2
        torchfits.write(str(tmp_path / f"sky_{band}.fits"), star, header=header)
    options = {"bands": "a,b,c", "kind": "sky", "blurs": blurs, "white": white}
    options |= {"files": "png", "quality": 82, "maps": tmp_path, "out": tmp_path}
    patch.tiles(argparse.Namespace(**options))
    names = sorted(p.stem for p in tmp_path.glob("*.png"))
    assert len(names) == 9 + 4 + 1
    for level, name in enumerate(("0_2_2", "1_1_1", "2_0_0")):
        with image.open(tmp_path / f"{name}.png") as p:
            picture = torch.tensor(np.asarray(p))
        # the star is 10 cells from the northern edge, and in the third small picture
        row, column = (size - 1 - 140) >> level, (129 - 128 * (level < 2)) >> level
        there = picture[row, column].float()
        assert there.min() > 0.85 * there.max() > 100, (level, there)
        assert picture.amax() - there.max() <= 0.1 * there.max()


# ------------------------------------------------------------------ a patch on two dates
def test_every_job_of_the_script_is_known():
    """One that the list leaves out would end before it begins."""
    script = (Path(__file__).parent / "canfar.sh").read_text()
    told = set(re.findall(r"^#   canfar.sh (\w+)", script, re.M)) - {"jobs"}
    first = script[script.index("case $JOB in\n  prepare)") :]
    first = first[: first.index("esac")]
    known = {
        w
        for line in re.findall(r"^  ([\w |]+)\)", first, re.M)
        for w in line.split(" | ")
    }
    assert told and told == known


def test_what_is_new_on_a_second_date_is_found(field, tmp_path, monkeypatch):
    """One star of many is new. Both halves of the exposures show it, with the light that it has. The other background of
    that date does not look like a change."""
    monkeypatch.setattr(patch, "STEP", 6.0)
    monkeypatch.setattr(dates, "STEP", 6.0)
    monkeypatch.setattr(euclid, "SIZE", 16.0)
    monkeypatch.setattr(dates, "COLOUR", {"F150W": 1.0, "F277W": 1.5})
    widths = {band: fwhm * pixel for band, (pixel, fwhm) in FILTERS.items()}
    monkeypatch.setattr(dates, "WIDTH", widths)
    at, height = (1.1, -0.7), {"F150W": 2.0, "F277W": 3.0}
    opened, light = {"old": {}, "new": {}}, {}
    for band, (pixel, fwhm) in FILTERS.items():
        target, clean, _ = field[1][band]
        cells, width = target.shape[0], fwhm * pixel
        light[band] = height[band] * math.pi * width**2 / 4 / math.log(2)
        both = []
        for k, e in enumerate(clean.values()):
            x, y = _positions(e, target, cells)
            r2 = sum(
                ((p - (cells - 1) / 2) * SIZE / cells - c) ** 2
                for p, c in zip((x, y), at, strict=True)
            )
            star = height[band] * torch.exp(-4 * math.log(2) * r2 / width**2)
            later = replace(e, data=e.data + star.float() + 0.2)  # as much as the noise
            when = [0.0, 0.01, 180.0, 180.01, 194.0, 194.01][k]
            both.append(replace(later if k >= 2 else e, time_mjd=when))
        for name, few in ("old", both[:2]), ("new", both[2:]):
            opened[name][band] = SimpleNamespace(exposures=few, fwhm=width)
    for name, count in ("old", 2), ("new", 4):
        files = [f"EUC_VIS_SWL-DET-000{k // 4}-0{k % 4}-1-0_x[1]" for k in range(count)]
        report = {"report": {b: {"files": files} for b in FILTERS}}
        (tmp_path / f"{name}.json").write_text(json.dumps(report))
    about = {"name": "a000", "target": f"{RA} {DEC} 1 0 0"}
    monkeypatch.setattr(dates, "open_field", lambda p, *_: (about, opened[p.stem]))
    monkeypatch.setattr(patch, "open_field", lambda p, *_: (about, opened[p.stem]))
    prior = Learned()
    torch.save(
        patch.one_sky(tmp_path / "old.pt", prior, tmp_path, "cpu"), tmp_path / "sky"
    )
    old, new = (tmp_path / f"{n}.pt" for n in opened)
    found = dates.one_place(old, new, tmp_path / "sky", prior, tmp_path, "cpu")
    target = grid(RA, DEC, 1.0, 2.0)
    ra, dec = target.wcs.pixel_to_world(*(torch.tensor([0.5 + c]).double() for c in at))
    assert sorted(c["band"] for c in found["changes"]) == sorted(FILTERS)
    for c in found["changes"]:
        k = list(FILTERS).index(c["band"])
        across = (c["ra"] - float(ra)) * math.cos(math.radians(DEC))
        assert math.hypot(across, c["dec"] - float(dec)) * 3600 < 0.03
        assert c["change snr"][k] > 15
        assert min(c["first half snr"][k], c["second half snr"][k]) > 8
        assert c["change flux"][k] == pytest.approx(light[c["band"]], rel=0.15)
        assert abs(c["before flux"][k]) < 0.15 * light[c["band"]]
    allowed = dates.allowances([found])
    assert all(0.8 < noise < 1.4 for noise, _ in allowed.values())
    (one,) = dates.objects(found, allowed)
    assert sorted(one["filters"]) == sorted(FILTERS)
    # as much of the light may move with a wrong blur, so it says nothing any more
    assert not dates.objects(found, {b: (1.0, 1.0) for b in FILTERS})
    before, after, change = found["stamps"][0].float()
    middle = dates.STAMP, dates.STAMP
    assert (change[:, *middle] > 0.95 * change.amax((-1, -2))).all()
    assert (after[:, *middle] > before[:, *middle] + 10).all()
    for name, t in found["tables"].items():
        assert t.shape[0] == 4, name  # its own value, and the later date's in all
    t = found["tables"]["matched filter, all"]
    # the brightest sources of the first date are there on the second one, and brighter
    assert (t[3][:5] > t[0][:5]).all()
    assert abs(found["tables"]["chance"][0]).max() > 3
    # the fluxes of all other sources are the same on both dates, within their errors
    assert found["fluxes"].shape == (2, 8, found["sources"].shape[1])
    assert found["sources"].shape[1] > 4
    apart = (found["sources"] - torch.stack([ra, dec])).T
    star = int(
        (apart * apart.new_tensor([math.cos(math.radians(DEC)), 1]))
        .norm(dim=1)
        .argmin()
    )
    for f in found["fluxes"].double().numpy():
        snr, ways = dates.pulls(f)
        assert snr[star] > 10 and len(ways) == 3
        for pull in map(np.abs, ways.values()):
            assert pull[star] > 15 and pull.argmax() == star
            others = np.delete(pull, star)
            assert np.median(others) < 1.2 and others.max() < 6
        # two exposures against four; a value that is left out can matter for one star
        assert np.median(f[1] / f[3]) == pytest.approx(2**0.5, rel=0.02)
        assert 1.2 < f[1, star] / f[3, star] < 1.7
    # the map of the change says the same as the table of its peaks
    c = found["changes"][0]
    k = list(FILTERS).index(c["band"])
    y, x = divmod(int(found["change"][k].float().argmax()), found["change"].shape[-1])
    assert float(found["change"][k, y, x]) == pytest.approx(
        c["change snr"][k], rel=1e-3
    )
    error = float(found["noise"][k, y, x] * found["usual noise"][k])
    assert error == pytest.approx(c["change error"][k], rel=2e-3)
    assert c["change flux"][k] / error == pytest.approx(c["change snr"][k], rel=3e-3)
    (tmp_path / "out").mkdir()
    torch.save(found, tmp_path / "out" / "a.pt")
    a = argparse.Namespace(out=tmp_path / "out", file=tmp_path / "changes.json")
    dates.report(a)
    told = json.loads(a.file.read_text())
    assert [c["place"] for c in told["changes"]] == [about["name"]]
    assert told["places"] == 1 and len(told["sources"]) == 2 * len(FILTERS) + 1
    assert list(told["fluxes"]) == list(FILTERS)
    stamps = torch.load(a.file.with_suffix(".pt"), weights_only=True)
    assert stamps.shape == (1, *found["stamps"].shape[1:])
    # it is clear, and has its light on both later visits
    assert told["changes"][0]["clear"]
    for name in opened:
        (tmp_path / f"{name}s.json").write_text(json.dumps([about | {"name": name}]))
    a = argparse.Namespace(
        old=tmp_path / "olds.json",
        new=tmp_path / "news.json",
        old_fields=tmp_path,
        new_fields=tmp_path,
        rule=None,
        sure=None,
        changes=tmp_path / "changes.json",
        out=tmp_path / "curves",
        scratch=tmp_path,
        device="cpu",
        apart=0.1,
        names="",
        part="",
        others=0.0,
    )
    told["changes"][0]["place"] = "old"
    a.changes.write_text(json.dumps(told))
    monkeypatch.setattr(dates, "load", lambda *_: None)
    monkeypatch.setattr(dates, "load_sure", lambda *_: None)
    dates.curves(a)
    dates.curves(a)  # nothing is left to do
    rows = json.loads((a.out / "old.json").read_text())
    assert len(rows) == len(FILTERS) * 3 * 2
    for band in FILTERS:
        for way, most in ("point", 0.2), ("beyond", 0.15):
            curve = [r for r in rows if r["band"] == band and r["way"] == way]
            assert [r["mjd"] for r in curve] == pytest.approx([0.005, 180.005, 194.005])
            first, *later = (r["flux"] / light[band] for r in curve)
            assert all(0 < r["error"] < 0.2 * light[band] for r in curve)
            assert later == pytest.approx([first + 1] * 2, abs=most)
    # every exposure by itself, only where that was asked for, and other sources too
    single = argparse.Namespace(
        **vars(a)
        | {"apart": 0.0, "names": "old,none", "part": "single", "others": 30.0}
    )
    dates.curves(single)
    rows = json.loads((a.out / "single" / "old.json").read_text())
    assert {r["exposures"] for r in rows} == {1}
    given = len({r["mjd"] for r in rows})
    numbers = {r["number"]: (r["ra"], r["dec"]) for r in rows}
    assert given > 3 and len(rows) == len(FILTERS) * given * 2 * len(numbers)
    assert min(numbers) == 1 - len(numbers) < 0 and max(numbers) >= 0
    # the other sources are far from the change, and the same on all dates
    where = numbers.pop(max(numbers))
    for band in FILTERS:
        for n, (ra, dec) in numbers.items():
            across = (ra - where[0]) * math.cos(math.radians(DEC))
            assert math.hypot(across, dec - where[1]) * 3600 > 0.99 * dates.ALONE
            f, e = np.array(
                [
                    (r["flux"], r["error"])
                    for r in rows
                    if (r["number"], r["band"], r["way"]) == (n, band, "beyond")
                ]
            ).T
            assert ((f - f.mean()) ** 2 / e**2).sum() < 4 * len(f)
    dates.curves(argparse.Namespace(**vars(a) | {"names": "none", "part": "nothing"}))
    assert not list((a.out / "nothing").iterdir())


def test_a_star_that_moved_is_told_from_the_galaxies_that_did_not(
    tmp_path, monkeypatch, capsys
):
    """Two dates of 25 sources, a third of them galaxies. One star goes 12 mas to the east and 9 to the south and loses a
    tenth of its light, and another one is gone."""
    torch.manual_seed(0)
    side, pixel, width, noise, moved, gone = 18.0, 0.1, 1.8, 0.05, 7, 11
    monkeypatch.setattr(motions, "SIDE", side)
    monkeypatch.setattr(motions, "STEP", side - 1)
    place = motions.grid(RA, DEC, 1.0, 1.0).wcs
    steps = 3.2 * (torch.arange(25)[:, None] // torch.tensor([1, 5]) % 5 - 2).double()
    at = steps + 0.8 * torch.rand(25, 2).double() - 0.4  # arcsec to the west and north
    galaxy = torch.arange(25) % 3 == 0
    spread = (0.1 + 8.0 * galaxy + (width / 2.3548) ** 2 - 0.1).double()
    flux = 10 ** (0.8 * torch.rand(25).double() + 0.9 + 0.4 * galaxy)

    def seen(k: int, later: bool) -> Exposure:
        n = round(side / pixel)
        header = wcs(pixel, 0.3 + 0.8 * k, *(3 * torch.rand(2)).tolist(), n)
        now, light = at.clone(), flux.clone()
        if later:
            now[moved] += torch.tensor([-0.012, -0.009])
            light[moved], light[gone] = 0.9 * light[moved], 0.0
        x, y = WCS(header).world_to_pixel(*place.pixel_to_world(*now.T))
        grid = torch.arange(n).double()
        far = (grid - x[:, None]) ** 2, (grid - y[:, None]) ** 2
        near = [torch.exp(-r2 / 2 / spread[:, None]) for r2 in far]
        shown = torch.einsum("k,kx,ky->yx", light / 2 / math.pi / spread, *near)
        data = shown + noise * torch.randn(n, n)
        return Exposure(
            data.float(),
            torch.full((n, n), noise**2),
            header,
            Response(table(width), error=0.001),
            motions.BAND,
            time_mjd=60705.0 if later else 60525.0,
        )

    dates = {"a000": [seen(k, False) for k in range(3)]}
    dates["b000"] = [seen(k, True) for k in range(3)]
    for name in dates:
        (tmp_path / f"{name}.json").write_text(
            json.dumps([{"name": name, "ra": RA, "dec": DEC}])
        )
    monkeypatch.setattr(motions, "fetched", lambda f, folder: [f["name"]])
    monkeypatch.setattr(
        motions, "open_exposures", lambda paths, shown, target: dates[paths[0]]
    )
    monkeypatch.setattr(motions, "response", lambda path: None)
    monkeypatch.setattr(motions.shutil, "rmtree", lambda path, **how: None)
    run = SimpleNamespace(
        old=tmp_path / "a000.json",
        new=tmp_path / "b000.json",
        blur=None,
        out=tmp_path / "out",
        scratch=tmp_path,
        names=None,
    )
    motions.look(run)
    motions.look(run)  # another session finds nothing left to do
    assert capsys.readouterr().out.count("exposures") == 1
    found = torch.load(tmp_path / "out/a000.pt", weights_only=True)
    s, c = found["sources"], found["changes"]
    where = place.world_to_pixel(s["ra"], s["dec"])
    apart = torch.hypot(*(a[:, None] - b for a, b in zip(where, at.T, strict=True)))
    assert apart.min(1).values.max() < 0.05 and len(apart) == 25
    index = apart.argmin(1)
    error = s["covariance"].diagonal(dim1=1, dim2=2).sqrt()
    want = torch.zeros(25, 3).double()
    want[moved] = torch.tensor([0.012, -0.009, -0.1])
    want[gone] = torch.tensor([0.0, 0.0, -1.0])
    there = index != gone
    off = ((s["shift"] - want[index]) / error)[there]
    print(off.abs().amax(0), error[there].median(0).values)
    assert off.abs().max() < 4.5
    one = torch.nonzero(index == moved)[0, 0]
    assert (s["shift"][one].abs() > 5 * error[one]).all()
    round_ = s["share in the blur"]
    assert round_[there & ~galaxy[index]].min() > 0.85
    assert round_[galaxy[index]].max() < 0.7
    # what went is a change of its own, with all of its light
    k = int(c["snr"].argmin())
    x, y = place.world_to_pixel(c["ra"][k], c["dec"][k])
    assert math.hypot(float(x - at[gone, 0]), float(y - at[gone, 1])) < 0.02
    assert -float(c["flux"][k]) == pytest.approx(float(flux[gone]) * pixel**2, rel=0.05)
    assert abs(float(c["after"][k])) < 5 * float(c["after, error"][k])
    assert c["stamps"].shape == (len(c["ra"]), 3, *(2 * motions.KEPT + 1,) * 2)
    # Gaia has the star where it was in 2017.5
    years, epoch = 180 / 365.25, 2000 + (60615.0 - 51544.5) / 365.25
    pm = [12 / years, -9 / years]
    ra, dec = (float(s[k][one]) for k in ("ra", "dec"))
    ra -= pm[0] * (epoch - 2017.5) / 3.6e6 / math.cos(math.radians(dec))
    dec -= pm[1] * (epoch - 2017.5) / 3.6e6
    keys = "source_id ref_epoch ra dec ra_error dec_error parallax parallax_error pmra pmra_error pmdec pmdec_error"
    row = [1, 2017.5, ra, dec, 0.1, 0.1, 0.0, 0.1, pm[0], 0.1, pm[1], 0.1]
    lines = [[*keys.split(), "phot_g_mean_mag", "bp_rp", "ruwe"], [*row, 19, 1, 1]]
    (tmp_path / "gaia.csv").write_text(
        "\n".join(",".join(map(str, line)) for line in lines) + "\n"
    )
    gaia = motions.gaia_shifts(tmp_path / "gaia.csv", 60525.0, 60705.0)
    assert [float(gaia[k][0]) for k in ("east", "north")] == pytest.approx(
        [12, -9], abs=0.01
    )
    which, away = motions.nearest(s["ra"], s["dec"], gaia)
    assert int((away < 0.3).sum()) == 1 and float(away[one]) < 0.01
    # the report tells the star that moved and the one that went, with their matches in other tables
    x, y = (float(c[k][int(c["snr"].argmin())]) for k in ("ra", "dec"))
    (tmp_path / "other.csv").write_text(f"name,ra,dec\nfar,1.0,2.0\nit,{x},{y}\n")
    lines[1][3] += 1.0
    (tmp_path / "none.csv").write_text(
        "\n".join(",".join(map(str, line)) for line in lines) + "\n"
    )

    def told(table):
        motions.report(
            SimpleNamespace(
                out=tmp_path / "out",
                report=tmp_path / "all.json",
                gaia=tmp_path / table,
                near=[f"Other={tmp_path / 'other.csv'}"],
            )
        )
        capsys.readouterr()
        text = (tmp_path / "all.json").read_text()
        return json.loads(text, parse_constant=pytest.fail)

    all_, blind = told("gaia.csv"), told("none.csv")
    assert all_["sources"] == int((s["flux"] > 0).sum())
    known, there = (
        sum(v) for v in zip(*all_["sources with a shift, and all"].values())
    )
    assert known == all_["sources"] and there == len(s["snr"])
    assert all_["mjd"] == [60525.0, 60705.0]
    assert all_["moved"]["stars of Gaia"] == [1, 1]
    assert all_["stars of Gaia"]["G 19 to 20"]["stars"] == 1
    assert all_["moved in another way than Gaia says"]["stars of Gaia"] == [0, 1]
    assert blind["moved"]["stars of Gaia"] == [0, 0]
    assert blind["moved"]["other points"][0] == 1
    assert blind["moved"]["other galaxies"] == [0, 9]
    told_ = [
        next(m for m in r["moved or changed"] if m["moved"]) for r in (all_, blind)
    ]
    assert [m["what"] for m in told_] == ["stars of Gaia", "other points"]
    assert told_[0]["gaia_mas"] == pytest.approx([12, -9], abs=0.01)
    star = told_[1]
    assert star["ra"] == pytest.approx(float(s["ra"][one]), abs=1e-6)
    assert star["east_north_mas"] == pytest.approx([12, -9], abs=5)
    assert star["gain_percent"][0] == pytest.approx(-10, abs=4)
    # a star of G = 13 two arcsec away has all of them in its glare
    lines[1][3] += 2 / 3600 - 1.0
    lines[1][-3] = 13
    (tmp_path / "bright.csv").write_text(
        "\n".join(",".join(map(str, line)) for line in lines) + "\n"
    )
    # also if Gaia has only its place, as for a close pair
    lines[1][6:12] = [""] * 6
    (tmp_path / "pair.csv").write_text(
        "\n".join(",".join(map(str, line)) for line in lines) + "\n"
    )
    for which in ("bright.csv", "pair.csv"):
        glare = told(which)
        assert not glare["moved or changed"] and not glare["came or went"]
        assert glare["beside a bright star"]["sources"] == all_["sources"]
        assert glare["beside a bright star"]["came or went"] == 1
    # and a star for which Gaia has only its place is not one that it says has moved
    lines[1][2:4], lines[1][-3] = [float(s[k][one]) for k in ("ra", "dec")], 19
    (tmp_path / "still.csv").write_text(
        "\n".join(",".join(map(str, line)) for line in lines) + "\n"
    )
    still = told("still.csv")
    assert still["moved"]["stars of Gaia"] == [0, 0]
    assert still["moved"]["other points"] == blind["moved"]["other points"]
    assert still["stars of Gaia"]["G 19 to 20"]["stars"] == 0
    (went,) = blind["came or went"]
    assert went["snr"] < 0 and went["Other"]["name"] == "it" and "Other" not in star
    assert went["before"][0] == pytest.approx(float(flux[gone]) * pixel**2, rel=0.05)
    assert went["exposures"] == [3, 3]
    # had one exposure alone shown it, it might be a cosmic ray
    c["exposures"][:, 0] = 1
    torch.save(found, tmp_path / "out/a000.pt")
    lines[1][3] += 1.0
    alone = told("none.csv")
    assert not alone["came or went"] and len(alone["seen by one exposure"]) == 1
    # a change of a source without a known shift is not lost, unless a change of the blur can make it
    more = {k: torch.cat([v, v[:1]]) for k, v in c.items()}
    for k, v in {
        "ra": float(s["ra"][one]),
        "dec": float(s["dec"][one]),
        "snr": 9.0,
        "flux": 1.0,
        "before": 1.0,
        "before, error": 0.1,
        "after": 2.0,
        "after, error": 0.1,
        "exposures": 3,
    }.items():
        more[k][-1] = v

    def others():
        torch.save(found | {"changes": more}, tmp_path / "out/a000.pt")
        r = told("none.csv")
        rows = [m for m in r["other changes"] if m["snr"] > 0]
        return rows, r["changes that the blur can make"]

    assert others()[0] == []  # it is in the list of what moved
    s["covariance"][one] = math.inf
    (row,), before = others()
    assert row["ra"] == pytest.approx(float(s["ra"][one]), abs=1e-6)
    assert row["before"] == [1.0, 0.1] and row["exposures"] == [3, 3]
    assert row["nearest_source"]["arcsec"] < 1e-3
    # chance alone would make some as faint as this in a search of the whole patch
    more["snr"][-1] = 5.9
    assert others() == ([], before)
    # and what one date did not see has not changed
    more["snr"][-1], more["exposures"][-1] = 9.0, torch.tensor([0, 3])
    assert others() == ([], before)
    more["exposures"][-1] = 3
    more["flux"][-1] = 0.07 * float(s["flux"][one] * s["share in the blur"][one])
    assert others() == ([], before + 1)


def test_a_place_that_fails_does_not_stop_the_others(tmp_path, monkeypatch):
    fields = [{"name": f"a00{k}", "ra": 53.0 + k, "dec": -27.0} for k in range(3)]
    for date in "ab":
        named = [f | {"name": date + f["name"][1:]} for f in fields]
        (tmp_path / f"{date}.json").write_text(json.dumps(named))

    def one_place(old, new, target):
        if round(target.wcs.pixel_to_world(500.0, 500.0)[0].item()) == 54:
            raise RuntimeError("it did not settle")
        return {"sources": {"ra": [1]}, "changes": {"ra": []}}

    monkeypatch.setattr(motions, "response", lambda path: None)
    monkeypatch.setattr(
        motions, "fetched", lambda field, folder: folder.mkdir(exist_ok=True)
    )
    monkeypatch.setattr(motions, "open_exposures", lambda *a, **k: [])
    monkeypatch.setattr(motions, "one_place", one_place)
    run = SimpleNamespace(
        old=tmp_path / "a.json",
        new=tmp_path / "b.json",
        blur=None,
        out=tmp_path / "out",
        scratch=tmp_path,
        names=None,
    )
    with pytest.raises(SystemExit, match="a001"):
        motions.look(run)
    assert "did not settle" in (run.out / "a001.failed").read_text()
    assert sorted(p.name for p in run.out.glob("*.pt")) == ["a000.pt", "a002.pt"]
    assert not list(tmp_path.glob("00?"))


def test_the_change_that_a_place_shares_is_told_from_the_sources_that_really_changed():
    """Three places whose sources all gain -3, +2 and 0% as the blur changes, and one in ten really changes by half."""
    torch.manual_seed(0)
    place = torch.arange(3).repeat_interleave(400)
    truth = torch.tensor([-0.03, 0.02, 0.0], dtype=torch.float64)
    error = (0.01 + 0.1 * torch.rand(20, 1200).double()) * 0.7
    value = truth[place] + error * torch.randn(20, 1200).double()
    value += 0.5 * (torch.rand(20, 1200) < 0.1)
    some = torch.rand(1200) < 0.9
    value[:, ~some] = 7.0  # what must not be looked at
    off = []
    for v, e in zip(value, error, strict=True):
        mean, sigma = motions.zeros(v[:, None], e[:, None], place, some)
        off.append((mean[:, 0] - truth) / sigma[:, 0])
    off = torch.stack(off)
    print(off.mean(), off.std())
    assert abs(float(off.mean())) < 1 and 0.8 < float(off.std()) < 1.3


def test_only_a_lone_change_of_one_sign_that_both_halves_show_is_clear():
    n = 2 * dates.STAMP + 1
    y, x = (p - dates.STAMP for p in np.mgrid[:n, :n])
    blob = np.exp(-(x**2 + y**2) / 8)

    def one(snr, halves=None, dec=0.0, spoil=0.0):
        """A change with another peak of the size ``spoil``, 15 cells away."""
        a, b = halves or (0.7 * snr, 0.7 * snr)
        o = {"ra": 53.0, "dec": dec, "change snr": [snr, 0.0]}
        o |= {"first half snr": [a, 0.0], "second half snr": [b, 0.0]}
        m = snr * blob + spoil * np.exp(-((x - 15) ** 2 + y**2) / 8)
        return o, torch.tensor(np.stack([m * 0, m * 0, m]))[:, None]

    def judge(*those):
        return dates.clear(*zip(*those, strict=True))

    far = [{"dec": 0.01 * k} for k in range(6)]
    cases = (
        one(20.0, **far[0]),
        one(-20.0, spoil=8.0, **far[1]),  # less than half of it, of the other sign
        one(-20.0, spoil=12.0, **far[2]),
        one(20.0, spoil=12.0, **far[3]),
        one(5.0, **far[4]),
        one(20.0, halves=(1.0, 27.0), **far[5]),  # a cosmic ray
    )
    assert judge(*cases) == [True, True, False, False, False, False]
    # a half without an exposure says nothing against it
    assert judge(one(20.0, halves=(0.0, 20.0))) == [True]
    # a crowd is what is left of a bright star
    assert judge(*(one(20.0, dec=k / 3600) for k in range(9))) == [False] * 9


def test_a_wrong_blur_moves_the_light_of_a_star_more_than_that_of_a_wide_galaxy():
    width, cells = 7.5, torch.arange(201.0) - 100
    r2 = cells[:, None] ** 2 + cells**2

    def seen(wider: float) -> torch.Tensor:
        """A source of unit flux through a blur of so many times the width."""
        area = (wider * width) ** 2 / 2
        return torch.exp(-math.pi * r2 / area) / area

    star, galaxy = (dates.around(seen(w), width) for w in (1.0, 5.0))
    assert float(star[100, 100]) == pytest.approx(1.0, rel=0.02)
    assert float(galaxy[100, 100]) == pytest.approx(5**-2.5, rel=0.1)
    assert float(star[100, 150]) < 0.01


def test_the_error_of_a_blur_shows_between_two_dates(field, tmp_path, monkeypatch):
    """The second date sees the stars through a blur 6% wider than its table says, or through the one that it says."""
    opened, width = blur_error.open_field, FILTERS["F277W"][1]

    def on_two_dates(wider: float):
        def read(*args):
            about, filters = opened(*args)
            f = filters.pop("F277W")
            first, second = (Response(table(w)) for w in (width, width / wider))
            exposures = [
                replace(
                    e, time_mjd=6e4 + 100 * (k > 2), response=second if k > 2 else first
                )
                for k, e in enumerate(f.exposures)
            ]
            return about, {"F277W": replace(f, exposures=exposures)}

        return read

    found = {}
    monkeypatch.setattr(score, "own_blurs", lambda *_: [Response(table(width))])
    for name, wider in (("right", 1.0), ("wrong", 1.06)):
        monkeypatch.setattr(blur_error, "open_field", on_two_dates(wider))
        sample = blur_error.one_place(
            [field[0] / "made.pt"], Learned(), tmp_path, "cpu"
        )
        (tmp_path / name).mkdir()
        torch.save(sample, tmp_path / name / "made.pt")
        blur_error.fit(tmp_path / f"{name}.json", [tmp_path / name])
        found[name] = json.loads((tmp_path / f"{name}.json").read_text())["JWST"]
    assert {f["pairs of dates"] for f in found.values()} == {1}
    share = "share that one date gets wrong"
    print(found["right"][share], found["wrong"][share])
    assert found["right"][share] < 0.004 < 0.01 < found["wrong"][share]


def test_the_share_of_a_blur_is_found_beside_noise_and_true_changes(tmp_path):
    torch.manual_seed(0)
    count, rows = 20_000, len(blur_error.NAMES)
    moved = 10 ** (3 * torch.rand(count))
    sample = moved * torch.rand(rows, count)  # what does not explain it
    sample[blur_error.NAMES.index("record")] = moved
    sample[0] = (1 + (0.02 * moved) ** 2).sqrt() * torch.randn(count)
    sample[0, ::500] += 100  # what changed
    sample[0] += 0.01 * sample[1]  # a gain
    found = {
        "about": {},
        "names": blur_error.NAMES,
        "filters": {"F277W": [{"sample": sample}]},
    }
    torch.save(found, tmp_path / "a.pt")
    blur_error.fit(tmp_path / "out.json", [tmp_path])
    (told,) = json.loads((tmp_path / "out.json").read_text()).values()
    assert told["share that one date gets wrong"] == pytest.approx(
        0.02 / 2**0.5, rel=0.05
    )
    assert told["noise over stated"] == pytest.approx(1, abs=0.05)
    assert (
        min(told["loss above the best"], key=told["loss above the best"].get)
        == "record"
    )
    bright = told["classes"]["300 to inf"]
    assert bright["as stated"]["scatter"] > 8
    assert bright["with this error"]["scatter"] == pytest.approx(1, abs=0.06)


def test_errors_that_hold_are_told_from_those_that_are_too_small():
    draw = np.random.default_rng(0)
    light = 10 ** draw.uniform(0, 2, 20_000)  # in units of the error of the first date
    old = light + draw.normal(size=len(light))
    new = light + 0.5 * draw.normal(size=len(light))
    ones = np.ones(len(light))

    def table(error: float, way: str) -> dict[str, dict]:
        """As if the errors of the first date were stated as this."""
        both = old, error * ones, new, 0.5 * error * ones
        snr, ways = dates.pulls(np.stack([*both, *both]))
        return dates.hold(snr, ways[way])

    right = table(1.0, "as points")
    assert list(right) == ["1 to 3", "3 to 10", "10 to 30", "30 to 100"]
    for row in right.values():
        assert abs(row["median"]) < 0.05 and abs(row["width"] - 1) < 0.05
        assert abs(row["within one"] - 0.683) < 0.02
        assert abs(row["within two"] - 0.954) < 0.02
    for way in "as points", "beyond the common sky":
        small = table(0.5, way)
        assert all(abs(row["width"] - 2) < 0.1 for row in small.values())
    # what the blurs may have moved is part of the error
    fluxes = np.stack([old, ones, new, 0.5 * ones] * 2)
    pull, wide = (dates.pulls(fluxes, w)[1] for w in (0.0, 0.1 * light))
    last, more = "with the error of the blur", np.sqrt(1 + (0.1 * light) ** 2 / 1.25)
    assert np.array_equal(pull[last], pull["beyond the common sky"])
    assert np.allclose(wide[last] * more, pull[last])
    # a source without a flux on one of the dates says nothing
    old[::2] = np.inf
    fewer = table(1.0, "beyond the common sky")
    assert fewer["3 to 10"]["sources"] < 0.6 * right["3 to 10"]["sources"]


def test_real_sources_are_counted_above_the_lowest_threshold_that_serves():
    value = np.array([9.0, 3.0, 7.0, 5.0, 4.0, 8.0])
    sure = np.array([True, False, True, False, True, True])
    # in order of value: yes, yes, yes, no, yes, no
    assert dates.real(value, sure, 0.0) == (3, 7.0)
    assert dates.real(value, sure, 0.2) == (4, 4.0)
    assert dates.real(value, sure, 0.5) == (4, 3.0)
    assert dates.real(value[3:4], sure[3:4], 0.1) == (0, math.inf)


def test_the_brightest_peak_stands_for_all_near_it():
    m = torch.zeros(80, 80)
    m[20, 20], m[20, 27], m[20, 45], m[60, 3], m[61, 70] = 9.0, 8.0, 7.0, 6.0, 4.0
    y, x = dates.peaks(m, 5.0, 0.1)  # one arcsec is ten cells
    assert list(zip(y.tolist(), x.tolist(), strict=True)) == [
        (20, 20),
        (20, 45),
        (60, 3),
    ]


def test_a_file_tells_which_exposure_of_its_visit_it_is():
    vis = "VIS/2964/EUC_VIS_SWL-DET-002964-03-1-0000000__20241017T042758.fits[7][0:64]"
    nir = "NIR/2964/EUC_NIR_W-CAL-IMAGE_H-2964-2_20241022T.fits[5][320:800]"
    assert [dates.dither(f) for f in (vis, nir)] == [3, 2]
    with pytest.raises(ValueError, match="does not tell"):
        dates.dither("jw01234001001_02101_00001_nrcb1_cal.fits")


# ------------------------------------------------------------------ the pattern of a detector
CORNERS = (0, 0), (1, 0), (0, 2), (2, 1), (1, 1), (1, 1)  # blocks
PART = 0.4  # of the variance of an exposure that stays on the detector


@pytest.fixture
def patterned(tmp_path, monkeypatch):
    """A prepared field of one filter without light, whose exposures share a pattern on the pixels of their detector. They
    look at different places, but for the last two, which see one place with the same pixels. In the last file of the two
    the pattern is not there."""
    monkeypatch.setattr(
        score, "own_blurs", lambda b, *_: [Response(table(FILTERS[b][1]))]
    )
    chance = torch.Generator().manual_seed(8)
    pixel, n, side = FILTERS["F277W"][0], 10, 32
    count, wide = len(CORNERS), (n + 2) * side
    shared = torch.randn(wide, wide, generator=chance)
    new = torch.randn(count, n, n, side, side, generator=chance)
    away = 3.0 * torch.randn(count, 2, generator=chance).double()  # arcsec
    away[-1] = away[-2]
    data, place = [], []
    for k, (row, column) in enumerate(CORNERS):
        cut = shared[row * side : (row + n) * side, column * side : (column + n) * side]
        cut = cut.view(n, side, n, side).permute(0, 2, 1, 3)
        data.append((1 - PART) ** 0.5 * new[k] + PART**0.5 * cut)
        y, x = torch.meshgrid(
            *(torch.arange(n + 1, dtype=torch.float64) for _ in range(2)), indexing="ij"
        )
        corner = torch.stack([x + column, y + row]) - (n + 2) / 2
        place.append(corner * side * pixel + away[k][:, None, None])
    shape = count, n, n, side, side
    weight = torch.full(shape, 100, dtype=torch.uint8)
    weight[0, 3, 4, :5, :5] = 0
    weight[1, 2, 2, :3] += 128
    band = {
        "data": torch.stack(data).half(),
        "weight": weight,
        "sky": torch.zeros(shape).half(),
        "place": torch.stack(place).float(),
        "scale": torch.full((count,), 0.01),
        "light": torch.full((count,), 0.02),
        "sigma": 0.5,
        "width_arcsec": 0.12,
    }
    about = {"name": "dark", "kind": "blank", "test": False}
    about |= {"ra": RA, "dec": DEC, "detector": "NRCB1"}
    seen = {"moved_arcsec": [0.0] * count, "moved_again_arcsec": {}}
    seen |= {"noise": [1.0] * count, "files": [f"jw{k}" for k in range(count)]}
    path = tmp_path / "with" / "dark.pt"
    path.parent.mkdir()
    torch.save({"about": about, "size": SIZE, "bands": {"F277W": band}}, path)
    path.with_suffix(".json").write_text(
        json.dumps(about | {"report": {"F277W": seen}})
    )
    return path


def test_a_pattern_tells_where_each_cutout_was_and_is_taken_out(patterned, tmp_path):
    pattern.clean(patterned, tmp_path / "without", None, "cpu")
    clean = tmp_path / "without" / "dark.pt"
    before, after = (torch.load(p)["bands"]["F277W"] for p in (patterned, clean))
    corners = torch.tensor(CORNERS)
    assert torch.equal(after["spot"][:, 1:], corners)
    report = json.loads(clean.with_suffix(".json").read_text())["report"]["F277W"]
    assert report["shared"] == pytest.approx([PART] * len(CORNERS), abs=0.05)
    # Five others tell the pattern of each, or four for the two that see one place.
    left = torch.tensor([5.0] * 4 + [4.0] * 2)
    left = 1 - PART + PART / (1 + left * PART / (1 - PART))
    used = (after["weight"] > 0) & (after["weight"] < 128)
    middle = slice(2, 8), slice(2, 8)  # that all others see
    for k, best in enumerate(left):
        keep = used[k][middle]
        value = after["data"][k][middle][keep].float()
        assert float(value.var()) == pytest.approx(float(best), rel=0.06)
        told = 1 / (after["scale"][k] * after["weight"][k][middle][keep].float())
        assert float(told.mean()) == pytest.approx(float(best), rel=0.06)
    # The same values are refused or missing, and photons add as much noise as before.
    old = before["weight"]
    assert torch.equal(after["weight"] == 0, old == 0)
    assert torch.equal(after["weight"] >= 128, old >= 128)
    photon = [score.open_field(p, None, "cpu")[1]["F277W"] for p in (patterned, clean)]
    a, b = (f.exposures[2].photon.median() for f in photon)
    assert float(b) == pytest.approx(float(a), rel=0.1)


def test_cutouts_are_placed_by_all_exposures_together(patterned, monkeypatch):
    """What two exposures alone have in common must not misplace them, such as stars that the common sky lacks. A cutout as
    large as the detector has only one place, and what looks at one place tells nothing."""
    _, field = score.open_field(patterned, None, "cpu")
    f = field["F277W"]
    chance = torch.Generator().manual_seed(2)
    # 0 and 1 agree on something at shifts of (4, 3) blocks, more than on the pattern
    more = (
        0.9 * f.exposures[0].data.std() * torch.randn(6 * 32, 7 * 32, generator=chance)
    )
    for e, at in ((f.exposures[0], (0, 0)), (f.exposures[1], (4 * 32, 3 * 32))):
        e.data[at[0] : at[0] + 6 * 32, at[1] : at[1] + 7 * 32] += more
    spectra = [pattern.spectra(*pattern.residual(f, k), (640, 640)) for k in (0, 1)]
    assert pattern.pair(*spectra, (640, 640))["shift"] == [4, 3]
    (found,) = pattern.detectors(field)
    corners = {k: c for (_, k), c in zip(found.members, found.corners, strict=True)}
    assert corners == dict(enumerate(CORNERS))
    # At one place the pattern counts neither for nor against.
    same = pattern.meeting(f.exposures[4].wcs.place, f.exposures[5].wcs.place)
    assert same.abs().max() < 1e-3
    monkeypatch.setitem(pattern.BLOCKS, "long", [10, 10])
    assert all(c == (0, 0) for d in pattern.detectors(field) for c in d.corners)


def test_exposures_that_see_one_place_do_not_check_each_other(patterned, tmp_path):
    pattern.clean(patterned, tmp_path / "without", None, "cpu")
    about, field = score.open_field(tmp_path / "without" / "dark.pt", None, "cpu")
    target = score.square(about, 0.04, 8.0, (0.0, 0.0))
    f, there = field["F277W"], {"F277W": list(range(len(CORNERS)))}
    assert score.gap(f, 4, f, 5, target) < 1e-3
    assert score.gap(f, 0, f, 1, target) > 0.5
    twins = {4, 5}
    for number in range(20):
        made, halves = score.split(there, {"F277W": 2}, field, target, number)
        parts = [set(made["F277W"]), *map(set, halves["F277W"])]
        assert len(parts[0]) == 2 and all(parts)
        assert not parts[0] & (parts[1] | parts[2]) and not parts[1] & parts[2]
        if twins & parts[0]:  # the other one may not check
            assert not twins & (parts[1] | parts[2])
        else:
            assert twins <= parts[1] or twins <= parts[2]
    # Without a word on the detector the order of the draw decides alone.
    unknown = {"F277W": replace(f, spots=None)}
    chance = torch.Generator().manual_seed(3)
    order = torch.randperm(len(CORNERS), generator=chance).tolist()
    made, halves = score.split(there, {"F277W": 2}, unknown, target, 3)
    assert made["F277W"] == order[:2]
    assert halves["F277W"] == (order[2::2], order[3::2])


def test_a_filter_that_sees_one_place_only_has_no_check(patterned, tmp_path):
    pattern.clean(patterned, tmp_path / "without", None, "cpu")
    about, field = score.open_field(tmp_path / "without" / "dark.pt", None, "cpu")
    target = score.square(about, 0.04, 8.0, (0.0, 0.0))
    _, halves = score.split({"F277W": [3, 4, 5]}, {"F277W": 1}, field, target, 0)
    assert not all(halves["F277W"])
