"""What changed in a year: two records of one deep field, subtracted (NGDEEP, NIRCam long-wave module b).

The exposures of both epochs are calibrated against one sky, lose the noise that they share on the pixels of the
detector and the drift of the readout, and are gathered into one record per epoch about that sky. The change between the
two records is searched for point sources. Signal-to-noise ratios count the scatter of the change where the sky is empty
as the noise.

usage: two_epochs.py CAL_DIR EPSF_FILE BAND OUT.json THREADS OLD_VISIT NEW_VISIT RA DEC SIZE [as-they-come]
with visits such as jw02079004002 and jw02079001002, and a square of SIZE arcsec around RA, DEC (degrees). The last word
leaves the shared noise and the drift in."""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
import torchfits

sys.path.insert(0, str(Path(__file__).parent))
from tasks_smacs import PITCH, nircam_blur, open_nircam
from torch import Tensor
from torch.nn import functional as F
from torchsky.experimental.learned import Learned
from torchsky.experimental.record import (
    Exposure,
    Record,
    Response,
    Sky,
    calibrate,
    gather,
    infer,
    predict,
    whiten,
)
from torchsky.map import Target

CORE = 9  # cells around a source in which a point source is compared with the change
SURE = 8.0  # standard deviations of a change that counts
PART = 512  # columns of the detector that one amplifier reads
LATTICE = 40  # cells between the places that tell the scatter of an empty sky
JANSKY = 1e6 * (math.pi / 180 / 3600) ** 2  # one MJy/sr times one arcsec^2


def square(ra: float, dec: float, size: float) -> Target:
    n = 2 * round(size / PITCH / 2)
    header = {
        "NAXIS": 2,
        "NAXIS1": n,
        "NAXIS2": n,
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
    }
    header |= {
        "CRPIX1": (n + 1) / 2,
        "CRPIX2": (n + 1) / 2,
        "CRVAL1": ra,
        "CRVAL2": dec,
    }
    return Target(header | {"CDELT1": -PITCH / 3600, "CDELT2": PITCH / 3600})


def opened(path: Path, response: Response, band: str) -> Exposure:
    """An exposure that knows how much noise each unit of light adds."""
    e = open_nircam(path, response, band)
    data, photons = (torchfits.read(str(path), hdu=i).float()[e.keep] for i in (1, 5))
    return replace(e, photon=photons.median() / data.median())


def empty(e: Exposure) -> Exposure:
    """An exposure that adds its blur to a record and no value."""
    return replace(e, mask=torch.zeros_like(e.keep))


def without_hits(e: Exposure, sky: Sky, sigma: float = 6.0) -> Exposure:
    """Leave out single values far from the sky.  Bright and steep parts of the sky get more room."""
    model = predict(sky, e)
    steep = (
        F.max_pool2d(model[None, None], 3, 1, 1)[0, 0]
        + F.max_pool2d(-model[None, None], 3, 1, 1)[0, 0]
    )
    noise = e.variance + e.photon * model.clamp(min=0)
    room = sigma * (noise + (0.05 * model) ** 2 + (0.25 * steep) ** 2).sqrt()
    return replace(e, mask=e.keep & ((e.data - model).abs() < room))


def steady(e: Exposure, sky: Sky) -> Exposure:
    """Take out the drift of the readout: what 512 pixels of a row have in common beyond the sky, then the same for columns.

    The power of these means by frequency across the lines tells the drift from the noise of the pixels, and a Wiener
    filter takes it. Wide structure goes with it. Both epochs have one sky, so no point source that changed is lost."""
    model = predict(sky, e)
    left = torch.where(e.keep, e.data - model, 0.0).nan_to_num()
    noise = (e.variance + e.photon * model.clamp(min=0)).nan_to_num(nan=math.inf)
    weight = torch.where(e.keep & (model < 3 * noise.sqrt()), 1 / noise, 0.0)
    pulls = (left * weight.sqrt()).abs()
    usual = 1.4826 * pulls[weight > 0].median()
    weight, data = torch.where(pulls < 4 * usual, weight, 0.0), e.data
    for turned in (False, True):
        r, w = (m.T if turned else m for m in (left, weight))
        lines = len(r)
        total, size = (m.reshape(lines, -1, PART).sum(2) for m in (r * w, w))
        seen, root = size > 0.1 * size.median(), size.clamp(min=1e-12).sqrt()
        waves = torch.fft.rfft(torch.where(seen, total / root, 0.0), dim=0)
        power = waves.abs().square().sum(1) / seen.sum()
        edges = torch.logspace(0, math.log10(len(power)), 12).round().long().unique()
        ring = torch.bucketize(torch.arange(len(power)), edges, right=True)
        mean = torch.zeros(len(edges) + 1).index_add_(0, ring, power)
        mean /= torch.bincount(ring, minlength=len(mean)).clamp(min=1)
        waves = waves * (1 - usual**2 / mean[ring].clamp(min=usual**2))[:, None]
        drift = torch.where(seen, torch.fft.irfft(waves, n=lines, dim=0) / root, 0.0)
        drift = drift.repeat_interleave(PART, 1)
        drift = drift.T if turned else drift
        data, left = data - drift, left - drift
    return replace(e, data=data)


def scatter(change: Record, sky: Sky, band: str) -> float:
    """The scatter of a change in units of its stated noise, at places on a lattice where the sky is empty."""
    o = torch.arange(LATTICE, change.target.shape[0] - LATTICE, LATTICE)
    y, x = (m.flatten() for m in torch.meshgrid(o, o, indexing="ij"))
    found = change.measure(
        band, *change.target.wcs.pixel_to_world(x.double(), y.double())
    )
    dark = sky.mean[0, 0][y, x] * PITCH**2 < 0.3 * found.error
    pulls = (found.flux / found.error)[dark & torch.isfinite(found.error)]
    low, high = pulls.quantile(torch.tensor([0.1587, 0.8413], dtype=pulls.dtype))
    return float(high - low) / 2


def stamps(record: Record, x: Tensor, y: Tensor, half: int) -> tuple[Tensor, Tensor]:
    """The sums of a record of one band around cells: data ``(N, Q, P)`` and weight ``(N, Q, Q, P)``."""
    o = torch.arange(-half, half + 1)
    rows, columns = y[:, None, None] + o[:, None], x[:, None, None] + o
    data, weight = (
        m[0][..., rows, columns].double().flatten(-2)
        for m in (record.data, record.weight)
    )
    return data.movedim(-2, 0), weight.movedim(-2, 0)


def shifted(kernel: Tensor, dx: Tensor, dy: Tensor) -> Tensor:
    """The kernels ``(Q, K, K)`` moved by (dx, dy) cells, ``(N, Q, K, K)``."""
    n = kernel.shape[-1]
    fy, fx = (
        torch.fft.fftfreq(n, dtype=dx.dtype)[:, None],
        torch.fft.rfftfreq(n, dtype=dx.dtype),
    )
    phase = torch.exp(
        -2j * math.pi * (fx * dx[:, None, None, None] + fy * dy[:, None, None, None])
    )
    return torch.fft.irfft2(torch.fft.rfft2(kernel) * phase, s=(n, n))


def most(data: Tensor, weight: Tensor) -> Tensor:
    """How much a free value in every cell would lower chi-square, per source: the most that any model can."""
    inverse = torch.linalg.pinv(weight.movedim(-1, 1), rtol=1e-6, hermitian=True)
    return torch.einsum("nqp,npqr,nrp->n", data, inverse, data)


def changes(change: Record, band: str, noise: float) -> list[dict[str, float]]:
    """The point sources among the changes, and how much of the change around each is one. ``noise`` is the scatter of
    an empty sky, over the stated one."""
    half, n = change.kernel.shape[-1] // 2, change.target.shape[0]
    cut = slice(half - CORE, half + CORE + 1)
    o = torch.arange(-CORE, CORE + 1.0)
    core = (torch.hypot(o[:, None], o) < CORE).flatten()
    rows = []
    for sign in (1, -1):
        found = change.detect(band, SURE * noise, negative=sign < 0)
        x, y = change.target.wcs.world_to_pixel(found["ra_deg"], found["dec_deg"])
        inside = (torch.minimum(x, y) > half + 1) & (torch.maximum(x, y) < n - half - 2)
        x, y = x[inside], y[inside]
        data, weight = (
            m[..., core]
            for m in stamps(change, x.round().long(), y.round().long(), CORE)
        )
        model = shifted(change.kernel[0].double(), x - x.round(), y - y.round())[
            ..., cut, cut
        ].flatten(-2)[..., core]
        norm = torch.einsum("nqp,nqrp,nrp->n", model, weight, model)
        flux = torch.einsum("nqp,nqp->n", model, data) / norm
        columns = {
            "ra_deg": (found["ra_deg"][inside], 6),
            "dec_deg": (found["dec_deg"][inside], 6),
            "snr": (sign * found["snr"][inside] / noise, 1),
            "change_nJy": (flux * PITCH**2 * JANSKY * 1e9, 2),
            "ab_magnitude": (
                -2.5 * torch.log10(flux.abs() * PITCH**2 * JANSKY / 3631),
                2,
            ),
            # chi-square that the point source takes away, over what a free value in every cell would
            "explained_by_a_point_source": (flux**2 * norm / most(data, weight), 3),
        }
        lists = [
            [round(v, digits) for v in values.tolist()]
            for values, digits in columns.values()
        ]
        rows += [
            dict(zip(columns, row, strict=True)) for row in zip(*lists, strict=True)
        ]
    return sorted(rows, key=lambda r: -r["explained_by_a_point_source"])


def write(path: str, name: str, rows: list[dict], about: dict) -> None:
    """A table as JSON, one row per line."""
    head = json.dumps(about, indent=1)[:-2]
    lines = ",\n".join(json.dumps(r) for r in rows)
    Path(path).write_text(f'{head},\n "{name}": [\n{lines}\n]}}\n')


def main(
    folder: str,
    table: str,
    band: str,
    out: str,
    threads: str,
    old: str,
    new: str,
    ra: str,
    dec: str,
    size: str,
    *how: str,
) -> None:
    torch.set_num_threads(int(threads))
    t = time.time()
    target, epochs = square(float(ra), float(dec), float(size)), {}
    for name in (old, new):
        paths = sorted(Path(folder).glob(f"{name}_*_nrcblong_cal.fits"))
        paths = [p for p in paths if torchfits.read_header(str(p), 0)["FILTER"] == band]
        epochs[name] = [opened(p, nircam_blur(table), band) for p in paths]
    count = {k: len(v) for k, v in epochs.items()}
    print(count, "exposures opened", round(time.time() - t), "s", flush=True)

    # the telescope had another roll: the first sky needs the blur of both epochs to be compared with both
    rough = infer(gather([*epochs[new], empty(epochs[old][0])], target), Learned())
    shifts = {}
    for k, v in epochs.items():
        epochs[k], shifts[k] = calibrate(v, rough, pointing_error=0.3)
        for way in ("dx_arcsec", "dy_arcsec"):
            print(k, way, shifts[k][way].numpy().round(4))
    everything = epochs[old] + epochs[new]
    sky, share = infer(gather(everything, target), Learned()), None
    print("one sky", round(time.time() - t), "s", flush=True)
    if "as-they-come" not in how:
        everything, share = whiten(everything, sky)
        print("shared", share.diagonal().numpy().round(3), round(time.time() - t), "s")
        everything = [steady(e, sky) for e in everything]
    everything = [without_hits(e, sky) for e in everything]
    epochs = {old: everything[: count[old]], new: everything[count[old] :]}
    sky = infer(gather(everything, target, sky=sky), Learned())
    records = {k: gather(v, target, sky=sky) for k, v in epochs.items()}
    change = records[new].change(records[old], sky)
    noise = scatter(change, sky, band)
    print("change", round(time.time() - t), "s; scatter", round(noise, 3), flush=True)

    rows = changes(change, band, noise)
    for r in rows[:12]:
        print(r)
    print(len(rows), f"changes above {SURE:g} sigma", round(time.time() - t), "s")
    table_ = {
        k: {c: v[c].tolist() for c in ("dx_arcsec", "dy_arcsec", "gain")}
        for k, v in shifts.items()
    }
    about = {"band": band, "scatter": round(noise, 3), "calibration": table_}
    if share is not None:
        about["shared"] = [round(float(s), 3) for s in share.diagonal()]
    write(out, "changes", rows, about)
    torch.save(
        {"records": records, "sky": sky, "change": change}, Path(out).with_suffix(".pt")
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
