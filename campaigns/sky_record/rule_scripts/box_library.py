"""The One Sky box with one line of torchsky: the seven training exposures per filter of protocol v1, and the learned prior.
usage: box_library.py OUTDIR THREADS   writes the predictions of the held-out exposures as box_predict.py does, for box_score.py"""

import json, os, sys, time
from common import *
import numpy as np
from box_predict import HELD, SIG, adjust, bx
from torchsky.experimental import record as rec
from torchsky.experimental.learned import Learned
from torchsky.map import Target

EDGE = 40  # cells around the box whose exposures count too


class Placed:
    """The pointing of an exposure that is aligned already: a place on the target for every pixel, straight lines between."""

    def __init__(self, x, y, plane):
        self.at, self.plane = torch.stack([x, y]).double(), plane

    def pixel_to_world(self, x, y):
        rows, columns = self.at.shape[1:]
        i, j = (
            y.floor().clamp(0, rows - 2).long(),
            x.floor().clamp(0, columns - 2).long(),
        )
        v, u, p = y - i, x - j, self.at
        top = p[:, i, j] * (1 - u) + p[:, i, j + 1] * u
        low = p[:, i + 1, j] * (1 - u) + p[:, i + 1, j + 1] * u
        return self.plane.pixel_to_world(*(top * (1 - v) + low * v))


def exposure(b, k, target):
    e = torch.load(DATA + f"smacs/clean_b_{b}_{k}.pt", mmap=True)
    x, y = e["X"] - bx[0], e["Y"] - bx[2]
    h, w = target.shape
    near = (x > -EDGE) & (x < w + EDGE) & (y > -EDGE) & (y < h + EDGE)
    rows, columns = (torch.nonzero(near.any(a))[[0, -1], 0].tolist() for a in (1, 0))
    cut = slice(rows[0], rows[1] + 1), slice(columns[0], columns[1] + 1)
    K = torch.load(DATA + f"smacs/K_b_{b}.pt")
    where = Placed(x[cut], y[cut], target.wcs)
    d, vb, ok = (e[n][cut].clone() for n in ("d", "vb", "ok"))
    return rec.Exposure(
        d, vb, where, rec.Response(K[None]), b, mask=ok, photon=e["kap"]
    )


if __name__ == "__main__":
    out, threads = sys.argv[1], int(sys.argv[2])
    torch.set_num_threads(threads)
    os.makedirs(out, exist_ok=True)
    pitch, size = H / 3600, (bx[3] - bx[2], bx[1] - bx[0])
    target = Target(
        {
            "NAXIS": 2, "NAXIS1": size[1], "NAXIS2": size[0], "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
            "CRPIX1": (size[1] + 1) / 2, "CRPIX2": (size[0] + 1) / 2, "CRVAL1": 110.8, "CRVAL2": -73.45,
            "CD1_1": -pitch, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": pitch,
        }
    )  # fmt: skip
    some = [
        exposure(b, k, target) for b in HELD for k in range(1, 10) if k not in HELD[b]
    ]
    print(len(some), "exposures", flush=True)
    t, sky = [time.time()], None
    for _ in range(2):
        sky = rec.infer(rec.gather(some, target, sky=sky), Learned())
        t.append(time.time())
        print("sky of the box", round(t[-1] - t[-2], 1), "s", flush=True)
    for b in HELD:
        image = sky.image(b)[0] / SIG[b]
        for k in HELD[b]:
            r, m, sl, par = adjust(image, b, k)
            full = np.full((2048, 2048), np.nan, np.float32)
            full[sl] = m
            np.savez_compressed(
                f"{out}/{r}.npz", model=full, model_valid=np.isfinite(full)
            )
            print(b, k, "gain-1, shift mas per half", par, flush=True)
    print(
        json.dumps(
            {"threads": threads, "seconds": [round(b - a, 1) for a, b in zip(t, t[1:])]}
        )
    )
