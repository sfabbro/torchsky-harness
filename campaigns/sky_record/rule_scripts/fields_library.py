"""The three fields of the first rule with one line of torchsky, and the line once more about its result: the same regions, exposures and classes as
their other scores. None of the three is among the fields that the weights learned from.
usage: fields_library.py strip|field OUT.json THREADS CONFIG...   with CONFIG = F277W=4,F444W=4:F277W   For 'field' SKY_FIELD is set."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
where, out, th = sys.argv[1:4]
STRIP = where == "strip"
if STRIP:
    sys.path.insert(0, HERE)
    from score_final import *
else:
    sys.path.insert(0, HERE + "/fields")
    from score import *
from torchsky.experimental.learned import Learned
from torchsky.experimental.record import Exposure, Response, gather, infer
from torchsky.map import Target

FOLDER = DATA + "smacs/" if STRIP else ROOT
CELL, EDGE = 0.032, 40  # arcsec; cells around the region whose pixels count too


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


def exposure(b, k):
    e = torch.load(f"{FOLDER}clean_b_{b}_{k}.pt", mmap=True)
    x, y = e["X"] - bx[0], e["Y"] - bx[2]
    h, w = target.shape
    near = (x > -EDGE) & (x < w + EDGE) & (y > -EDGE) & (y < h + EDGE)
    rows, columns = (torch.nonzero(near.any(a))[[0, -1], 0].tolist() for a in (1, 0))
    cut = slice(rows[0], rows[1] + 1), slice(columns[0], columns[1] + 1)
    d, vb, ok = (e[n][cut].clone() for n in ("d", "vb", "ok"))
    blur = Response(torch.load(f"{FOLDER}K_b_{b}.pt")[None])
    return Exposure(
        d, vb, Placed(x[cut], y[cut], target.wcs), blur, b, mask=ok, photon=e["kap"]
    )


if __name__ == "__main__":
    torch.set_num_threads(int(th))
    shape, pitch = (bx[3] - bx[2], bx[1] - bx[0]), CELL / 3600
    target = Target(
        {
            "NAXIS": 2, "NAXIS1": shape[1], "NAXIS2": shape[0], "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
            "CRPIX1": (shape[1] + 1) / 2, "CRPIX2": (shape[0] + 1) / 2, "CRVAL1": 0.0, "CRVAL2": 0.0,
            "CD1_1": -pitch, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": pitch,
        }
    )  # fmt: skip
    H, res, t0 = {}, {}, time.time()
    for cfg in sys.argv[4:]:
        counts, targets = cfg.split(":")
        cnt = {k: int(v) for k, v in (q.split("=") for q in counts.split(","))}
        sets = {b: SJ[n] if STRIP else SETS[b][n] for b, n in cnt.items()}
        found = {}
        for i in range(max(map(len, sets.values()))):
            some = [exposure(b, k) for b in cnt for k in sets[b][i % len(sets[b])]]
            sky = None
            for name in ("first pass", "second pass"):
                sky = infer(gather(some, target, sky=sky), Learned())
                for b in targets.split(","):
                    H.setdefault(b, Held(b))
                    mean, variance = sky.image(b)
                    o = H[b].score(mean / SIG[b])
                    err2 = (o if STRIP else o[0])["err2"]
                    found.setdefault(f"{counts} {b} {name}", []).append(err2)
                    print(
                        counts,
                        b,
                        i,
                        name,
                        " ".join(f"{v:9.3g}" for v in err2),
                        round(time.time() - t0),
                        flush=True,
                    )
        res |= {k: np.mean(v, 0).tolist() for k, v in found.items()}
        json.dump(res, open(out, "w"), indent=1)
