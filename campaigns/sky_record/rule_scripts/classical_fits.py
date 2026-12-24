"""Long positive fits on the three fields of the first rule: the same regions, exposures and classes as its other scores.
At bright stars and galaxies a fit is finished only after hundreds of steps. The first scores of the classical skies stopped at 40.
usage: classical_fits.py strip|field OUT.json THREADS BAND:n,n ...   For 'field' SKY_FIELD is set."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
where, out, th = sys.argv[1:4]
STRIP = where == "strip"
if STRIP:
    sys.path.insert(0, HERE)
    from score_final import *
    from baseline_fit_lib import coadd, maps
else:
    sys.path.insert(0, HERE + "/fields")
    from score import *

KERNEL = (DATA + "smacs/" if STRIP else ROOT) + "K_b_{}.pt"
STOPS = [10 * 2**k for k in range(int(os.environ.get("DOUBLINGS", 5)) + 1)]  # 10 to 320


def smooth(n):
    """the least length from n on without a prime factor above five"""
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def positive(b, A):
    """accelerated projected gradient steps whose size goes by the weight of each cell; the blurred sky at each stop"""
    D, O = maps([b], A, 2)[0] if STRIP else maps(b, A, 2)
    O = O.clamp(min=0)
    K = torch.load(KERNEL.format(b))
    (n, m), h = D.shape, K.shape[-1] // 2
    size = [smooth(t + 2 * h) for t in (n, m)]
    Kf = torch.fft.rfft2(K, s=size)

    def there(z):
        return torch.fft.irfft2(torch.fft.rfft2(z, s=size) * Kf, s=size)[
            h : h + n, h : h + m
        ]

    def back(z):
        return torch.fft.irfft2(
            torch.fft.rfft2(F.pad(z, (h, h, h, h)), s=size) * Kf.conj(), s=size
        )[:n, :m]

    bound = back(O * there(torch.ones(n, m)))
    bound = bound.clamp(min=1e-2 * float(bound.median()))
    x = z = coadd(b, A, 1.5).clamp(min=0)
    a = 1.0
    for it in range(1, STOPS[-1] + 1):
        new = (z - back(O * there(z) - D) / bound).clamp(min=0)
        c = (1 + math.sqrt(1 + 4 * a * a)) / 2
        if ((z - new) * (new - x)).sum() > 0:  # it went too far: start again from here
            x, z, a = new, new, 1.0
        else:
            x, z, a = new, new + (a - 1) / c * (new - x), c
        if it in STOPS:
            yield it, there(x)


if __name__ == "__main__":
    torch.set_num_threads(int(th))
    H, res, t0 = {}, {}, time.time()
    for cfg in sys.argv[4:]:
        b, counts = cfg.split(":")
        H.setdefault(b, Held(b))
        for n in map(int, counts.split(",")):
            found = {}
            for A in SJ[n] if STRIP else SETS[b][n]:
                for it, Z in positive(b, A):
                    o = H[b].score(Z)
                    found.setdefault(f"positive {it}", []).append(
                        (o if STRIP else o[0])["err2"]
                    )
                    print(
                        b,
                        n,
                        A,
                        it,
                        " ".join(f"{v:9.3g}" for v in found[f"positive {it}"][-1]),
                        round(time.time() - t0),
                        flush=True,
                    )
            res[f"{b} n{n}"] = {k: np.mean(v, 0).tolist() for k, v in found.items()}
            json.dump(res, open(out, "w"), indent=1)
