"""The rule of many_fields/ on the three fields of the first rule, scored as the first rule was: the same regions, exposures, last solve and classes.
None of the three is among the fields that it learned from.
usage: new_rule.py strip|field OUT.json THREADS RULE.pt CONFIG...   with CONFIG = F277W=4,F444W=4:F277W,F444W ; 0 exposures ask for a band from the
others alone. For 'field' SKY_FIELD is set, and the half that no training of the first rule read is scored too."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
where, out, th, ck = sys.argv[1:5]
STRIP = where == "strip"
if STRIP:
    sys.path.insert(0, HERE)
    from score_final import *
else:
    sys.path.insert(0, HERE + "/fields")
    from score import *
import polish as P

sys.path.append(HERE)
import many_sky
from filters import FILTERS
from networks import load

torch.set_num_threads(int(th))
net = load(ck)
CLEAN = (DATA + "smacs/" if STRIP else ROOT) + "clean_b_{}_{}.pt"
KERNEL = (DATA + "smacs/" if STRIP else ROOT) + "K_b_{}.pt"
f = lambda v: " ".join(f"{x:9.3g}" for x in v)
kept = {}


def deposit(b, k):
    """the sums of one exposure on the cells, with the noise of blank sky, and what a unit of light adds to that noise"""
    if (b, k) not in kept:
        e = torch.load(CLEAN.format(b, k), mmap=True)
        X, Y = e["X"], e["Y"]
        q = e["ok"] & (X > bx[0]) & (X < bx[1] - 1) & (Y > bx[2]) & (Y < bx[3] - 1)
        X, Y, d, v = (
            X[q] - bx[0],
            Y[q] - bx[2],
            e["d"][q] / SIG[b],
            e["vb"][q] / SIG[b] ** 2,
        )
        shape = bx[3] - bx[2], bx[1] - bx[0]
        kept[b, k] = (
            torch.stack(P.dep4(X, Y, [d / v, 1 / v], shape)),
            float((e["kap"] / SIG[b] / v).median()),
        )
    return kept[b, k]


def look(use):
    """the rule's sky and variance of every band, in the noise of one exposure"""
    names = sorted(use, key=lambda b: FILTERS[b][0])
    empty = torch.zeros(2, bx[3] - bx[2], bx[1] - bx[0])
    maps = torch.stack(
        [sum((deposit(b, k)[0] for k in use[b] or ()), empty) for b in names]
    )
    one, light = zip(*(deposit(b, (use[b] or (1,))[0]) for b in names))
    S, V = many_sky.look(
        net,
        names,
        maps,
        light,
        [SIG[b] for b in names],
        [torch.load(KERNEL.format(b)) for b in names],
        [float(m[1].sum() / (m[1] > 0).sum()) for m in one],
    )
    return dict(zip(names, S)), dict(zip(names, V))


H, res, t0 = {}, {}, time.time()
for cfg in sys.argv[5:]:
    counts, targets = cfg.split(":")
    cnt = {k: int(v) for k, v in (q.split("=") for q in counts.split(","))}
    sets = {b: (SJ[n] if STRIP else SETS[b][n]) if n else [()] for b, n in cnt.items()}
    reps = max(map(len, sets.values()))
    acc = {}
    for i in range(reps):
        use = {b: sets[b][i % len(sets[b])] for b in cnt}
        S, V = look(use)
        for b in targets.split(","):
            H.setdefault(b, Held(b))
            for kind in ("rule", "solved") if use[b] else ("rule",):
                Z = (
                    S[b]
                    if kind == "rule"
                    else P.polish(S[b], V[b], b, use[b], bx, SIG[b])
                )
                o, cr, ok, cls = H[b].score(Z, ret=True) if STRIP else H[b].score(Z)
                stated = F.avg_pool2d(V[b][None, None], H[b].f)[0, 0]
                o["stated"] = [float(stated[ok & (cls == q)].mean()) for q in range(6)]
                o["signal2"] = [
                    float((H[b].refc[ok & (cls == q)] ** 2).mean()) for q in range(6)
                ]
                acc.setdefault((b, kind), []).append(o)
    for (b, kind), a in acc.items():
        r = {
            k: [float(np.mean([q[k][j] for q in a])) for j in range(6)]
            for k in ("err2", "half", "stated", "signal2")
            if k in a[0]
        }
        res[f"{counts} {b} {kind}"] = r
        print(
            f"{counts:20s} {b} {kind:6s} err2",
            f(r["err2"]),
            "| half " + f(r["half"]) if "half" in r else "",
            "| stated",
            f(r["stated"]),
            round(time.time() - t0),
            flush=True,
        )
    json.dump(res, open(out, "w"), indent=1)
