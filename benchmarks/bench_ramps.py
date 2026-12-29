"""Compare torchsky's search for jumps in ramps with those of the pipelines of JWST, Hubble and Roman.

    pixi run ramps-bench --json-out benchmark_results/ramps.json

Every exposure of JWST and Hubble has three integrations or more of the same sky. The rate that a
method gives one integration is judged by the others. The exposures of Roman are simulated, and
their files say where the hits are. See ``docs/ramp-benchmarks.md``. Every answer is kept in a file,
so that a run can go on where it stopped, and ``--part 0/2`` and ``--part 1/2`` share the work.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from benchmarks import _ramp_data as data
from benchmarks._ramp_tools import FOR, TOOLS, versions
from torchsky_harness.subject import identify_subject, sha256

# How far off a rate is, in standard deviations.
LEVELS = (4, 5, 7, 10, 20)
TRUE_LEVELS = (1, 3, 5)  # from the rate without the hits, which has the same noise
CHUNK = 1 << 16


def covariance(reads) -> tuple[torch.Tensor, ...]:
    """Of the steps per second: times, and what read noise and light add on and off the diagonal.

    Exact for groups that are averages of reads (Brandt 2024, https://arxiv.org/abs/2404.01326).
    """
    steps = len(reads) - 1
    every = [t for group in reads for t in group]
    at = np.array(every)
    average = np.zeros((len(reads), len(every)))
    place = 0
    for g, group in enumerate(reads):
        average[g, place : place + len(group)] = 1 / len(group)
        place += len(group)
    step = average[1:] - average[:-1]
    seconds = step @ at
    step = step / seconds[:, None]
    read = step @ step.T
    light = step @ np.minimum(at[:, None], at[None]) @ step.T
    terms = [seconds, np.diag(read), np.diag(light)]
    terms += [np.diag(read, 1), np.diag(light, 1)]
    assert steps < 3 or np.allclose(np.diag(light, 2), 0)
    return tuple(torch.tensor(t, dtype=torch.float32)[:, None] for t in terms)


def fit(d, use, noise2, level, terms) -> tuple[torch.Tensor, torch.Tensor]:
    """``(P,)`` best steady rate of ``(n, P)`` steps and its variance, infinite if there is none."""
    _, read, light, read_off, light_off = terms
    rates, variances = [], []
    for a in range(0, d.shape[1], CHUNK):
        part = slice(a, a + CHUNK)
        w, r, b = use[:, part].float(), noise2[part], level[part]
        c = (read * r + light * b) * torch.where(use[:, part], 1.0, 1e12)
        e = (read_off * r + light_off * b) * w[:-1] * w[1:]
        pivot, one, value = c[0], w[0], d[0, part] * w[0]
        total, scaled = one * one / pivot, one * value / pivot
        for i in range(1, len(d)):
            g = e[i - 1] / pivot
            pivot = c[i] - e[i - 1] * g
            one, value = w[i] - g * one, d[i, part] * w[i] - g * value
            total = total + one * one / pivot
            scaled = scaled + one * value / pivot
        there = use[:, part].any(0)
        rates.append(torch.where(there, scaled / total.clamp_min(1e-30), 0.0))
        variances.append(torch.where(there, 1 / total.clamp_min(1e-30), torch.inf))
    return torch.cat(rates), torch.cat(variances)


def median(x: torch.Tensor, use: torch.Tensor, dim: int) -> torch.Tensor:
    x = torch.where(use, x, torch.nan)
    return torch.nan_to_num(x.nanmedian(dim).values, nan=0.0)


def lines(x: torch.Tensor, use: torch.Tensor, ramp: data.Ramp) -> torch.Tensor:
    """The level of each line of each amplifier in ``(n, H, W)`` images."""
    out = torch.zeros_like(x)
    for a, b in ramp.amplifiers:
        if ramp.lines == "x":
            out[..., a:b] = median(x[..., a:b], use[..., a:b], -1)[..., None]
        else:
            out[:, a:b] = median(x[:, a:b], use[:, a:b], 1)[:, None]
    return out


def judge(ramp: data.Ramp, answers: dict[str, torch.Tensor]) -> dict:
    """What each method's rates are worth, integration by integration."""
    terms = covariance(ramp.reads)
    count, _, height, width = ramp.groups.shape
    noise2 = ramp.read_noise.flatten() ** 2
    steps, usable = [], ramp.steps
    for k in range(count):
        # the readout adds to whole lines, by another amount in each step
        d = torch.diff(ramp.groups[k], dim=0) / terms[0][..., None]
        for _ in range(2):
            level = lines(d - median(d, usable[k], 0), usable[k], ramp)
            d = d - (level - level.mean(0))
        steps.append(d.flatten(1))
    # no method is judged by its own choice, but by steps that all of them keep
    agreed = torch.stack(list(answers.values())).all(0).flatten(2)

    def mean(level: torch.Tensor, without: int | None = None):
        total = torch.zeros_like(noise2)
        weight = total.clone()
        for k in range(count):
            if k != without:
                rate, variance = fit(steps[k], agreed[k], noise2, level, terms)
                weight += 1 / variance
                total += rate / variance
        rate = torch.where(weight > 0, total / weight.clamp_min(1e-30), 0.0)
        return rate, 1 / weight.clamp_min(1e-30)

    light = torch.full_like(noise2, float(steps[0].median())).clamp_min(0)
    for _ in range(2):
        light = mean(light)[0].clamp_min(0)
    best = fit(steps[0], torch.ones_like(agreed[0]), noise2, light, terms)[1]
    electrons = light * terms[0].sum()
    bright = electrons > 3 * electrons.median() + 5 * noise2.median().sqrt()

    # A pixel that is as far off in the same step of two integrations has no steady rate. That
    # is the detector and no hit, and says nothing about a method.
    above = torch.zeros_like(steps[0], dtype=torch.int8)
    below = above.clone()
    for k in range(count):
        sigma = (terms[1] * noise2 + terms[2] * light).sqrt()
        off = torch.where(usable[k].flatten(1), (steps[k] - light) / sigma, 0.0)
        above += off > 4
        below += off < -4
    unsteady = ((above > 1) | (below > 1)).any(0)

    others = [mean(light, without=k) for k in range(count)]
    fair = []
    for k in range(count):
        some = torch.stack([a[k].flatten(1).any(0) for a in answers.values()]).all(0)
        fair.append(some & ~unsteady & (others[k][1] < 4 * best))
    clean = agreed.any(1).all(0).view(1, height, width)

    out = {}
    for tool, keep in answers.items():
        high = {kind: np.zeros(len(LEVELS), int) for kind in ("sky", "bright")}
        low = {kind: np.zeros(len(LEVELS), int) for kind in high}
        pixels, paid, lost = dict.fromkeys(high, 0), [], 0
        for k in range(count):
            use = keep[k].flatten(1)
            rate, variance = fit(steps[k], use, noise2, light, terms)
            off = (rate - others[k][0]).view(1, height, width)
            off = (off - lines(off, clean, ramp)).flatten()
            off = off / (variance + others[k][1]).sqrt()
            lost += int((~use.any(0) & usable[k].flatten(1).any(0)).sum())
            paid.append((variance / best)[fair[k]])
            for kind, where in (("sky", ~bright), ("bright", bright)):
                z = off[fair[k] & where]
                pixels[kind] += len(z)
                high[kind] += [int((z > level).sum()) for level in LEVELS]
                low[kind] += [int((z < -level).sum()) for level in LEVELS]
        out[tool] = dict(
            pixels=pixels,
            above={kind: v.tolist() for kind, v in high.items()},
            below={kind: v.tolist() for kind, v in low.items()},
            variance=float(torch.cat(paid).mean()),
            without_rate=lost,
            steps_left_out=float(1 - keep.sum() / usable.sum()),
        )
    return dict(
        shape=list(ramp.groups.shape),
        unsteady=int(unsteady.sum()),
        bright=float(bright.float().mean()),
        tools=out,
    )


def judge_by_truth(ramp: data.Ramp, answers: dict[str, torch.Tensor]) -> dict:
    """How far each method's rates are from those that all steps without a hit give.

    Both have the same noise where a method keeps the same steps. So even one standard deviation
    is far off.
    """
    assert ramp.hits is not None
    many = torch.tensor([len(reads) > 1 for reads in ramp.reads])[:, None, None]
    # a hit in the middle of an average is in the step before it and in the one after
    clean = ~ramp.hits[:, 1:] & ~(ramp.hits & many)[:, :-1] & ramp.steps
    terms = covariance(ramp.reads)
    noise2 = ramp.read_noise.flatten() ** 2
    out: dict[str, dict] = {}
    whole = struck = 0
    for k, groups in enumerate(ramp.groups):
        d = (torch.diff(groups, dim=0) / terms[0][..., None]).flatten(1)
        ok, light = clean[k].flatten(1), torch.zeros_like(noise2)
        for _ in range(3):
            light = fit(d, ok, noise2, light, terms)[0].clamp_min(0)
        true, best = fit(d, ok, noise2, light, terms)
        there = ok.any(0)
        whole += int(there.sum())
        struck += int((there & (ramp.steps[k].flatten(1) & ~ok).any(0)).sum())
        for tool, keep in answers.items():
            use = keep[k].flatten(1)
            rate, variance = fit(d, use, noise2, light, terms)
            has = there & use.any(0)
            off = ((rate - true) / best.sqrt())[has]
            zero = dict(above=0, below=0, variance=0.0, information=0.0, lost=0)
            r = out.setdefault(tool, zero)
            r["above"] += np.array([int((off > level).sum()) for level in TRUE_LEVELS])
            r["below"] += np.array([int((off < -level).sum()) for level in TRUE_LEVELS])
            r["variance"] += float((variance / best)[has].double().sum())
            r["information"] += float((best / variance)[there].double().sum())
            r["lost"] += int((there & ~has).sum())
    for r in out.values():
        r["pixels"] = {"sky": whole}
        r["above"], r["below"] = (
            {"sky": r[side].tolist()} for side in ("above", "below")
        )
        r["without_rate"] = r.pop("lost")
        r["variance"] /= whole - r["without_rate"]
        r["information"] /= whole
    return dict(shape=list(ramp.groups.shape), struck=struck, tools=out)


def ask(tool: str, ramp: data.Ramp, folder: Path) -> tuple[torch.Tensor, float]:
    """The steps that a tool keeps, from the file of an earlier run or from the tool."""
    path = folder / tool / f"{ramp.name}.npz"
    if not path.exists():
        start = time.perf_counter()
        keep = TOOLS[tool](ramp)
        seconds = time.perf_counter() - start
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part.npz")
        np.savez_compressed(
            part,
            keep=np.packbits(keep.numpy()),
            seconds=seconds,
            versions=json.dumps(versions(tool)),
        )
        part.replace(path)
    kept = np.load(path)
    shape = ramp.steps.shape
    keep = np.unpackbits(kept["keep"], count=int(np.prod(shape))).reshape(shape)
    return torch.from_numpy(keep.astype(bool)), float(kept["seconds"])


def _cells(results: list[dict], tool: str, levels: tuple[int, ...], kinds) -> list[str]:
    """Rates of a million that are off, and their price. Over several exposures the mean."""
    rows = []
    for result in results:
        r = result["tools"][tool]
        whole = np.prod(result["shape"][-2:]) * result["shape"][0]
        at = [result["levels"].index(level) for level in levels]
        row = [
            1e6 * r[side][kind][i] / max(r["pixels"][kind], 1)
            for kind in kinds
            for side in ("above", "below")
            for i in at
        ]
        rows.append(
            [*row, 1e6 * r["without_rate"] / whole, r["variance"], r["seconds"]]
        )
    *rates, variance, seconds = np.mean(rows, 0)
    return [*(f"{r:.0f}" for r in rates), f"{variance:.3f}", f"{seconds:.1f}"]


def table(results: dict[str, dict]) -> str:
    """For each telescope: how each tool did on each exposure, and the means."""
    out = []
    for telescope in dict.fromkeys(r["telescope"] for r in results.values()):
        some = {k: r for k, r in results.items() if r["telescope"] == telescope}
        if telescope == "roman":
            levels, kinds = TRUE_LEVELS, ("sky",)
            head = [f"{side} {n}" for side in ("above", "below") for n in levels]
        else:
            levels, kinds = (5,), ("sky", "bright")
            head = ["sky above 5", "below 5", "bright above 5", "below 5"]
        head = ["exposure", "tool", *head, "no rate", "variance", "s"]
        lines = [head, ["---", "---", *["---:"] * (len(head) - 2)]]
        rows = {name: [result] for name, result in some.items()}
        fair = [r for r in some.values() if not r["apart"]]
        for asked in ("first", "second"):
            part = [r for r in fair if r["asked"] == asked]
            if len(part) > 1:
                rows[f"mean of {len(part)}, asked {asked}"] = part
        if len(fair) > 1:
            rows[f"mean of {len(fair)}"] = fair
        for name, group in rows.items():
            tools = [t for t in TOOLS if all(t in r["tools"] for r in group)]
            lines += [[name, t, *_cells(group, t, levels, kinds)] for t in tools]
        out.append("\n".join(f"| {' | '.join(line)} |" for line in lines))
    return "\n\n".join(out)


def main(argv: list[str] | None = None) -> int:
    cache = Path.home() / ".cache" / "torchsky-harness" / "ramps"
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--telescopes", default="jwst,hubble,roman")
    parser.add_argument("--exposures", nargs="*", default=None)
    parser.add_argument("--tools", default=None, help="those of the pipelines and ours")
    parser.add_argument("--part", default="0/1")
    parser.add_argument(
        "--frames", type=Path, default=os.environ.get("TORCHSKY_RAMP_FRAMES", cache)
    )
    parser.add_argument(
        "--discard",
        action="store_true",
        help="delete the raw files of an exposure once it is judged",
    )
    parser.add_argument("--out", type=Path, default=Path("benchmark_results/ramps"))
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    part, parts = map(int, args.part.split("/"))
    entries = data.manifest(tuple(args.telescopes.split(",")))
    frames, results, failed, asked = Path(args.frames), {}, [], set()
    for name in (args.exposures or list(entries))[part::parts]:
        entry = data.manifest()[name]
        telescope = entry.get("telescope", "jwst")
        tools = args.tools.split(",") if args.tools else FOR[telescope]
        try:
            files = data.stage(name, frames)
            ramp = data.load(name, frames)
            answers, seconds = {}, {}
            for tool in tools:
                answers[tool], seconds[tool] = ask(tool, ramp, args.out)
            true = telescope == "roman"
            result = (judge_by_truth if true else judge)(ramp, answers)
        except (OSError, ImportError, RuntimeError, ValueError) as error:
            failed.append(name)
            print(f"{name}: {type(error).__name__}: {error}", file=sys.stderr)
            continue
        asked |= set(tools)
        for tool, value in seconds.items():
            result["tools"][tool]["seconds"] = value
        result["levels"] = list(TRUE_LEVELS if true else LEVELS)
        result["telescope"] = telescope
        result["asked"] = entry.get("asked", "in development")
        result["apart"] = entry.get("apart", "")
        result["files"] = {path.name: sha256(path) for path in files}
        results[name] = result
        print(table({name: result}).split("\n", 2)[2], flush=True)
        if args.discard:
            for path in data.raw_files(name, frames):
                path.unlink()
    if args.json_out:
        report = dict(
            subject=identify_subject(),
            machine=platform.machine(),
            versions={tool: versions(tool) for tool in sorted(asked)},
            missing=failed,
            exposures=results,
        )
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=1) + "\n")
    print("\n" + table(results))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
