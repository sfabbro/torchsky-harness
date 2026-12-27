"""Compare torchsky's defect finder with public finders of cosmic rays and of trails.

    pixi run defects-bench-bootstrap
    pixi run defects-bench rays --json-out benchmark_results/defects_rays.json
    pixi run defects-bench trails --json-out benchmark_results/defects_trails.json

Every tool gets the same public frames and is judged on the same labels, see
``docs/defect-benchmarks.md``. What a tool did on a frame is kept in one small file, so that
a run can go on where it stopped, and several processes can share it (``--part 0/4``). Times
only mean something if nothing else runs on the machine: take them with one process.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import signal
import statistics
import sys
import time
import traceback
from collections.abc import Callable
from functools import cache
from pathlib import Path

import numpy as np

from benchmarks import _defect_data as data
from benchmarks import _defect_scores as scores
from benchmarks._defect_tools import RAYS, THREADS, TRAILS, peer_folder
from torchsky_harness.subject import identify_subject, sha256

SETS = {
    "rays": (
        "megacam",
        "omegacam",
        "lco",
        "darks-fors2-thin",
        "darks-fors2-thick",
        "darks-vimos",
        "darks-wfi",
        "acs",
        "uvis",
    ),
    "trails": (
        "trails-known",
        "trails-random",
        "trails-omegacam",
        "trails-omegacam-2",
        "trails-meerlicht",
        "trails-orbits",
        "trails-acs",
        "trails-uvis",
    ),
}
TOOLS = {"rays": RAYS, "trails": TRAILS}


def camera(name: str) -> str:
    """The group in which a frame is scored. The telescopes of Las Cumbres have different
    detectors, so each size is a group of its own."""
    which, key = name.split("/")
    return f"{which}-{key[3:6]}" if which == "lco" else which


@contextlib.contextmanager
def _at_most(seconds: int):
    """Stop what runs here with a ``TimeoutError`` when its time is over."""

    def stop(*_):
        raise TimeoutError

    before = signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)


@cache
def _warm(run: Callable, limit: int) -> str | None:
    """Call a tool once on made-up noise, so that the time to load it is not counted. What
    goes wrong is returned."""
    noise = np.random.default_rng(0).normal(1000, 20, (1056, 1056)).astype(np.float32)
    frame = data.Frame("noise/noise", noise, 1.5, 5.0, 60000.0, ((0, 1056),))
    try:
        with _at_most(limit):
            run(frame)
    except Exception as error:
        return repr(error)[:400]
    return None


def answer(task: str, tool: str, frame: data.Frame, limit: int) -> dict:
    """What one tool does on one frame. If it needs more seconds than ``limit``, it has
    found nothing."""
    chosen = TOOLS[task][tool]
    _warm(chosen.run, limit)
    late = False
    start = time.perf_counter()
    try:
        with _at_most(limit):
            given = chosen.run(frame)
    except TimeoutError:
        late, nothing = True, np.zeros(frame.image.shape, bool)
        given = nothing if task == "rays" else (nothing, [])
    seconds = time.perf_counter() - start
    if task == "rays":
        chance = chosen.rank(frame) if chosen.rank and not late else np.asarray(given)
        counts = scores.pixel_counts(scores.pack(chance), frame.label, frame.star)
    else:
        mask, lines = given
        lines = lines and [[float(v) for v in line] for line in lines]
        counts = scores.trail_counts(mask, lines, frame.trails, frame.unsure)
    versions = chosen.versions()
    return {"seconds": seconds, "late": late, "versions": versions, **counts}


def run(
    task: str,
    tools: list[str],
    names: list[str],
    frames: Path,
    out: Path,
    limit: int = 900,
) -> None:
    """Ask the tools for the frames that have no answer yet. A tool that fails on a frame
    leaves its error behind, and is asked again in the next run. So is every tool if the
    frame cannot be had."""
    for name in names:
        paths = {
            tool: _path(out, tool, name)
            for tool in tools
            if "error" in _kept(out, tool, name)
        }
        if not paths:
            continue
        frame: data.Frame | Exception
        try:
            data.stage(name.split("/")[0], frames, keep=[name])
            frame = data.load(name, frames)
        except Exception as error:
            frame = error
        for tool, path in paths.items():
            try:
                if isinstance(frame, Exception):
                    raise frame
                result = answer(task, tool, frame, limit)
            except Exception as error:
                traceback.print_exc()
                result = {"error": repr(error)[:400]}
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            part.write_text(json.dumps(result))
            part.replace(path)
            print(
                f"{name:42s} {tool:14s} {result.get('seconds', 0):7.1f} s", flush=True
            )


def check(task: str, tools: list[str], limit: int = 900) -> dict[str, str]:
    """The tools that cannot answer here, and why. It takes a minute, a campaign hours."""
    chosen = {tool: TOOLS[task][tool] for tool in tools}
    said = {
        tool: one.missing() or _warm(one.run, limit) for tool, one in chosen.items()
    }
    return {tool: why for tool, why in said.items() if why}


def _path(out: Path, tool: str, name: str) -> Path:
    return out / tool / f"{name.replace('/', '_')}.json"


def _kept(out: Path, tool: str, name: str) -> dict:
    path = _path(out, tool, name)
    return json.loads(path.read_text()) if path.exists() else {"error": "no answer"}


def report(task: str, tools: list[str], names: list[str], out: Path) -> dict:
    """The scores of every tool for every camera, and what is missing."""
    rows, missing = [], []
    for tool in tools:
        found = {}
        for name in names:
            result = _kept(out, tool, name)
            if "error" in result:
                missing.append({"tool": tool, "frame": name, "reason": result["error"]})
            else:
                found.setdefault(camera(name), {})[name] = result
        for group, results in found.items():
            total = scores.pixel_scores if task == "rays" else scores.trail_scores
            row = {
                "tool": tool,
                "camera": group,
                "seconds": statistics.median(r["seconds"] for r in results.values()),
                "late": sum(r["late"] for r in results.values()),
                "versions": next(iter(results.values()))["versions"],
                **total(list(results.values())),
            }
            if task == "trails":
                ranked = TOOLS[task][tool].strict and all(
                    "strengths" in result for result in results.values()
                )
                row["trails_found_strict"] = (
                    scores.found_when_strict(list(results.values())) if ranked else None
                )
                # To look at: a line without a label can be a trail that nobody has seen.
                row["unmatched"] = {
                    name: result["unmatched"]
                    for name, result in results.items()
                    if result["unmatched"]
                }
            rows.append(row)
    return {"scores": rows, "missing": missing}


COLUMNS = {
    "rays": {
        "found": "found",
        "pure": "pure",
        "pure_at_95_found": "pure at 95% found",
        "found_at_95_pure": "found at 95% pure",
        "star_pixels_flagged": "star pixels",
        "false_groups_per_million_pixels": "false hits per million pixels",
        "late": "too slow",
        "seconds": "seconds",
    },
    "trails": {
        "trails_found": "found",
        "trails": "of",
        "unmatched_lines": "lines without a label",
        "frames_with_unmatched_lines": "on frames",
        "trails_found_strict": "found with one such line on ten frames",
        "masked_off_trails": "masked off the trails",
        "late": "too slow",
        "seconds": "seconds",
    },
}


def table(task: str, rows: list[dict]) -> str:
    """The scores as Markdown, one table for each camera."""
    columns, lines = COLUMNS[task], []
    for group in dict.fromkeys(row["camera"] for row in rows):
        lines += [
            "",
            f"### {group}",
            "",
            "| tool | " + " | ".join(columns.values()) + " |",
        ]
        lines.append("| --- |" + " ---: |" * len(columns))
        for row in (row for row in rows if row["camera"] == group):
            cells = [_cell(name, row[name]) for name in columns]
            lines.append(f"| {row['tool']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _cell(name: str, value) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return str(value)
    if name == "seconds" or name.startswith("false"):
        return f"{value:.1f}" if value >= 1 or name == "seconds" else f"{value:.2f}"
    return f"{100 * value:.2f}%"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("task", choices=list(SETS))
    parser.add_argument("--sets", help="names of sets, all of the task if not given")
    parser.add_argument("--tools", help="names of tools, all of the task if not given")
    parser.add_argument(
        "--like", default="", help="only frames whose name holds one of these"
    )
    parser.add_argument("--part", default="0/1", help="k/n: every n-th frame from k on")
    parser.add_argument("--frames", type=Path, default=data.default_folder())
    parser.add_argument("--out", type=Path, help="where the answers are kept")
    parser.add_argument(
        "--limit", type=int, default=900, help="seconds for one tool on one frame"
    )
    parser.add_argument(
        "--check", action="store_true", help="only see whether each tool answers at all"
    )
    parser.add_argument(
        "--stage-only", action="store_true", help="fetch the frames, ask nobody"
    )
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)

    tools = args.tools.split(",") if args.tools else list(TOOLS[args.task])
    if unknown := set(tools) - set(TOOLS[args.task]):
        parser.error(f"unknown tools: {sorted(unknown)}")
    sets = args.sets.split(",") if args.sets else SETS[args.task]
    names = [
        name
        for which in sets
        for name in data.names(which)
        if any(part in name for part in args.like.split(","))
    ]
    if args.check:
        silent = check(args.task, tools, args.limit)
        said = [f"{tool}: {why}" for tool, why in silent.items()]
        print("\n".join(said) or "all tools answer")
        return int(bool(silent))
    if args.stage_only:
        for which in sets:
            data.stage(which, args.frames, keep=names)
        return 0
    out = args.out or Path("benchmark_results") / f"defects_{args.task}"
    absent = {tool: why for tool in tools if (why := TOOLS[args.task][tool].missing())}
    if not args.score_only:
        part, parts = map(int, args.part.split("/"))
        present = [tool for tool in tools if tool not in absent]
        chosen = names[part::parts]
        run(args.task, present, chosen, args.frames, out, args.limit)

    result = report(args.task, tools, names, out)
    print(table(args.task, result["scores"]))
    unanswered = {row["tool"] for row in result["missing"]}
    failed = sorted(t for t in unanswered if TOOLS[args.task][t].required)
    for tool in sorted(unanswered):
        rows = [row for row in result["missing"] if row["tool"] == tool]
        print(f"{tool}: {len(rows)} frames without an answer, {rows[0]['reason']}")
    if args.json_out:
        subject = identify_subject() if "torchsky" in tools else None
        result |= {
            "schema": "torchsky-harness.defects.v1",
            "task": args.task,
            "subject": subject,
            "absent": absent,
            "threads": THREADS,
            "machine": platform.processor() or platform.machine(),
            "frames_sha256": sha256(data.CAMPAIGN / "frames.json"),
            "trails_sha256": sha256(data.CAMPAIGN / "trails.csv"),
            "complete": not failed,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=1) + "\n")
    if failed:
        print(f"incomplete: {', '.join(failed)} are required")
    return int(bool(failed))


def go_on_with_the_tools(arguments: list[str]) -> None:
    """Continue in the environment of the public tools, if the bootstrap has made one."""
    python = peer_folder() / "venv" / "bin" / "python"
    if python.exists() and Path(sys.prefix).resolve() != python.parents[1].resolve():
        module = ["-m", "benchmarks.bench_defects"]
        os.execv(python, [str(python), *module, *arguments])


if __name__ == "__main__":
    go_on_with_the_tools(sys.argv[1:])
    raise SystemExit(main())
