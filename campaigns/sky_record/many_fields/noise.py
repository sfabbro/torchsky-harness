"""The noise of the prepared fields once more, about the learned sky.

``prepare.py`` measures the noise of every exposure about a sky that follows the same exposures closely, and so takes up a
part of it: a quarter of the variance where a place has three exposures of Euclid's infrared camera, and up to a tenth
where it has eight of JWST. The learned sky takes up a thirtieth at most. So this finds one factor for the variance of
every filter of a field, and writes it beside the field, where ``batches.read_field`` looks for it.

usage: noise.py FIELDS_DIR RULE.pt SURE.pt SCRATCH_DIR [--names a,b] [--member 0 --of 14]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from networks import level, load, load_sure
from score import SHARP, open_field, square
from torchsky.experimental.learned import Learned
from torchsky.experimental.record import gather, infer
from train import some

CELLS = 1000  # side of the square in the middle of a field that is looked at
MOST = 5  # filters that make one sky


def noise_of(
    path: Path, prior: Learned, scratch: Path, device: str
) -> dict[str, float]:
    """The variance of every filter of a field over the one that was prepared."""
    about, field = open_field(path, scratch, device)
    cell = min(f.fwhm for f in field.values()) / SHARP
    target = square(about, cell, min(CELLS * cell, about["size"]), (0.0, 0.0))
    out, names = {}, list(field)
    for k in range(0, len(names), MOST):
        part = {b: field[b].exposures for b in names[k : k + MOST]}
        sky = infer(gather([e for es in part.values() for e in es], target), prior)
        out |= {str(b): level(es, sky) for b, es in part.items()}
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("fields", "rule", "sure", "scratch"):
        p.add_argument(name, type=Path)
    p.add_argument("--names", default="", help="these fields, not all of the training")
    p.add_argument("--member", type=int, default=0, help="which share of the fields")
    p.add_argument("--of", type=int, default=1, help="number of shares")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    a.scratch.mkdir(parents=True, exist_ok=True)
    prior = Learned(rule=load(a.rule, a.device), sure=load_sure(a.sure, a.device))
    chosen = list(filter(None, a.names.split(",")))
    for name in chosen or some(a.fields, set())[a.member :: a.of]:
        path = (a.fields / f"{name}.pt").resolve()
        out, start = path.with_suffix(".noise"), time.time()
        if out.exists():
            continue
        found = noise_of(path, prior, a.scratch, a.device)
        out.write_text(json.dumps(found))
        told = " ".join(f"{b} {v:.2f}" for b, v in found.items())
        print(name, told, round(time.time() - start), "s", flush=True)


if __name__ == "__main__":
    main()
