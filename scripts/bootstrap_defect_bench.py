#!/usr/bin/env python3
"""Install the public finders of cosmic rays and trails that ``bench_defects`` asks.

They get a virtual environment of their own, on top of the one that runs this script, so that
neither ``pixi.lock`` nor the installed torchsky changes. No version is fixed: packages from
PyPI have the oldest one that was tried, and the other tools are checkouts of the newest commit
of the repositories in ``campaigns/defects/peers.json``. Every answer says which versions gave
it. Rubin's kernel Hough transform is compiled. All of it goes into one folder outside this
repository, ``TORCHSKY_DEFECT_PEERS``. Several of the tools are under the GPL: they are run
for a comparison, and nothing of them goes into torchsky.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import sysconfig
import venv
from collections.abc import Iterable
from pathlib import Path

from benchmarks import _defect_data as data
from benchmarks import _defect_tools as tools
from scripts.install_subject import RECORD_NAME

PACKAGES = (
    "acstools>=3.8.2",
    "astroscrappy>=1.3.0",
    "ccdproc>=2.5.1",
    "cosmic-conn>=0.6.1",
    "deepCR>=0.3.1",
    "lacosmic>=1.4.0",
    "MaxiMask>=1.4.1",
    "sep>=1.4.1",
    "tensorflow>=2.22.1",
    "tf-keras>=2.22.0",
    "weightmask>=0.4.1",
    # What the checkouts import.
    "docopt",
    "h5py",
    "matplotlib",
    "opencv-python-headless",
    "pandas",
    "photutils",
    "pybind11",
    "scikit-image",
    "scikit-learn",
    "sgp4",
    "skyfield",
    "tensorboardX",
)


def _call(*command: str | Path, folder: Path | None = None) -> str:
    done = subprocess.run(
        list(map(str, command)), cwd=folder, text=True, capture_output=True, check=False
    )
    if done.returncode:
        raise RuntimeError(f"{' '.join(map(str, command[:4]))}: {done.stderr[-800:]}")
    return done.stdout.strip()


def build_on(python: Path, folders: Iterable[str | Path]) -> None:
    """Let an environment see the packages in other folders, and what their ``.pth`` files
    name, such as an editable installation of this repository."""
    inside = "import sysconfig; print(sysconfig.get_path('purelib'))"
    lines = [f"import site; site.addsitedir({str(place)!r})\n" for place in folders]
    (Path(_call(python, "-c", inside)) / "beneath.pth").write_text("".join(lines))


def environment(folder: Path) -> Path:
    """The Python of the environment that holds the packages."""
    python = folder / "venv" / "bin" / "python"
    if not python.exists():
        venv.create(folder / "venv", system_site_packages=True, with_pip=True)
        if sys.prefix != sys.base_prefix:
            # Then the environment that runs this is virtual itself, and not the system's.
            ours = {sysconfig.get_path(kind) for kind in ("purelib", "platlib")}
            build_on(python, sorted(ours))
        # What is known of the installed torchsky stays readable from there.
        (folder / "venv" / RECORD_NAME).symlink_to(Path(sys.prefix) / RECORD_NAME)
    _call(python, "-m", "pip", "install", "-q", *PACKAGES)
    return python


def checkout(name: str, peer: dict, folder: Path) -> Path:
    """The newest source of a tool."""
    place = folder / name
    if not (place / ".git").exists():
        place.mkdir(parents=True, exist_ok=True)
        _call("git", "init", "-q", folder=place)
    _call("git", "fetch", "-q", "--depth", "1", peer["url"], "HEAD", folder=place)
    _call("git", "checkout", "-q", "--detach", "FETCH_HEAD", folder=place)
    for file in peer.get("files", []):
        path = data.fetch(file["url"], place / file["name"])
        if hashlib.md5(path.read_bytes()).hexdigest() != file["md5"]:
            raise ValueError(f"{path} is not the file that was asked for")
    return place


def build_kht(place: Path, python: Path) -> None:
    """Rubin's kernel Hough transform with a binding that needs no other Rubin package."""
    suffix = "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"
    module = place / "build" / f"pykht{_call(python, '-c', suffix)}"
    module.parent.mkdir(exist_ok=True)
    command = [os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-shared", "-fPIC"]
    if sys.platform == "darwin":
        command += ["-undefined", "dynamic_lookup"]
    include = place / "cpp" / "include"
    command += [f"-I{include}", f"-I{include / 'kht'}"]
    command += _call(python, "-m", "pybind11", "--includes").split()
    sources = sorted((place / "cpp" / "source").glob("*.cpp"))
    _call(*command, *sources, data.CAMPAIGN / "kht_binding.cc", "-o", module)


def main() -> int:
    folder = tools.peer_folder()
    folder.mkdir(parents=True, exist_ok=True)
    python = environment(folder)
    for name, peer in tools.peers().items():
        place = checkout(name, peer, folder)
        if name == "kht":
            build_kht(place, python)
        print(f"{name}: {tools.commit_of(place)}")
    print(f"run the comparison with {python} -m benchmarks.bench_defects")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
