"""Public finders of cosmic rays and of trails, each behind one call.

A finder of cosmic rays maps a :class:`Frame` to a chance between 0 and 1 for every pixel,
or to a mask. A finder of trails maps it to a mask and to its lines
``(x0, y0, x1, y1, score)``, or to a mask and ``None`` where it gives no lines. Every tool
runs with its own defaults. Where a frame had to be prepared for it, its text says so.

``pixi run defects-bench-bootstrap`` installs them outside this repository, those that are
not on PyPI as checkouts of the repositories in ``campaigns/defects/peers.json``. Every answer
says which versions gave it.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import types
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from benchmarks._defect_data import CAMPAIGN, Frame

# The networks that are written in TensorFlow run on the CPU, like all others here, and with
# the version of Keras that they were saved with.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("MPLBACKEND", "Agg")
THREADS = int(os.environ.get("OMP_NUM_THREADS", "1"))
# The chances at which our finder is asked, so that its curve can be drawn. The first is
# its default, and the one that is timed.
CHANCES = (0.5, 0.002, 0.02, 0.1, 0.3, 0.7, 0.9, 0.98, 0.998)
# Half width, in pixels, of the band that stands for a line of a tool without a mask.
HALF_WIDTH = 10.0


@dataclass(frozen=True)
class Tool:
    """A finder, what it needs, and whether the comparison is complete without it.

    Args:
        run: the call that is timed.
        modules: what must be importable, each the name of its distribution on PyPI.
        peers: checkouts that it needs.
        required: the comparison fails without its answer.
        rank: for a finder of cosmic rays whose ``run`` gives a mask alone, the chance of
            every pixel, which is not timed.
        strict: for a finder of trails, whether the last value of its lines is what its
            threshold cuts, so that it can also be judged at a higher one.
    """

    run: Callable[[Frame], Any]
    modules: tuple[str, ...] = ()
    peers: tuple[str, ...] = ()
    required: bool = True
    rank: Callable[[Frame], np.ndarray] | None = None
    strict: bool = False

    def missing(self) -> str | None:
        """Why it cannot run here, or ``None``."""
        for name in self.modules:
            try:
                metadata.version(name)
            except metadata.PackageNotFoundError:
                return f"{name} is not installed"
        for name in self.peers:
            if not (peer_folder() / name).is_dir():
                return f"no checkout of {name} in {peer_folder()}"
        return None

    def versions(self) -> dict[str, str]:
        """What is installed here, a checkout by its commit."""
        found = {name: metadata.version(name) for name in self.modules}
        return found | {name: commit_of(peer_folder() / name) for name in self.peers}


def peers() -> dict[str, dict]:
    """The tools that are not on PyPI."""
    return json.loads((CAMPAIGN / "peers.json").read_text())


def commit_of(checkout: Path) -> str:
    """Which commit a checkout holds."""
    command = ("git", "-C", str(checkout), "rev-parse", "HEAD")
    return subprocess.run(
        command, text=True, capture_output=True, check=True
    ).stdout.strip()


def peer_folder() -> Path:
    """Where the bootstrap has put them."""
    root = os.environ.get(
        "TORCHSKY_DEFECT_PEERS", "~/.cache/torchsky-harness/defect-peers"
    )
    return Path(root).expanduser()


@contextlib.contextmanager
def _quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


@contextlib.contextmanager
def _searched(*folders: Path):
    """Import from these folders. Their modules have names like ``streak`` or ``network``,
    so they are forgotten again for the sake of the next tool."""
    path, known = list(sys.path), set(sys.modules)
    sys.path[:0] = map(str, folders)
    try:
        yield
    finally:
        sys.path[:] = path
        for name in set(sys.modules) - known:
            file = getattr(sys.modules[name], "__file__", None) or ""
            if file.startswith(tuple(map(str, folders))):
                del sys.modules[name]


@contextlib.contextmanager
def _as_fits(image: np.ndarray, header: dict | None = None):
    """An image as a file with one extension, for tools that read nothing else."""
    import torch
    import torchfits

    with tempfile.TemporaryDirectory(prefix="defects-") as folder:
        path = Path(folder) / "image.fits"
        detector = torchfits.TensorHDU(
            torch.from_numpy(image), torchfits.Header(header or {})
        )
        torchfits.HDUList([torchfits.TensorHDU(), detector]).write(str(path))
        yield path


def _band(shape, lines, half: float = HALF_WIDTH) -> np.ndarray:
    """The pixels within ``half`` of lines that end where they end."""
    mask = np.zeros(shape, bool)
    for x0, y0, x1, y1, *_ in lines:
        length = max(math.hypot(x1 - x0, y1 - y0), 1e-6)
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        t = np.linspace(0, length, int(2 * length) + 1)[:, None]
        away = np.arange(-half, half + 0.5, 0.5)
        x = np.round(x0 + t * ux - away * uy).astype(int)
        y = np.round(y0 + t * uy + away * ux).astype(int)
        ok = (x >= 0) & (x < shape[1]) & (y >= 0) & (y < shape[0])
        mask[y[ok], x[ok]] = True
    return mask


# --- ours -----------------------------------------------------------------------------


def _ours(frame: Frame, **options):
    import torch
    from torchsky.experimental.defects import Detector, find_defects

    torch.set_num_threads(THREADS)
    several = frame.amplifiers if len(frame.amplifiers) > 1 else None
    image = torch.from_numpy(frame.image)
    detector = Detector(frame.gain, frame.full, several)
    # Exactly zero says that there is no data. Negative values are noise round a low sky.
    return find_defects(image, detector, mask=image != 0, **options)


def _torchsky_rays(frame: Frame, chance: float = CHANCES[0]) -> np.ndarray:
    from torchsky.quality import QualityBit

    found = _ours(frame, trails=False, threshold=chance)
    return (found.bits & QualityBit.COSMIC_RAY).numpy() > 0


def _torchsky_rank(frame: Frame) -> np.ndarray:
    """The highest chance at which a pixel is flagged. The rules that follow the network
    look at groups of pixels, so its map alone would not tell."""
    best = np.zeros(frame.image.shape)
    for chance in sorted(CHANCES):
        odds = 1.07 * chance / (1 - chance)  # just above the chance that was asked for
        best[_torchsky_rays(frame, chance)] = odds / (1 + odds)
    return best


def _torchsky_trails(frame: Frame):
    from torchsky.quality import QualityBit

    found = _ours(frame)
    lines = [(*line.start, *line.end, line.snr) for line in found.trails]
    return (found.bits & QualityBit.STREAK).numpy() > 0, lines


# --- cosmic rays ----------------------------------------------------------------------


def _astroscrappy(frame: Frame, **options) -> np.ndarray:
    """L.A.Cosmic (van Dokkum 2001) in the fast version of McCully and others."""
    import astroscrappy

    return astroscrappy.detect_cosmics(
        frame.image,
        gain=frame.gain,
        readnoise=frame.read_noise,
        satlevel=frame.full * frame.gain,
        **options,
    )[0]


def _lacosmic(frame: Frame) -> np.ndarray:
    """L.A.Cosmic by Bradley, with the values of its documentation."""
    from lacosmic import remove_cosmics

    return remove_cosmics(
        frame.image * frame.gain,
        contrast=5.0,
        cr_threshold=4.5,
        neighbor_threshold=0.3,
        effective_gain=1.0,
        readnoise=frame.read_noise,
    )[1]


@cache
def _deepcr_model(name: str):
    from deepCR import deepCR

    # PyTorch 2.16 opens files as old as those of two of the models only if it is told to
    # trust them. They come with the package, like the code that reads them.
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    try:
        return deepCR(mask=name, device="CPU")
    finally:
        del os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"]


def _deepcr(name: str, threshold: float = 0.5) -> Callable[[Frame], np.ndarray]:
    """deepCR (Zhang and Bloom 2020), the model of Hubble's ACS, that of its WFC3 or that of
    DECam. The threshold that its authors advise becomes one half."""

    def run(frame: Frame) -> np.ndarray:
        import torch

        torch.set_num_threads(THREADS)
        image = frame.image if name == "decam" else frame.image * frame.gain
        chance = _deepcr_model(name).clean(
            image, inpaint=False, binary=False, segment=True, patch=1024
        )
        hit, clean = chance * (1 - threshold), (1 - chance) * threshold
        return hit / (hit + clean)

    return run


@cache
def _cosmic_conn_model(name: str):
    from cosmic_conn import init_model

    return init_model(name)


def _cosmic_conn(name: str) -> Callable[[Frame], np.ndarray]:
    """Cosmic-CoNN (Xu and others 2023), the model for images from the ground or that of
    Hubble's ACS."""

    def run(frame: Frame) -> np.ndarray:
        import torch

        torch.set_num_threads(THREADS)
        image = frame.image * (1.0 if name == "ground_imaging" else frame.gain)
        return np.asarray(_cosmic_conn_model(name).detect_cr(image))

    return run


# The classes of MaxiMask, in the order of its answer.
MAXIMASK = "CR HCL DCL HP DP P TRL FR NEB SAT SP OV BBG BG".split()


@cache
def _maximask_model():
    import tensorflow as tf

    package = importlib.import_module("maximask_and_maxitrack.maximask.maximask")
    folder = Path(package.__file__).parent
    rows = (folder / "config" / "classes.priors").read_text().split("\n")
    priors = np.array([float(row.split()[1]) for row in rows if row], np.float32)
    package.tqdm.tqdm = lambda steps, **_: steps
    return package, folder, priors, tf.saved_model.load(str(folder / "model"))


def maximask(image: np.ndarray, *classes: str) -> list[np.ndarray]:
    """The chance of every pixel to be of some of the classes of MaxiMask (Paillassa and
    others 2020), with its own priors."""
    from maximask_and_maxitrack import utils

    package, folder, priors, network = _maximask_model()
    wanted = np.array([name in classes for name in MAXIMASK])
    finder = package.MaxiMask_inference(
        "", str(folder / "model"), wanted, priors, None, False, 8
    )
    answer = np.zeros((*image.shape, len(classes)), np.float32)
    with _quiet():
        normal = utils.image_norm(image.astype(np.float32))[0]
        finder.process_image(normal, answer, network)
    order = [name for name in MAXIMASK if name in classes]
    return [answer[..., order.index(name)] for name in classes]


def _maximask_rays(frame: Frame) -> np.ndarray:
    return maximask(frame.image, "CR")[0]


def _weightmask(frame: Frame, bit: int) -> np.ndarray:
    """One bit of the mask of weightmask, with its defaults and without a flat."""
    import torchfits

    header = {
        "GAIN": frame.gain,
        "RDNOISE": frame.read_noise,
        "SATURATE": frame.full / 0.95,
        "EXPTIME": 100.0,
    }
    with _as_fits(frame.image, header) as path:
        weight, mask = path.with_name("weight.fits"), path.with_name("mask.fits")
        command = [str(Path(sys.executable).with_name("weightmask")), str(path)]
        command += ["-o", str(weight), "--output_mask", str(mask), "--nproc", "1"]
        subprocess.run(command, check=True, capture_output=True)
        bits = torchfits.read(str(mask), hdu=1).numpy().astype(int)
    return (bits & bit) > 0


def _weightmask_rays(frame: Frame) -> np.ndarray:
    return _weightmask(frame, 4)


RAYS = {
    "torchsky": Tool(_torchsky_rays, ("torchsky",), rank=_torchsky_rank),
    "astroscrappy": Tool(_astroscrappy, ("astroscrappy",)),
    "lacosmic": Tool(_lacosmic, ("lacosmic",)),
    "deepcr-acs": Tool(_deepcr("ACS-WFC"), ("deepCR", "torch")),
    # Its authors advise a threshold of 0.1 to 0.2 for this one.
    "deepcr-uvis": Tool(_deepcr("WFC3-UVIS", 0.15), ("deepCR", "torch")),
    "deepcr-decam": Tool(_deepcr("decam"), ("deepCR", "torch")),
    "cosmic-conn": Tool(_cosmic_conn("ground_imaging"), ("cosmic-conn", "torch")),
    "cosmic-conn-acs": Tool(_cosmic_conn("HST_ACS_WFC"), ("cosmic-conn", "torch")),
    "weightmask": Tool(_weightmask_rays, ("weightmask",)),
    # Five minutes for a CCD of 2k x 4k on one core.
    "maximask": Tool(_maximask_rays, ("MaxiMask", "tensorflow"), required=False),
}


# --- trails: networks -----------------------------------------------------------------


def _maximask_trails(frame: Frame):
    return maximask(frame.image, "TRL")[0] > 0.5, None


@cache
def _asta_model():
    import cv2

    # ASTA wants the shape that OpenCV gave to the answer of this function before version 5.
    segments = cv2.HoughLinesP

    def as_before(*args, **options):
        found = segments(*args, **options)
        return None if found is None else np.reshape(found, (-1, 1, 4))

    cv2.HoughLinesP = as_before
    folder = peer_folder() / "ASTA"
    with _searched(folder), _quiet():
        return importlib.import_module("ASTA").ASTA(str(folder / "model-best.h5"))


def _asta_answer(frame: Frame):
    """Mask, table of lines and output of the network of ASTA (Stoppa and others 2024). It
    takes whole patches of 528 pixels, so the image is filled up with its median."""
    from astropy.io import fits

    height, width = frame.image.shape
    whole = tuple(math.ceil(size / 528) * 528 for size in frame.image.shape)
    image = np.full(whole, np.median(frame.image), np.float32)
    image[:height, :width] = frame.image
    with _quiet():
        mask, table, network, _ = _asta_model().process_image(
            image, fits.Header(), save_predicted_mask=True
        )
    mask, network = (np.asarray(map_)[:height, :width] for map_ in (mask, network))
    return mask > 0, table, network


def _asta(frame: Frame):
    """The answer of ASTA as it is."""
    mask, table, _ = _asta_answer(frame)
    lines = [
        (row.StartX, row.StartY, row.EndX, row.EndY, row.SNR)
        for row in table.itertuples()
    ]
    return mask, lines


def _asta_network(frame: Frame):
    """The pixels that the network of ASTA marks, before its search for lines. That search
    drops what has fewer than 3000 pixels, which is little on the images of 10560 pixels
    that it was made for, but much on one CCD."""
    return _asta_answer(frame)[2] > 0.58, None


@cache
def _odle_detector():
    """The network of Rachith and others as their ``detect_streaks.py`` builds it."""
    import torch

    folder = peer_folder() / "odle" / "odle" / "detection"
    with _searched(folder, folder / "postprocess"):
        network = importlib.import_module("network")
        config = importlib.import_module("network.config")
        hough = importlib.import_module("network.models.HT").hough_transform
        vectorizer = importlib.import_module("network.models.line_vectorizer")
        learner = importlib.import_module("network.models.multitask_learner")
        script = importlib.import_module("detect_streaks")
        stitching = importlib.import_module("stitch_streaks")
    config.C.update(config.C.from_yaml(filename=folder / "config" / "astro.yaml"))
    model = config.M
    model.update(config.C.model)
    votes = hough(rows=128, cols=128, theta_res=3, rho_res=1)
    net = network.models.hg(
        depth=model.depth,
        head=learner.MultitaskHead,
        num_stacks=model.num_stacks,
        num_blocks=model.num_blocks,
        num_classes=sum(sum(model.head_size, [])),
        vote_index=torch.from_numpy(votes).float().contiguous(),
    )
    net = vectorizer.LineVectorizer(learner.MultitaskLearner(net))
    weights = peer_folder() / "odle" / "omegacam_detection_model.pth"
    state = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(state["model_state_dict"])
    return net.eval(), script, stitching


@cache
def _odle_classifier():
    """Their second network, with the settings of its ``inference.yaml``."""
    import torch

    folder = peer_folder() / "odle" / "odle" / "classification"
    with _searched(folder / "dataset", folder / "network"):
        streak = importlib.import_module("streak").Streak
        save_picture = importlib.import_module("streak_io").save_png
        net = importlib.import_module("vgg").VGG6(
            num_classes=1, input_size=(144, 144), in_channels=1
        )
    weights = peer_folder() / "odle" / "omegacam_classification_model.pt"
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return net.eval(), streak, save_picture


def _odle_chance(image: np.ndarray, line) -> float:
    """Whether a line is a streak, from the image turned along it: a picture 144 pixels high,
    filled up at its sides, as in their scripts."""
    import torch
    from PIL import Image

    net, streak, save_picture = _odle_classifier()
    found = streak(1, 1, (line[:2], line[2:4]), *[None] * 5)
    turned = found.rotate(image.astype(np.float64), -found.get_position_angle())
    with tempfile.TemporaryDirectory(prefix="defects-") as folder:
        path = f"{folder}/cutout.png"
        save_picture(found.cutout(turned, margin=100).data, path)
        with Image.open(path) as file:
            picture = file.convert("RGBA")
    side = 144
    grey = Image.new("RGB", picture.size, (0, 0, 0))
    grey.paste(picture, mask=picture.split()[3])
    grey = grey.convert("L")
    width = int(grey.width * side / grey.height)
    grey = grey.resize((width, side), Image.Resampling.LANCZOS)
    if width > side:
        grey = grey.resize((side, side), Image.Resampling.LANCZOS)
    values = np.zeros((side, side), np.float32)
    left = (side - grey.width) // 2
    values[:, left : left + grey.width] = np.asarray(grey, np.float32) / 255
    with torch.no_grad():
        return float(net(torch.from_numpy(values)[None, None]).ravel()[0])


def _odle(frame: Frame):
    """The network for OmegaCAM of Rachith and others 2026: crops of 512 pixels, their
    stitching, their classifier."""
    import torch

    torch.set_num_threads(THREADS)
    torch.manual_seed(0)
    np.random.seed(0)
    net, script, stitching = _odle_detector()
    image, size = frame.image, 512
    rows, columns = (
        sorted({*range(0, n - size + 1, size), n - size}) for n in image.shape
    )
    nothing = {
        "junc": torch.zeros(1, 2),
        "jtyp": torch.zeros(1, dtype=torch.uint8),
        "Lpos": torch.zeros(2, 2, dtype=torch.uint8),
        "Lneg": torch.zeros(2, 2, dtype=torch.uint8),
    }
    target = {
        "jmap": torch.zeros(1, 1, 128, 128),
        "joff": torch.zeros(1, 1, 2, 128, 128),
    }
    segments = []
    for top in rows:
        crops = np.stack(
            [image[top : top + size, left : left + size] for left in columns]
        )
        crops = np.repeat(crops[:, None] / np.float32(65535), 3, 1)
        with torch.no_grad():
            answer = net(
                {
                    "image": torch.from_numpy(crops),
                    "meta": [nothing] * len(crops),
                    "target": target,
                    "mode": "testing",
                }
            )["preds"]
        for i, left in enumerate(columns):
            lines, scores = script.remove_edge_artifacts(
                (answer["lines"][i] * 4).numpy(), answer["score"][i].numpy()
            )
            if not lines.size:
                continue
            lines, scores = stitching.deduplicate_lines(lines, scores, margin=1.0)
            lines, scores = stitching.clean_lines_by_endpoint_and_angle(
                lines, scores, dist_threshold=5, angle_threshold=5
            )
            for line, score in zip(lines, scores):
                points = [[x + left, y + top] for y, x in line]
                segments.append({"points": points, "score": score})
    lines = []
    if segments:
        for line in stitching.stitch_lines(segments)[0]:
            ends = tuple(float(v) for v in np.ravel(line))
            if (chance := _odle_chance(image, ends)) > 0.5:
                lines.append((*ends, chance))
    return _band(image.shape, lines), lines


# --- trails: sums along lines ---------------------------------------------------------


def _in_noise(frame: Frame) -> np.ndarray:
    """The image in units of its noise, with the sky of SEP."""
    import sep

    sep.set_extract_pixstack(10**7)
    # a nebula or a galaxy can fall into thousands of parts
    sep.set_sub_object_limit(10**5)
    image = np.ascontiguousarray(np.nan_to_num(frame.image))
    sky = sep.Background(image, bw=128, bh=128)
    return (image - sky.back()) / sky.rms()


def _round_sources(residual: np.ndarray) -> np.ndarray:
    """What SEP finds, without what is drawn out like a trail."""
    import sep

    sources, where = sep.extract(
        np.ascontiguousarray(residual),
        2.0,
        minarea=5,
        segmentation_map=True,
        deblend_cont=1.0,
    )
    drawn_out = sources["a"] >= 3 * np.maximum(sources["b"], 0.5)
    keep = np.r_[False, ~drawn_out | (sources["npix"] < 60)]
    return ndi.binary_dilation(keep[where], iterations=2)


def _full_wells(frame: Frame, residual: np.ndarray) -> np.ndarray:
    """Full wells, what bleeds from them along the columns, and a rim of 15 pixels."""
    full = ~np.isfinite(frame.image) | (frame.image >= frame.full)
    if not full.any():
        return full
    column = np.zeros((3, 3), bool)
    column[:, 1] = True
    full = ndi.binary_propagation(full, column, mask=(residual > 3) | full)
    return ndi.distance_transform_edt(~full) < 15


def _findsat_mrt(frame: Frame, bins: int = 2):
    """The median Radon transform of Stark and others 2022 (acstools), prepared as in its
    wrapper for ACS: full wells left out, the median taken off, bins of 2 pixels."""
    from acstools.findsat_mrt import TrailFinder
    from ccdproc import block_reduce

    image = frame.image.astype(np.float64)
    image[~np.isfinite(image) | (image >= frame.full)] = np.nan
    image -= np.nanmedian(image)
    height, width = (size // bins * bins for size in image.shape)
    binned = block_reduce(image[:height, :width], bins, func=np.nansum)
    mask, lines = np.zeros(image.shape, bool), []
    with _quiet(), tempfile.TemporaryDirectory(prefix="defects-") as folder:
        finder = TrailFinder(
            binned,
            processes=THREADS,
            save_catalog=False,
            save_diagnostic=False,
            save_mrt=False,
            save_mask=False,
            output_dir=folder,
        )
        finder.run_mrt()
        sources = finder.find_mrt_sources()
        if sources is None or not len(sources):
            return mask, lines
        finder.filter_sources()
        finder.make_mask()
    trails = np.asarray(finder.mask) > 0
    mask[:height, :width] = trails.repeat(bins, 0).repeat(bins, 1)
    for source in finder.source_list:
        if source["status"] in finder.mask_include_status:
            ends = np.asarray(source["endpoints"], float).reshape(-1, 2)[:2] * bins
            lines.append((*ends.ravel(), float(source["snr"])))
    return mask, lines


def _satdet(frame: Frame):
    """The older finder of acstools: edges and a probabilistic Hough transform."""
    from acstools import satdet

    np.random.seed(0)
    with _as_fits(frame.image) as path, _quiet():
        found = satdet._detsat_one(str(path), 1)
        lines = [(*first, *last, 1.0) for first, last in found]
        if not lines:
            return np.zeros(frame.image.shape, bool), lines
        try:
            mask = np.asarray(satdet.make_mask(str(path), 1, found)) > 0
        except Exception:  # its own fit of the width can fail
            mask = _band(frame.image.shape, lines)
    return mask, lines


@cache
def _pyradon_finder():
    with _searched(peer_folder() / "pyradon", peer_folder() / "pyradon" / "src"):
        return importlib.import_module("src.finder").Finder


def _pyradon(frame: Frame, bins: int = 2, side: int = 1024):
    """The fast Radon transform of Nir and others 2018. It wants images without stars and in
    units of their noise, so round sources and full wells are set to the sky. Sections of
    1024 bins of 2 pixels, and the threshold of its demonstration on a real image."""
    residual = _in_noise(frame)
    residual[_round_sources(residual) | _full_wells(frame, residual)] = 0
    height, width = (size // bins for size in residual.shape)
    residual = residual[: height * bins, : width * bins]
    binned = residual.reshape(height, bins, width, bins).sum((1, 3)) / bins
    whole = [math.ceil(size / side) * side for size in binned.shape]
    image = np.zeros(whole, np.float32)
    image[:height, :width] = binned
    lines = []
    for top in range(0, whole[0], side):
        for left in range(0, whole[1], side):
            section = image[top : top + side, left : left + side].copy()
            if np.count_nonzero(section) < 0.1 * section.size:
                continue
            finder = _pyradon_finder()(
                verbosity=0, threshold=7.5, use_exclude=False, min_length=64
            )
            with _quiet():
                finder.input(section, psf=1.5, variance=1.0)
            for line in finder.streaks:
                ends = line.x1 + left, line.y1 + top, line.x2 + left, line.y2 + top
                lines.append((*(bins * v for v in ends), float(line.snr)))
    return _band(frame.image.shape, lines, 8.0), lines


@cache
def _rubin_task():
    """``maskStreaks.py`` of Rubin's ``meas_algorithms`` as it is, with small stand-ins for
    the classes of the pipeline that it imports, and with the settings that ``ip_diffim``
    gives it for difference images."""

    class Field:
        def __init__(self, doc="", dtype=None, default=None, **_):
            self.default = default

    class Task:
        pass

    def module(name: str, **members):
        made = types.ModuleType(name)
        made.__dict__.update(members)
        sys.modules.setdefault(name, made)
        return made

    with _searched(peer_folder() / "kht" / "build"):
        hough = importlib.import_module("pykht")

    def find_lines(image, size, *numbers):
        image = np.ascontiguousarray(image, bool)
        found = hough.find_lines(image, int(size), *map(float, numbers))
        kind = [("rho", float), ("theta", float)]
        return np.array(found, kind).view(np.recarray)

    config = module("lsst.pex.config", Config=object, Field=Field, ListField=Field)
    base = module("lsst.pipe.base", Task=Task, Struct=types.SimpleNamespace)
    timer = module("lsst.utils.timer", timeMethod=lambda method: method)
    parts = {
        "kht": module("lsst.kht", find_lines=find_lines),
        "afw": module("lsst.afw", geom=module("lsst.afw.geom", SpanSet=None)),
        "pex": module("lsst.pex", config=config),
        "pipe": module("lsst.pipe", base=base),
        "utils": module("lsst.utils", timer=timer),
    }
    module("lsst", **parts)
    folder = peer_folder() / "meas_algorithms/python/lsst/meas/algorithms"
    with _searched(folder):
        script = importlib.import_module("maskStreaks")
    task = script.MaskStreaksTask()
    task.config = types.SimpleNamespace(
        **{
            name: field.default
            for name, field in vars(script.MaskStreaksConfig).items()
            if isinstance(field, Field)
        }
        | {
            "onlyMaskDetected": False,
            "maxStreakWidth": 100,
            "maxFitIter": 10,
            "nSigmaMask": 2,
            "absMinimumKernelHeight": 2,
        }
    )
    silent = lambda *args, **options: None  # noqa: E731
    task.log = types.SimpleNamespace(info=silent, debug=silent, warning=silent)
    return task


def _rubin(frame: Frame, bins: int = 4, seeing: float = 3.5):
    """Rubin's search of difference images (``_runStreakMasking`` of ``ip_diffim``):
    detections above five sigma in bins of 4 pixels, edges, kernel Hough transform, fit of
    the profile. A single exposure still has its stars, so round sources go first."""
    task = _rubin_task()
    residual = _in_noise(frame)
    residual[_round_sources(residual)] = 0
    full = ~np.isfinite(frame.image) | (frame.image >= frame.full)
    shape = residual.shape
    height, width = (size // bins for size in shape)
    binned = residual[: height * bins, : width * bins]
    binned = binned.reshape(height, bins, width, bins).mean((1, 3))
    binned = ndi.gaussian_filter(binned, seeing / 2.355 / bins)
    binned /= 1.4826 * np.median(np.abs(binned - np.median(binned)))
    detected = np.zeros(shape, bool)
    detected[: height * bins, : width * bins] = (
        (binned > 5).repeat(bins, 0).repeat(bins, 1)
    )
    bad = ndi.binary_dilation(full)
    if (bright := full & detected).any():
        bad |= ndi.distance_transform_edt(~bright) <= 250
    found = task._runKHT(task._cannyFilter(detected) & ~bad)
    if not len(found):
        return np.zeros(shape, bool), []
    plane = types.SimpleNamespace
    image = plane(
        image=plane(array=residual.astype(np.float64)),
        variance=plane(array=np.ones(shape)),
        mask=plane(array=full.astype(np.int32), getPlaneBitMask=lambda names: 1),
    )
    fits, mask = task._fitProfile(
        task._findClusters(found), image, detectionMask=detected
    )
    lines = []
    for line in fits:
        angle = math.radians(line.theta)
        ux, uy = math.cos(angle), math.sin(angle)
        x, y = shape[1] / 2 + line.rho * ux, shape[0] / 2 + line.rho * uy
        far = sum(shape)
        ends = x + far * uy, y - far * ux, x - far * uy, y + far * ux
        lines.append((*ends, float(line.modelMaximum)))
    return mask, lines


# --- trails: shapes -------------------------------------------------------------------


@cache
def _astride_finder():
    with _searched(peer_folder() / "ASTRiDE"):
        return importlib.import_module("astride").Streak


def _astride(frame: Frame):
    """ASTRiDE (Kim 2016): contours at three sigma and their shapes, its defaults with a map
    of the sky."""
    from skimage.draw import polygon2mask

    with _as_fits(frame.image) as path, _quiet():
        finder = _astride_finder()(str(path), remove_bkg="map")
        finder.detect()
    mask, lines = np.zeros(frame.image.shape, bool), []
    for found in finder.streaks:
        x, y = np.asarray(found["x"]), np.asarray(found["y"])
        i = np.argmax(np.hypot(x - x.mean(), y - y.mean()))
        j = np.argmax(np.hypot(x - x[i], y - y[i]))
        length = math.hypot(x[i] - x[j], y[i] - y[j])
        lines.append((x[i], y[i], x[j], y[j], length))
        top, left = int(y.min()), int(x.min())
        size = int(y.max()) - top + 1, int(x.max()) - left + 1
        inside = polygon2mask(size, np.stack((y - top, x - left), 1))
        mask[top : top + size[0], left : left + size[1]] |= inside
    return mask, lines


def _weightmask_trails(frame: Frame):
    return _weightmask(frame, 16), None


TRAILS = {
    "torchsky": Tool(_torchsky_trails, ("torchsky",)),
    "findsat-mrt": Tool(_findsat_mrt, ("acstools", "ccdproc")),
    "satdet": Tool(_satdet, ("acstools",)),
    "rubin-kht": Tool(_rubin, ("sep",), ("kht", "meas_algorithms")),
    "asta": Tool(_asta, ("tensorflow",), ("ASTA",)),
    "asta-network": Tool(_asta_network, ("tensorflow",), ("ASTA",)),
    "astride": Tool(_astride, ("scikit-image",), ("ASTRiDE",)),
    "weightmask": Tool(_weightmask_trails, ("weightmask",)),
    # These take minutes for one CCD of 2k x 4k on one core.
    "odle": Tool(_odle, ("torch", "tensorboardX"), ("odle",), required=False),
    "pyradon": Tool(_pyradon, ("sep",), ("pyradon",), required=False, strict=True),
    "maximask": Tool(_maximask_trails, ("MaxiMask", "tensorflow"), required=False),
}
