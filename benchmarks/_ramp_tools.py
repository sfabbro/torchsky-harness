"""Methods that find jumps in ramps, all asked in the same way.

Each gets a :class:`benchmarks._ramp_data.Ramp` and returns ``(K, N - 1, H, W)``, the steps
between groups that it would use for the rate.

Three public ones come from ``stcal``, which the pipelines of JWST and Roman share. On JWST the
two of them that its pipeline has run with the settings that it takes for the instrument from CRDS
(``pars-jumpstep`` of NIRCam 0003, NIRISS 0083 to 0097 and MIRI 0005), and its snowballs, showers
and neighbours are on. Hubble's pipeline has its own method. It has run already when the files are
made.
"""

from __future__ import annotations

import importlib.metadata as metadata

import numpy as np
import torch

from benchmarks._ramp_data import Ramp

FLAGS = {
    "GOOD": 0,
    "DO_NOT_USE": 1,
    "SATURATED": 2,
    "JUMP_DET": 4,
    "NO_GAIN_VALUE": 8,
    "REFERENCE_PIXEL": 16,
}
SHOWERS = ("F560W", "F770W", "F1000W", "F1130W", "F1280W", "F1500W")


def torchsky(ramp: Ramp) -> torch.Tensor:
    from torchsky.experimental.ramps import Readout, find_jumps

    found = find_jumps(
        ramp.groups,
        Readout(ramp.reads),
        ramp.read_noise,
        mask=ramp.usable,
        amplifiers=ramp.amplifiers,
        rows=ramp.lines,
    )
    return found.good


def nothing(ramp: Ramp) -> torch.Tensor:
    """All steps, to see what the hits do."""
    return ramp.steps


def _settings(ramp: Ramp) -> dict:
    """What the pipeline takes from CRDS, with times in groups and light in electrons."""
    group, gain, detector = (
        ramp.entry["group_time"],
        ramp.gain,
        ramp.entry["detector"],
    )
    out = dict(
        minimum_groups=3,
        minimum_sigclip_groups=100,
        only_use_ints=True,
        flag_4_neighbors=True,
        rejection_thresh=4.0,
        three_grp_thresh=6.0,
        four_grp_thresh=5.0,
        max_jump_to_flag_neighbors=1000,
        min_jump_to_flag_neighbors=30,
        max_extended_radius=200,
        after_jump_flag_dn1=0.0,
        after_jump_flag_n1=0,
        after_jump_flag_dn2=0.0,
        after_jump_flag_n2=0,
    )
    if detector.startswith("MIR"):
        return out | dict(
            expand_large_events=False,
            extend_inner_radius=1,
            extend_min_area=50,
            extend_outer_radius=2.6,
            extend_snr_threshold=3.0,
            extend_ellipse_expand_ratio=1.1,
            find_showers=ramp.entry["filter"] in SHOWERS,
            grps_masked_after_shower=int(30 // group),
            max_shower_amplitude=4.0 * gain,
            after_jump_flag_dn1=500 * gain,
            after_jump_flag_n1=int(15 // group),
            after_jump_flag_dn2=1000 * gain,
            after_jump_flag_n2=int(3000 // group),
        )
    out |= dict(expand_large_events=True, sat_required_snowball=True, min_jump_area=5)
    if detector == "NIS":
        return out | dict(
            rejection_thresh=4.0 if ramp.entry["pupil"] == "F200W" else 8.0,
            max_jump_to_flag_neighbors=200,
            min_jump_to_flag_neighbors=10,
            min_jump_area=15,
            min_sat_area=5,
            expand_factor=1.75,
            min_sat_radius_extend=5.0,
            sat_expand=0,
            edge_size=20,
            max_extended_radius=100,
            after_jump_flag_dn1=1000 * gain,
            after_jump_flag_n1=int(90 // group),
        )
    return out | dict(
        min_sat_area=1,
        expand_factor=2.0,
        min_sat_radius_extend=2.5,
        sat_expand=2,
        edge_size=25,
    )


def _jump_data(ramp: Ramp):
    from stcal.jump.jump_class import JumpData

    shape = tuple(ramp.groups.shape[-2:])
    noise = (ramp.read_noise.numpy() * 2**0.5).astype(np.float32)
    data = JumpData(gain2d=np.ones(shape, np.float32), rnoise2d=noise, dqflags=FLAGS)
    data.nframes = ramp.entry["reads"]
    data.dt_group = np.ones(1)
    data.n_reads_groupdiff = np.ones(1) * 2 * data.nframes
    data.max_cores = "none"
    data.min_diffs_single_pass = 10
    data.mask_persist_grps_next_int = True
    data.persist_grps_flagged = 25
    flags = np.where(ramp.usable.numpy(), 0, FLAGS["SATURATED"]).astype(np.uint8)
    data.init_arrays_from_arrays(
        ramp.groups.numpy().copy(), flags, np.zeros(shape, np.uint32)
    )
    data.dqflags = FLAGS
    for key, value in _settings(ramp).items():
        setattr(data, key, value)
    return data


def _clean(flags: np.ndarray) -> np.ndarray:
    """Steps that neither follow a jump nor touch a full well."""
    bad = FLAGS["JUMP_DET"] | FLAGS["SATURATED"] | FLAGS["DO_NOT_USE"]
    return ((flags[:, 1:] & bad) == 0) & ((flags[:, :-1] & FLAGS["SATURATED"]) == 0)


def stcal_twopoint(ramp: Ramp) -> torch.Tensor:
    """The jump step of the pipeline: each step against the median of all."""
    from stcal.jump.jump import detect_jumps_data

    flags = detect_jumps_data(_jump_data(ramp))[0]
    return torch.from_numpy(_clean(flags)) & ramp.steps


def stcal_likelihood(ramp: Ramp) -> torch.Tensor:
    """The jumps of the pipeline's likelihood fit (Brandt 2024), on JWST with its snowballs.

    Its thresholds are the same for JWST and for Roman, where it is the method of the pipeline.
    """
    from stcal.jump.jump import flag_large_events
    from stcal.ramp_fitting.likely_algo_classes import Covar
    from stcal.ramp_fitting.likely_fit import mask_jumps

    covariance = Covar([list(reads) for reads in ramp.reads])
    noise = ramp.read_noise.numpy().astype(np.float64)
    usable, out = ramp.steps.numpy(), np.zeros(ramp.steps.shape, bool)
    one = np.ones(noise.shape[1])
    for k, groups in enumerate(ramp.groups.numpy().astype(np.float64)):
        step = np.diff(groups, axis=0) / covariance.delta_t[:, None, None]
        for y in range(noise.shape[0]):
            use = usable[k][:, y]
            keep, _ = mask_jumps(
                np.where(use, step[:, y], 0.0),
                covariance,
                noise[y],
                one,
                diffs2use=use.astype(np.uint8),
            )
            out[k][:, y] = keep > 0
    data = _jump_data(ramp) if ramp.telescope == "jwst" else None
    if data is not None and data.expand_large_events:
        flags = np.where(ramp.usable.numpy(), 0, FLAGS["SATURATED"]).astype(np.uint8)
        flags[:, 1:][usable & ~out] |= FLAGS["JUMP_DET"]
        flags, _ = flag_large_events(flags, FLAGS["JUMP_DET"], FLAGS["SATURATED"], data)
        out &= _clean(flags)
    return torch.from_numpy(out & usable)


def stcal_cas22(ramp: Ramp) -> torch.Tensor:
    """The jumps of the fit that Roman's pipeline had before (Casertano et al. 2022)."""
    from stcal.ramp_fitting.ols_cas22_fit import fit_ramps_casertano

    out = []
    for groups, usable in zip(ramp.groups.numpy(), ramp.usable.numpy()):
        flags = np.where(usable, 0, FLAGS["SATURATED"]).astype(np.int32)
        fit = fit_ramps_casertano(
            groups.copy(),
            flags,
            ramp.read_noise.numpy(),
            ramp.entry["frame_time"],
            ramp.entry["read_pattern"],
            use_jump=True,
        )
        out.append(torch.from_numpy(np.asarray(fit.dq) == 0))
    fine = torch.stack(out)
    return fine[:, 1:] & fine[:, :-1] & ramp.steps


def _pieces(groups, times, usable, cut) -> torch.Tensor:
    """For each step the slope of a straight line through the reads between two cuts."""
    piece = torch.cat([torch.zeros_like(cut[:1]), cut]).long().cumsum(0)
    t, w = times[:, None].expand_as(groups), usable.float()

    def total(x):
        out = torch.zeros(int(piece.max()) + 1, groups.shape[1])
        return out.scatter_add_(0, piece, x * w)

    n, x, y = total(torch.ones_like(t)), total(t), total(groups)
    slope = (n * total(t * groups) - x * y) / (n * total(t * t) - x * x).clamp_min(1e-6)
    return torch.where(n > 1, slope, 0.0).gather(0, piece[1:])


def calwf3(ramp: Ramp) -> torch.Tensor:
    """The hits that Hubble's pipeline has found (``CRCORR``), as far as its files say them.

    They show the first hit of a pixel only, since all later reads carry the same flag. Later
    ones follow here from the rule that the handbook gives: the step that is furthest above the
    line through its piece of the ramp, if by more than four standard deviations, cuts the piece
    in two, until there is none.
    https://hst-docs.stsci.edu/wfc3dhb/chapter-3-wfc3-data-calibration/3-3-ir-data-calibration-steps
    """
    assert ramp.hits is not None
    times = torch.tensor([reads[0] for reads in ramp.reads])
    seconds = times.diff()[:, None]
    out = ramp.steps.clone()
    for k, (groups, usable) in enumerate(zip(ramp.groups, ramp.usable)):
        y, ok, flag = (x.flatten(1) for x in (groups, usable, ramp.hits[k]))
        hit = flag[1:] & ~flag[:-1]
        later = hit.long().cumsum(0) > 0
        d, use = y.diff(dim=0), ok[1:] & ok[:-1]
        for _ in range(12):
            light = _pieces(y, times, ok, hit) * seconds
            noise = (2 * ramp.read_noise.flatten() ** 2 + light.clamp_min(0)).sqrt()
            z = torch.where(use & later & ~hit, (d - light) / noise, -torch.inf)
            top, at = z.max(0)
            new = (top > 4.0).nonzero()[:, 0]
            if not len(new):
                break
            hit[at[new], new] = True
        out[k] &= ~hit.view_as(out[k])
    return out


TOOLS = {
    "nothing": nothing,
    "torchsky": torchsky,
    "stcal-twopoint": stcal_twopoint,
    "stcal-likelihood": stcal_likelihood,
    "stcal-cas22": stcal_cas22,
    "calwf3": calwf3,
}
# The two-point method takes all steps for equally long, and the fits of Roman's pipeline need the
# numbers of its reads.
FOR = {
    "jwst": ("nothing", "torchsky", "stcal-twopoint", "stcal-likelihood"),
    "hubble": ("nothing", "torchsky", "calwf3", "stcal-likelihood"),
    "roman": ("nothing", "torchsky", "stcal-likelihood", "stcal-cas22"),
}


def versions(tool: str) -> dict[str, str]:
    """What gave the answer."""
    if tool == "calwf3":
        return {"torch": metadata.version("torch")}  # the files say which calwf3 it was
    package = "torchsky" if tool in ("torchsky", "nothing") else "stcal"
    return {package: metadata.version(package), "torch": metadata.version("torch")}
