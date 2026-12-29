from __future__ import annotations

import numpy as np
import pytest
import torch

from benchmarks import _ramp_data as data
from benchmarks import _ramp_tools as tools
from benchmarks import bench_ramps as bench

NOISE, READ = 9.0, 10.7


def _reads(groups: int, reads: int, skipped: int) -> tuple[tuple[float, ...], ...]:
    each = reads + skipped
    return tuple(
        tuple(READ * (g * each + k + 1) for k in range(reads)) for g in range(groups)
    )


def _ramp(
    hits: int = 0, integrations: int = 3, side: int = 128
) -> tuple[data.Ramp, torch.Tensor]:
    """A steady sky read eight times, and which steps hold a hit."""
    make = torch.Generator().manual_seed(3)
    reads = _reads(8, 1, 0)
    light = torch.full((integrations, 8, side, side), 0.8 * READ)
    fallen = torch.poisson(light, generator=make)
    struck = torch.zeros(integrations, 8, side, side, dtype=torch.bool)
    place = torch.randint(0, 8 * side * side * integrations, (hits,), generator=make)
    struck.view(-1)[place] = True
    struck[:, 0] = False
    fallen += 900.0 * struck
    groups = fallen.cumsum(1)
    groups = groups + NOISE * torch.randn(groups.shape, generator=make)
    ramp = data.Ramp(
        name="simulated",
        groups=groups,
        usable=torch.ones_like(struck),
        read_noise=torch.full((side, side), NOISE),
        reads=reads,
        lines="x",
        amplifiers=[(0, side)],
        gain=1.0,
        entry={},
    )
    return ramp, struck[:, 1:]


@pytest.mark.parametrize(("reads", "skipped"), [(1, 0), (4, 1)])
def test_covariance_is_that_of_simulated_groups(reads, skipped):
    times = _reads(5, reads, skipped)
    seconds, read, light, read_off, light_off = (
        t[:, 0].numpy() for t in bench.covariance(times)
    )
    every = np.array(times).ravel()
    make = np.random.default_rng(0)
    fallen = make.poisson(
        2.0 * np.diff(every, prepend=0.0)[:, None], (len(every), 200_000)
    )
    values = fallen.cumsum(0) + NOISE * make.normal(size=fallen.shape)
    groups = values.reshape(5, reads, -1).mean(1)
    found = np.cov(np.diff(groups, axis=0) / seconds[:, None])
    expected = np.diag(read * NOISE**2 + light * 2.0)
    beside = read_off * NOISE**2 + light_off * 2.0
    expected += np.diag(beside, 1) + np.diag(beside, -1)
    assert np.abs(found - expected).max() < 0.02 * expected.max()


def test_fit_is_that_of_dense_algebra():
    terms = bench.covariance(_reads(6, 2, 1))
    make = torch.Generator().manual_seed(1)
    d = torch.randn(5, 40, generator=make) * 3 + 5
    use = torch.rand(5, 40, generator=make) > 0.3
    use[:, 0] = False
    noise2, level = torch.full((40,), 81.0), torch.full((40,), 5.0)
    rate, variance = bench.fit(d, use, noise2, level, terms)
    assert variance[0] == torch.inf
    _, read, light, read_off, light_off = (t[:, 0].double() for t in terms)
    whole = torch.diag(read * 81 + light * 5)
    beside = read_off * 81 + light_off * 5
    whole = whole + torch.diag(beside, 1) + torch.diag(beside, -1)
    for p in range(1, 40):
        k = use[:, p]
        if k.any():
            weight = torch.linalg.inv(whole[k][:, k])
            assert float(1 / weight.sum()) == pytest.approx(
                float(variance[p]), rel=1e-4
            )
            best = (weight @ d[k, p].double()).sum() / weight.sum()
            assert float(best) == pytest.approx(float(rate[p]), rel=1e-3)


def test_a_method_is_judged_by_the_other_integrations():
    ramp, struck = _ramp(hits=300)
    answers = {
        "nothing": ramp.steps,
        "truth": ramp.steps & ~struck,
    }
    out = bench.judge(ramp, answers)["tools"]
    at = bench.LEVELS.index(5)
    pixels = int(struck.any(1).sum())
    assert out["nothing"]["above"]["sky"][at] > 0.9 * pixels
    assert out["nothing"]["variance"] == pytest.approx(1.0, abs=1e-3)
    assert out["truth"]["above"]["sky"][at] <= 1
    assert out["truth"]["below"]["sky"][at] <= 1
    assert out["truth"]["variance"] > 1.0
    assert out["truth"]["without_rate"] == 0
    # Who throws every hit pixel away has no rate there. Nobody is judged on such pixels.
    answers["timid"] = ramp.steps & ~struck.any(1, keepdim=True)
    out = bench.judge(ramp, answers)["tools"]
    assert out["timid"]["without_rate"] == pixels
    assert out["nothing"]["above"]["sky"][at] == 0


def test_torchsky_is_asked_as_all_others(tmp_path):
    ramps = pytest.importorskip("torchsky.experimental.ramps")
    assert ramps.find_jumps
    ramp, struck = _ramp(hits=300)
    keep, seconds = bench.ask("torchsky", ramp, tmp_path)
    assert keep.shape == struck.shape
    assert float((~keep)[struck].float().mean()) > 0.95
    assert float((~keep)[~struck].float().mean()) < 0.01
    # the second time the answer comes from its file
    again, before = bench.ask("torchsky", ramp, tmp_path)
    assert torch.equal(keep, again)
    assert seconds == before
    assert tools.versions("torchsky")["torchsky"]


def test_every_exposure_can_be_judged():
    listed = data.manifest()
    assert len(listed) == 16
    for name, entry in listed.items():
        assert entry["integrations"] >= 3, name
        assert entry["groups"] >= 4, name
        assert entry["rows"][1] - entry["rows"][0] == 512, name
        assert {"mask", "linear", "satura", "gain", "readno"} <= set(
            entry["references"]
        )
