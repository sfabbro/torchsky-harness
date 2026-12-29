from __future__ import annotations

import dataclasses
import struct

import numpy as np
import pytest
import torch

from benchmarks import _asdf_rows as asdf_rows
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


def test_a_method_is_judged_by_the_hits_of_the_simulator():
    ramp, struck = _ramp(hits=300, integrations=1)
    hits = torch.zeros_like(ramp.usable)
    hits[:, 1:] = struck
    ramp = dataclasses.replace(ramp, hits=hits)
    answers = {"nothing": ramp.steps, "truth": ramp.steps & ~struck}
    answers["timid"] = ramp.steps & ~struck.any(1, keepdim=True)
    result = bench.judge_by_truth(ramp, answers)
    pixels = int(struck.any(1).sum())
    assert result["struck"] == pixels
    out = result["tools"]
    at = bench.TRUE_LEVELS.index(5)
    assert out["nothing"]["above"]["sky"][at] > 0.9 * pixels
    assert out["nothing"]["variance"] < 1.0  # it kept steps that it should not
    assert out["truth"]["above"]["sky"] == out["truth"]["below"]["sky"] == [0, 0, 0]
    assert out["truth"]["variance"] == pytest.approx(1.0)
    assert out["truth"]["information"] == pytest.approx(1.0)
    assert out["timid"]["without_rate"] == pixels
    assert out["timid"]["variance"] == pytest.approx(1.0)
    lost = pixels / ramp.read_noise.numel()
    assert out["timid"]["information"] == pytest.approx(1.0 - lost)


def test_a_hit_in_an_average_is_in_the_step_before_it():
    ramp, _ = _ramp(integrations=1, side=16)
    hits = torch.zeros_like(ramp.usable)
    hits[0, 3, 4, 4] = True
    ramp = dataclasses.replace(ramp, hits=hits, reads=_reads(8, 2, 0))
    answers = {}
    for name, left_out in (("one", [2]), ("both", [2, 3])):
        answers[name] = ramp.steps.clone()
        answers[name][0, left_out, 4, 4] = False
    out = bench.judge_by_truth(ramp, answers)["tools"]
    assert out["both"]["variance"] == pytest.approx(1.0)
    assert out["one"]["variance"] < 1.0


def test_hubble_shows_the_first_hit_and_its_rule_finds_the_next():
    ramp, struck = _ramp(integrations=1, side=64)
    groups, hits = ramp.groups.clone(), torch.zeros_like(ramp.usable)
    groups[0, 3:, 5, 5] += 900.0
    groups[0, 6:, 5, 5] += 900.0
    groups[0, 6:, 9, 9] += 900.0  # the pipeline has not seen this one
    hits[0, 3:, 5, 5] = True
    ramp = dataclasses.replace(ramp, groups=groups, hits=hits)
    keep = tools.calwf3(ramp)
    assert (~keep[0, :, 5, 5]).nonzero().flatten().tolist() == [2, 5]
    assert keep[0, :, 9, 9].all()
    assert int((~keep).sum()) == 2


@pytest.mark.parametrize("order", ["rows", "turned", "columns"])
def test_rows_of_a_remote_file(order, monkeypatch):
    image = np.arange(2 * 7 * 5, dtype=">u2").reshape(2, 7, 5)
    stored, strides, offset = image, None, 0
    if order == "turned":
        stored, strides, offset = image[:, ::-1, ::-1], [70, -10, -2], 68
    if order == "columns":
        stored, strides = image.transpose(0, 2, 1), [70, 2, 14]
    first = b"\0" * 10
    tree = (
        "#ASDF 1.0.0\n--- !core/asdf-1.1.0\nroman: !<asdf://somewhere/tags/raw-1.0>\n"
        "  data: !core/ndarray-1.1.0\n    source: 1\n    datatype: uint16\n"
        f"    byteorder: big\n    shape: [2, 7, 5]\n    offset: {offset}\n"
    )
    tree += f"    strides: {strides}\n" if strides else ""
    whole = tree.encode() + b"...\n"
    for content in (first, stored.tobytes()):
        sizes = (0, b"\0" * 4, len(content), len(content), len(content))
        whole += b"\xd3BLK" + struct.pack(">HI4sQQQ", 48, *sizes) + b"\0" * 16 + content
    monkeypatch.setattr(asdf_rows, "_part", lambda url, a, b: whole[a:b])
    remote = asdf_rows.RemoteAsdf("somewhere")
    rows = remote.rows(remote.tree["roman"]["data"], 2, 6)
    assert np.array_equal(rows, image[:, 2:6])


def test_every_exposure_can_be_judged():
    listed = data.manifest(("jwst",))
    assert len(listed) == 16
    for name, entry in listed.items():
        assert entry["integrations"] >= 3, name
        assert entry["groups"] >= 4, name
        assert entry["rows"][1] - entry["rows"][0] == 512, name
        assert {"mask", "linear", "satura", "gain", "readno"} <= set(
            entry["references"]
        )
    listed = data.manifest(("hubble",))
    assert len(listed) == 27
    for name, entry in listed.items():
        assert len(set(entry["exposures"])) == 3, name
        assert entry["reads"] >= 6, name
    assert len({e for entry in listed.values() for e in entry["exposures"]}) == 81
    listed = data.manifest(("roman",))
    assert len(listed) == 16
    for name, entry in listed.items():
        reads = [n for group in entry["read_pattern"] for n in group]
        assert reads == sorted(set(reads)), name
        assert set(entry["references"]) == {
            "gain",
            "readnoise",
            "saturation",
            "linearity",
        }
    assert set(tools.FOR) == set(data.TELESCOPES)
    assert {tool for some in tools.FOR.values() for tool in some} == set(tools.TOOLS)


def test_table_has_means_without_the_exposures_set_apart():
    tool = dict(
        above={"sky": [0, 5, 0, 0, 0], "bright": [0] * 5},
        below={"sky": [0] * 5, "bright": [0] * 5},
        pixels={"sky": 10**6, "bright": 0},
        variance=1.0,
        without_rate=0,
        seconds=2.0,
    )
    one = dict(shape=[1, 2, 10, 10], levels=list(bench.LEVELS), telescope="hubble")
    results = {
        "a": one | dict(asked="first", apart="", tools={"torchsky": tool}),
        "b": one | dict(asked="second", apart="", tools={"torchsky": tool}),
        "c": one | dict(asked="second", apart="it moved", tools={"torchsky": tool}),
    }
    text = bench.table(results)
    assert text.count("\n") == 5
    assert "| mean of 2 | torchsky | 5 | 0 | 0 | 0 | 0 | 1.000 | 2.0 |" in text
