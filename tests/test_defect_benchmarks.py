from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
import time
import venv
import zipfile
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from benchmarks import _defect_data as data
from benchmarks import _defect_scores as scores
from benchmarks import _defect_tools as tools
from benchmarks import bench_defects as bench
from benchmarks._defect_tools import Tool
from scripts import bootstrap_defect_bench as bootstrap


def test_pixels_are_scored_at_every_threshold():
    label = np.zeros((40, 40), np.uint8)
    label[10, 10:14] = 1
    label[10, 14] = 2  # not sure: a flag there is neither right nor wrong
    label[30:] = 3
    star = np.zeros(label.shape, bool)
    star[20:23, 20:23] = True
    chance = np.full(label.shape, 0.01)
    chance[10, 10:13], chance[10, 13], chance[10, 14] = 0.99, 0.3, 0.99
    chance[20, 20], chance[5, 5], chance[35, 35] = 0.8, 0.6, 0.99

    counts = scores.pixel_counts(scores.pack(chance), label, star)
    result = scores.pixel_scores([counts])

    assert (result["hit_pixels"], result["hits"]) == (4, 1)
    assert result["found"] == 0.75
    assert result["pure"] == 0.6
    assert result["star_pixels_flagged"] == 1
    # Two groups touch no hit. The one in the part that is not judged touches it.
    assert result["false_groups_per_million_pixels"] == pytest.approx(2e6 / 1199)
    assert result["pure_at_95_found"] == pytest.approx(4 / 6)
    assert result["found_at_95_pure"] == 0.75
    masked = scores.pixel_scores(
        [scores.pixel_counts(scores.pack(chance > 0.5), label, star)]
    )
    assert masked["found"] == 0.75
    assert masked["pure_at_95_found"] is None


def test_lines_and_masks_are_scored_alike():
    trail = (10.0, 20.0, 590.0, 320.0, 5.0, 30.0)
    y, x = np.mgrid[:400, :600]
    away = np.abs((x - 10) * 300 - (y - 20) * 580) / np.hypot(300, 580)
    mask = away < 4
    unsure = (300.0, 0.0, 300.0, 399.0)

    for lines in (None, [(12.0, 22.0, 588.0, 318.0)], [trail[:4], unsure]):
        counts = scores.trail_counts(mask, lines, [trail], [unsure])
        assert counts["covered"] == [1.0]
        assert counts["unmatched"] == []
        assert counts["pixels_off_trails"] == 0

    elsewhere = (0.0, 390.0, 599.0, 390.0)
    mask[388:392] = True
    for lines in (None, [trail, elsewhere]):
        counts = scores.trail_counts(mask, lines, [trail])
        assert len(counts["unmatched"]) == 1
        result = scores.trail_scores([counts])
        assert (result["trails_found"], result["unmatched_lines"]) == (1, 1)
        assert result["masked_off_trails"] == pytest.approx(
            4 * 600 / mask.size, rel=0.2
        )
    empty = scores.trail_counts(np.zeros_like(mask), [], [trail])
    assert (empty["covered"], empty["unmatched"]) == ([0.0], [])


def test_a_finder_can_be_judged_at_a_higher_threshold():
    trail, mask = (10.0, 20.0, 590.0, 320.0), np.zeros((400, 600), bool)
    halves = [(10.0, 20.0, 300.0, 170.0, 9.0), (300.0, 170.0, 590.0, 320.0, 7.0)]
    third = (10.0, 20.0, 200.0, 118.3, 20.0)
    elsewhere = [
        (0.0, y, 599.0, y, strength) for y, strength in ((390.0, 8.0), (5.0, 6.0))
    ]
    both = scores.trail_counts(mask, [third, *halves, *elsewhere], [trail])
    assert both["strengths"] == [9.0]
    assert sorted(line[4] for line in both["unmatched"]) == [6.0, 8.0]
    weak = scores.trail_counts(mask, [halves[1], third], [trail])
    assert weak["strengths"] == [7.0]
    none = scores.trail_counts(mask, [third], [trail])
    assert none["strengths"] == [None]
    # Ten frames may have one line without a label: the limit is the second strongest.
    assert scores.found_when_strict([both, weak, *[none] * 8]) == 2
    assert scores.found_when_strict([both, weak, none]) == 1
    assert scores.found_when_strict([weak, none]) == 1


def test_every_frame_has_its_labels():
    sets = data.manifest()
    shapes = {"FORS2": (1024, 2048), "VIMOS": (2440, 2048), "WFI": (4098, 2046)}
    for which in bench.SETS["rays"]:
        for name, entry in sets[which]["frames"].items():
            if which == "lco":  # these bring their labels along
                continue
            with np.load(data.CAMPAIGN / "labels" / f"{which}_{name}.npz") as file:
                label = file["label"]
                if which.startswith("darks-"):
                    assert label.shape == shapes[entry["exposure"].split(".")[0]]
                    assert len(sets[which]["flats"][entry["flat"]]) >= 3
                    # Only charge that drowns in the noise leaves a pixel clean.
                    added = label.flat[file["place"]]
                    assert (added[file["charge"] >= 60] > 0).all()
                    assert set(np.unique(label)) == {0, 1, 2, 3}
                elif which in ("acs", "uvis"):
                    assert label.shape == data.HUBBLE_WINDOW
                else:
                    assert label.shape in ((4612, 2048), (4100, 2048))
                assert set(np.unique(label)) <= {0, 1, 2, 3}
                assert (label == 1).any()
                assert file["star"].shape == (label.shape[0], 256)
    seen = set()
    with (data.CAMPAIGN / "trails.csv").open() as stream:
        for row in csv.DictReader(stream):
            seen.add((row["set"], row["exposure"], int(row["ccd"])))
    for which in bench.SETS["trails"]:
        for name, entry in sets[which]["frames"].items():
            omegacam = which.startswith("trails-omegacam")
            shape, corner = (
                ((4100, 2048), (48, 0)) if omegacam else ((4612, 2048), (32, 0))
            )
            if omegacam and entry["extension"] in (*range(9, 17), *range(25, 33)):
                corner = (48, 100)
            if which == "trails-meerlicht":
                shape, corner = data.MEERLICHT_SHAPE, (entry["column"], entry["row"])
            if which in ("trails-acs", "trails-uvis"):
                shape, corner = (2048 + 3 * (which == "trails-uvis"), 4096), (0, 0)
            found = data._labels(f"{which}/{name}", shape, corner)
            seen.discard((which, entry["exposure"], entry["extension"]))
            lines = found["trails"] + found["unsure"]
            if which == "trails-meerlicht":  # its labels are those of the whole image
                assert any(scores.inside(line, shape) for line in lines), name
            else:
                for line in lines:
                    assert scores.inside(line, shape), (which, name, line)
            # On this one the labelled trail only cuts a corner.
            corner_cut = name == "20220626_165956"
            some = found["trails"] or corner_cut
            empty = "trails-known", "trails-random", "trails-acs", "trails-uvis"
            assert some or which in empty, (which, name)
    assert not seen  # every labelled trail is on one of the frames


def test_frames_are_fetched_once(monkeypatch, tmp_path):
    asked = []

    def fetch(url, path):
        if not path.exists():
            asked.append(url)
            time.sleep(0.05)
            path.write_bytes(b"a frame")
        return path

    monkeypatch.setattr(data, "fetch", fetch)
    name = data.names("trails-omegacam-2")[0]
    with ThreadPoolExecutor(8) as pool:
        staged = list(
            pool.map(
                lambda _: data.stage("trails-omegacam-2", tmp_path, keep=[name]),
                range(8),
            )
        )

    assert len(asked) == 1
    assert all(paths == staged[0] for paths in staged)


def test_an_exposure_gets_the_hits_of_a_dark_frame(monkeypatch, tmp_path):
    torch, torchfits = pytest.importorskip("torch"), pytest.importorskip("torchfits")
    # A detector of VIMOS: half of its columns are half as sensitive, the bias is 200.
    sensitive = np.ones((64, 2148), np.float32)
    sensitive[:, :800] = 0.5
    sensitive[:, 2098:] = 0
    header = {"ESO DET OUT1 CONAD": 2.0, "ESO DET OUT1 RON": 4.0}
    raw = {"VIMOS.sky": 100}
    raw |= {f"VIMOS.flat{k}": 10_000 + 500 * k for k in range(3)}

    def fetch(url, path):
        if not path.exists():
            level = raw[url.removeprefix(data.ESO)]
            image = torch.from_numpy(200 + level * sensitive)
            torchfits.write(str(path), image, header=header)
        return path

    flats = [name for name in raw if "flat" in name]
    entry = {"exposure": "VIMOS.sky", "extension": 0, "flat": "a"}
    sets = {"darks-vimos": {"flats": {"a": flats}, "frames": {"a_0": entry}}}
    monkeypatch.setattr(data, "manifest", lambda: sets)
    monkeypatch.setattr(data, "fetch", fetch)
    monkeypatch.setattr(data, "CAMPAIGN", tmp_path)
    label = np.zeros((64, 2048), np.uint8)
    label[7, 10], label[7, 1500] = 1, 1
    (tmp_path / "labels").mkdir()
    np.savez(
        tmp_path / "labels" / "darks-vimos_a_0.npz",
        label=label,
        star=np.packbits(label == 2, axis=1),
        place=np.flatnonzero(label).astype(np.uint32),
        charge=np.array([60, 60], np.uint32),
    )

    data.stage("darks-vimos", tmp_path)
    frame = data.load("darks-vimos/a_0", tmp_path)

    # 60 electrons are 30 units, and the flat field makes 60 of them where it halves.
    expected = np.full((64, 2048), 100.0)
    expected[7, 10], expected[7, 1500] = 160, 130
    np.testing.assert_allclose(frame.image, expected, rtol=1e-6)
    assert (frame.gain, frame.read_noise) == (2.0, 4.0)
    assert (frame.label == label).all() and not frame.star.any()


def test_a_window_is_cut_out_of_a_large_image(monkeypatch, tmp_path):
    whole = np.random.default_rng(1).integers(0, 256, (60, 50), np.uint8)
    picture, archive = io.BytesIO(), io.BytesIO()
    Image.fromarray(whole).save(picture, format="PNG")
    with zipfile.ZipFile(archive, "w") as file:
        file.writestr("Processed/ML1_a_red.fits_full.png", picture.getvalue())
    entry = {"exposure": "ML1_a_red", "extension": 0, "row": 7, "column": 5}
    sets = {"trails-meerlicht": {"frames": {"a": entry}}}
    monkeypatch.setattr(data, "manifest", lambda: sets)
    monkeypatch.setattr(data, "MEERLICHT_SHAPE", (40, 20))
    monkeypatch.setattr(data, "_Remote", lambda url: archive)

    (path,) = data.stage("trails-meerlicht", tmp_path)
    before = path.stat().st_mtime_ns
    assert data.stage("trails-meerlicht", tmp_path) == [path]
    assert path.stat().st_mtime_ns == before  # it is there, so nobody is asked again
    frame = data.load("trails-meerlicht/a", tmp_path)

    np.testing.assert_array_equal(frame.image, whole[7:47, 5:25])


def test_a_chip_of_hubble_is_taken_out_of_its_file(monkeypatch, tmp_path):
    torch, torchfits = pytest.importorskip("torch"), pytest.importorskip("torchfits")
    rng = np.random.default_rng(2)
    chips = [torch.from_numpy(rng.normal(9, 1, (24, 64)).astype("f4")) for _ in "ab"]
    noise = {f"READNSE{name}": value for name, value in zip("ABCD", (3, 4, 4, 5))}
    header = torchfits.Header({"INSTRUME": "ACS", **noise})
    flags = torch.zeros((24, 64), dtype=torch.int16)
    parts = [torchfits.TensorHDU(torch.zeros((1, 1), dtype=torch.uint8), header)]
    for chip in chips:
        for name, values in (("SCI", chip), ("ERR", chip.sqrt()), ("DQ", flags)):
            named = torchfits.Header({"EXTNAME": name, "MEANDARK": 9.0})
            parts.append(torchfits.TensorHDU(values, named))
    torchfits.HDUList(parts).write(str(tmp_path / "whole.fits"))
    whole = (tmp_path / "whole.fits").read_bytes()
    asked = []

    def remote(url):
        asked.append(url)
        return io.BytesIO(whole)

    window = {"exposure": "j1", "extension": 4, "row": 8, "column": 32}
    chip = {"exposure": "j1", "extension": 1}
    sets = {"acs": {"frames": {"a": window}}, "trails-acs": {"frames": {"b": chip}}}
    monkeypatch.setattr(data, "manifest", lambda: sets)
    monkeypatch.setattr(data, "HUBBLE_WINDOW", (16, 32))
    monkeypatch.setattr(data, "_Remote", remote)
    monkeypatch.setattr(data, "CAMPAIGN", tmp_path)
    label = np.zeros((16, 32), np.uint8)
    label[3, 4] = 1
    (tmp_path / "labels").mkdir()
    star = np.packbits(label == 2, axis=1)
    np.savez(tmp_path / "labels" / "acs_a.npz", label=label, star=star)
    columns = "set,exposure,ccd,x0,y0,x1,y1,fwhm,snr,kind"
    trail = "trails-acs,j1,1,0,5,63,9,3,20,trail"
    (tmp_path / "trails.csv").write_text(f"{columns}\n{trail}\n")

    for which in sets:
        for _ in range(2):  # the second time everything is there
            data.stage(which, tmp_path)
    cut, full = data.load("acs/a", tmp_path), data.load("trails-acs/b", tmp_path)

    assert asked == [f"{data.MAST}j1_flc.fits"] * 2
    np.testing.assert_array_equal(cut.image, chips[1].numpy()[8:24, 32:])
    np.testing.assert_array_equal(full.image, chips[0].numpy())
    assert cut.amplifiers == ((0, 32),) and (cut.label == label).all()
    assert full.amplifiers == ((0, 32), (32, 64))
    assert full.trails == [(0, 5, 63, 9, 3, 20)]
    # A read noise of 4 electrons, and the noise of 9 electrons of dark current.
    assert (cut.gain, cut.read_noise, cut.full) == (1.0, 5.0, 76000.0)


def test_a_run_goes_on_where_it_stopped(monkeypatch, tmp_path):
    frame = data.Frame("trails-known/a", np.zeros((300, 300)), 1, 1, 1, ((0, 300),))
    frame.trails.append((0.0, 0.0, 299.0, 299.0))
    asked = []

    def finds(frame):
        asked.append(("finds", frame.name))
        return np.eye(len(frame.image), dtype=bool), None

    def fails(frame):
        asked.append(("fails", frame.name))
        raise ValueError("not today")

    def hangs(_):
        while True:
            pass

    tools = {
        "finds": Tool(finds),
        "fails": Tool(fails),
        "hangs": Tool(hangs, required=False),
    }
    monkeypatch.setitem(bench.TOOLS, "trails", tools)
    monkeypatch.setattr(data, "names", lambda which: [f"{which}/a"])
    monkeypatch.setattr(data, "stage", lambda *args, **options: None)
    monkeypatch.setattr(data, "load", lambda *args: frame)
    monkeypatch.setattr(bench, "identify_subject", lambda: None)
    report = tmp_path / "report.json"
    arguments = ["trails", "--sets", "trails-known", "--limit", "1"]
    arguments += ["--out", str(tmp_path), "--json-out", str(report)]

    assert bench.main(arguments) == 1  # a tool that is required has no answer
    assert bench.main(arguments) == 1
    # Each is called once on made-up noise first, so that loading it takes no time later.
    known, noise = "trails-known/a", "noise/noise"
    assert asked[:4] == [
        ("finds", noise),
        ("finds", known),
        ("fails", noise),
        ("fails", known),
    ]
    assert asked[4:] == [("fails", known)]
    result = json.loads(report.read_text())
    assert not result["complete"]
    assert [row["reason"] for row in result["missing"]] == ["ValueError('not today')"]
    rows = {row["tool"]: row for row in result["scores"]}
    assert (rows["finds"]["trails_found"], rows["finds"]["late"]) == (1, 0)
    assert (rows["hangs"]["trails_found"], rows["hangs"]["late"]) == (0, 1)


def test_a_frame_that_cannot_be_fetched_stops_no_other(monkeypatch, tmp_path):
    def stage(which, folder, keep):
        if keep == ["trails-known/gone"]:
            raise OSError("the archive is asleep")

    frame = data.Frame("trails-known/here", np.zeros((9, 9)), 1, 1, 1, ((0, 9),))
    tool = Tool(lambda _: (np.zeros((9, 9), bool), None))
    monkeypatch.setitem(bench.TOOLS, "trails", {"tool": tool})
    monkeypatch.setattr(data, "stage", stage)
    monkeypatch.setattr(data, "load", lambda *args: frame)

    names = ["trails-known/gone", "trails-known/here"]
    bench.run("trails", ["tool"], names, tmp_path, tmp_path)

    result = bench.report("trails", ["tool"], names, tmp_path)
    (missing,) = result["missing"]
    assert missing["frame"] == names[0] and "asleep" in missing["reason"]
    assert result["scores"][0]["trails"] == 0


def test_a_tool_that_is_not_there_says_so(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCHSKY_DEFECT_PEERS", str(tmp_path))
    assert "not installed" in Tool(print, ("no-such-distribution",)).missing()
    assert "no checkout of ASTA" in Tool(print, peers=("ASTA",)).missing()
    (tmp_path / "ASTA").mkdir()
    assert Tool(print, ("numpy",), ("ASTA",)).missing() is None


def test_a_checkout_has_the_newest_commit_and_the_answers_name_it(
    monkeypatch, tmp_path
):
    source, call = tmp_path / "source", bootstrap._call
    someone = ("-c", "user.name=someone", "-c", "user.email=nobody@example.org")
    call("git", "init", "-q", source)
    for text in ("first", "second"):
        commit = ("commit", "-q", "--allow-empty", "-m", text)
        call("git", *someone, *commit, folder=source)
        place = bootstrap.checkout("ASTA", {"url": source}, tmp_path / "peers")
        assert tools.commit_of(place) == tools.commit_of(source)

    monkeypatch.setenv("TORCHSKY_DEFECT_PEERS", str(tmp_path / "peers"))
    versions = Tool(print, ("numpy",), ("ASTA",)).versions()
    assert versions == {"numpy": np.__version__, "ASTA": tools.commit_of(source)}


def test_a_tool_that_cannot_answer_is_told_from_the_others(monkeypatch, capsys):
    def broken(frame):
        raise ModuleNotFoundError("No module named 'forgotten'")

    chosen = {
        "good": Tool(lambda frame: (frame.image > np.inf, [])),
        "broken": Tool(broken),
        "absent": Tool(print, ("no-such-distribution",)),
    }
    monkeypatch.setitem(bench.TOOLS, "trails", chosen)

    assert bench.main(["trails", "--check"]) == 1
    said = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in said] == ["broken", "absent"]
    assert "forgotten" in said[0] and "not installed" in said[1]
    assert bench.main(["trails", "--check", "--tools", "good"]) == 0


def test_negative_noise_of_a_low_sky_is_data(monkeypatch):
    seen = {}

    def find_defects(image, detector, mask):
        seen["mask"] = mask

    ours = SimpleNamespace(Detector=lambda *known: known, find_defects=find_defects)
    monkeypatch.setitem(sys.modules, "torchsky.experimental.defects", ours)
    image = np.array([[-3.0, 0.0, 2.0]], np.float32)

    tools._ours(data.Frame("lco/low", image, 1.0, 5.0, 6e4, ((0, 3),)))

    assert seen["mask"].tolist() == [[True, False, True]]


def test_the_tools_see_an_editable_installation(tmp_path):
    """What an environment beneath theirs only names in a ``.pth`` file counts too."""
    code, beneath = tmp_path / "code", tmp_path / "beneath"
    for folder in (code, beneath):
        folder.mkdir()
    (code / "only_here.py").write_text("place = 7\n")
    (beneath / "editable.pth").write_text(
        f"import sys; sys.path.append({str(code)!r})\n"
    )
    venv.create(tmp_path / "tools", with_pip=False)
    python = tmp_path / "tools" / "bin" / "python"

    bootstrap.build_on(python, [beneath])

    said = "import only_here; print(only_here.place)"
    done = subprocess.run([python, "-c", said], capture_output=True, text=True)
    assert done.stdout.strip() == "7", done.stderr
