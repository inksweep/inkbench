"""Score, ensemble, tables and the command line end to end on a synthetic PHerc1447 benchmark (CPU, no download).

Two readers' raw maps are laid out as ``inkbench predict`` writes them; the readers' map conventions come from
inksweep's registry (no weights are loaded).
"""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("inksweep.readers")

import cv2  # noqa: E402
import tifffile  # noqa: E402

from inkbench import cli, ensemble, score, table  # noqa: E402

H, W = 800, 700
ENV = ("INKBENCH_DATA", "INKBENCH_RESULTS", "INKBENCH_PREDS", "INKBENCH_CKPT", "INKSWEEP_CKPT")


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("INKBENCH_ROOT", str(tmp_path))
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    rng = np.random.default_rng(0)
    for w in ("w058", "w060"):
        d = tmp_path / "data" / "PHerc1447" / w
        (d / "labels").mkdir(parents=True)
        (d / "layers").mkdir()
        lab = np.zeros((H, W), np.uint8)
        for y in range(240, 560, 80):
            lab[y:y + 30, 240:460] = 255                    # strokes, inside the >= 200 px edge rule too
        mask = np.zeros((H, W), np.uint8)
        mask[20:780, 20:680] = 255
        cv2.imwrite(str(d / "labels" / "inklabels.png"), lab)
        cv2.imwrite(str(d / "labels" / "mask.png"), mask)
        ct = np.zeros((H, W), np.uint8)
        ct[10:790, 10:690] = 120
        for k in range(3):
            tifffile.imwrite(d / "layers" / f"{k:02d}.tif", ct)
        (d / "segment.json").write_text(json.dumps({"sample": "PHerc1447", "folder": w, "voxel_um": 8.64}))
        for reader, gain in (("readerv3", 0.35), ("v8in", 0.2)):          # AUC about 0.95 and 0.82
            p = np.clip(rng.random((H, W)).astype(np.float32) * 0.5 + gain * (lab > 0), 0, 1)
            dst = tmp_path / "results" / "preds" / "PHerc1447" / w / "ink" / reader / "raw" / "reading" / "d+00.tif"
            dst.parent.mkdir(parents=True)
            tifffile.imwrite(dst, p)
    return tmp_path


def test_score_ensemble_and_tables(root):
    summary = score.score_benchmark("p1447", ["readerv3", "v8in"])
    assert summary["readerv3"]["hf_mask"] > summary["v8in"]["hf_mask"] > 0.5
    s = json.loads((root / "results" / "scores" / "p1447" / "readerv3.json").read_text())
    assert set(s["hf_mask"]["per_segment"]) == {"w058", "w060"}
    assert s["hf_mask"]["blind_orientation"] == {}                 # no blind-side maps were made
    assert set(s["hf_mask_edge200"]["per_segment"]) == {"w058", "w060"}

    rec = ensemble.run(["ens_test=readerv3,v8in"], ["p1447"])
    assert rec["ens_test"]["built"] == {"maps": 2, "skipped": 2}   # the blind sides are missing
    raw = tifffile.imread(root / "results" / "preds" / "PHerc1447" / "w058" / "ink" / "ens_test" / "raw" / "reading"
                          / "d+00.tif")
    assert raw.dtype == np.float32 and raw.min() == 0.0 and raw.max() == 1.0
    assert ensemble.registered() == {"ens_test": ["readerv3", "v8in"]}
    assert rec["ens_test"]["scores"]["p1447"]["hf_mask"] > summary["v8in"]["hf_mask"]
    with pytest.raises(ValueError):
        ensemble.run(["ens_test=readerv3,readerv2"], ["p1447"])   # the name is taken by other members

    text = table.render("readerv3", n_boot=50)
    assert "## p1447 (hf1447)" in text
    for r in ("ens_test", "readerv3", "v8in"):
        assert f"\n| {r} | 0." in text
    comp = json.loads((root / "results" / "COMPARISONS.json").read_text())
    assert {(c["reader"], c["protocol"]) for c in comp} == {
        (r, p) for r in ("ens_test", "v8in") for p in ("hf_mask", "hf_mask_edge200")}
    v8 = next(c for c in comp if c["reader"] == "v8in" and c["protocol"] == "hf_mask")
    assert v8["primary"] and v8["diff"] < 0 and v8["ci95"][1] < 0 and v8["n_boot"] == 50
    rep = json.loads((root / "results" / "REPRODUCTION.json").read_text())
    assert rep["counts"]["missing"] == 43                           # only readerv3's edge-200 row has scores
    row = next(r for r in rep["rows"] if r["protocol"] == "hf_mask_edge200" and r["reader"] == "readerv3")
    assert row["verdict"] == "FAIL"                                 # synthetic maps, not the published ones


def test_command_line(root, capsys):
    assert cli.main(["benchmarks"]) == 0
    out = capsys.readouterr().out
    assert "| p0841 | human | w00, ag896, ag405 |" in out and "| v2_heldout | map |" in out
    assert cli.main(["benchmarks", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 8
    assert cli.main(["--root", str(root), "score", "--bench", "p1447", "--readers", "readerv3,v8in"]) == 0
    assert cli.main(["--root", str(root), "reproduction"]) == 0
    assert cli.main(["--root", str(root), "reproduction", "--strict"]) == 3   # the synthetic row FAILs
    capsys.readouterr()
    assert cli.main(["--root", str(root), "compare", "v8in", "readerv3", "--n-boot", "20", "--bench", "p1447"]) == 0
    assert "| p1447 | hf_mask * | v8in |" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["score", "--bench", "nope"])


def _files(directory):
    return {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


@pytest.mark.parametrize("spec", ["   =readerv3,v8in", " readerv3 =readerv3,v8in"])
def test_ensemble_cli_rejects_invalid_trimmed_name(root, spec):
    results = root / "results"
    before = _files(results)
    with pytest.raises(SystemExit, match="an ensemble is NAME="):
        cli.main(["ensemble", "--bench", "p1447", spec])
    assert _files(results) == before


def test_ensemble_cli_allows_trimmed_name_and_rebuild(root):
    for name in (" ens_trimmed ", "ens_trimmed"):
        assert cli.main(["ensemble", "--bench", "p1447", f"{name}= readerv3, v8in "]) == 0
        assert ensemble.registered() == {"ens_trimmed": ["readerv3", "v8in"]}


@pytest.mark.parametrize("kind, name", [
    ("other_reader", "Existing"),
    ("previous_ensemble", "Existing"),
    ("unicode", "Cafe\u0301"),
    ("scores", "Existing"),
    ("blocks", "Existing"),
])
def test_ensemble_respects_output_filesystem_names(root, kind, name):
    results = root / "results"
    ink = results / "preds/PHerc1447/w060/ink"
    if kind in ("scores", "blocks"):
        suffix = ".json" if kind == "scores" else ".npz"
        existing = results / kind / "p1447" / f"existing{suffix}"
        existing.parent.mkdir(parents=True)
        existing.write_bytes(b"original")
        requested = existing.with_name(name + suffix)
    else:
        spelling = "Café" if kind == "unicode" else "existing"
        existing, requested = ink / spelling, ink / name
        if kind == "previous_ensemble":
            ensemble.run([f"{spelling}=readerv3,v8in"], ["p1447"])
        else:
            existing.mkdir()
            (existing / "keep").write_text("original")

    before = _files(results)
    args = ["ensemble", "--bench", "p1447", f"{name}=readerv3,v8in"]
    if requested.exists() and requested.samefile(existing):
        with pytest.raises(SystemExit, match="aliases existing output"):
            cli.main(args)
        assert _files(results) == before
    else:
        assert cli.main(args) == 0
        assert requested.exists() and not requested.samefile(existing)
        for path, data in before.items():
            if path != Path("ensembles.json"):
                assert (results / path).read_bytes() == data


@pytest.mark.parametrize("artifact", [
    "preds/PHerc1447/w060/ink/other/raw/reading/d+00.tif",
    "scores/p1447/other.json",
    "blocks/p1447/other.npz",
    "scores/p0841/other.json",
    "blocks/p0841/other.npz",
    "preds/PHerc0841/w00/ink/other/raw/reading/d+00.tif",
    "preds/PHerc0139/w047/crop_0_0/ink/other/raw/reading/d+00.tif",
])
def test_ensemble_rejects_unregistered_outputs(root, artifact):
    results = root / "results"
    output = results / artifact
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"existing reader output")
    before = _files(results)

    with pytest.raises(SystemExit, match="already exists"):
        cli.main(["ensemble", "--bench", "p1447", "other=readerv3,v8in"])

    assert _files(results) == before
    assert ensemble.registered() == {}


def test_ensemble_resumes_after_first_map(root, monkeypatch):
    args = ["ensemble", "--bench", "p1447", "resumable=readerv3,v8in"]
    write = tifffile.imwrite

    def fail_second_segment(path, *args, **kwargs):
        if "w060" in path.parts:
            raise OSError("interrupted")
        return write(path, *args, **kwargs)

    first_map = root / "results/preds/PHerc1447/w058/ink/resumable/raw/reading/d+00.tif"
    with monkeypatch.context() as patch:
        patch.setattr(tifffile, "imwrite", fail_second_segment)
        with pytest.raises(OSError, match="interrupted"):
            cli.main(args)
    assert first_map.is_file()
    original = first_map.read_bytes()
    assert ensemble.registered() == {"resumable": ["readerv3", "v8in"]}

    with monkeypatch.context() as second:
        second.setenv("INKBENCH_PREDS", str(root / "results/preds"))
        second.setenv("INKBENCH_RESULTS", str(root / "second"))
        with pytest.raises(ensemble.EnsembleNameError, match="reserved"):
            with ensemble.reader_map_lock("resumable"):
                pytest.fail("prediction writer admitted during recovery")
    assert cli.main(args) == 0
    assert first_map.read_bytes() == original
    assert (root / "results/scores/p1447/resumable.json").is_file()


def test_ensemble_without_member_maps_does_not_claim_name(root):
    with pytest.raises(RuntimeError, match="no input has maps"):
        cli.main(["ensemble", "--bench", "p1447", "empty=readerv2,v8in"])
    assert ensemble.registered() == {}
    with ensemble.reader_map_lock("empty"):
        pass


def test_registered_ensemble_can_add_a_benchmark(root, monkeypatch):
    from inkbench.catalog import BENCHMARKS

    monkeypatch.setitem(BENCHMARKS, "subset", BENCHMARKS["p1447"])
    spec = "incremental=readerv3,v8in"
    ensemble.run([spec], ["p1447"])
    old_score = root / "results/scores/p1447/incremental.json"
    original = old_score.read_bytes()
    ensemble.run([spec], ["subset"])

    assert old_score.read_bytes() == original
    assert (root / "results/scores/subset/incremental.json").is_file()
    assert set(ensemble._registry()["incremental"]["scores"]) == {"p1447", "subset"}


@pytest.mark.parametrize("name", ["readerv2", "ReaderV2", "ReaderV3"])
def test_ensemble_cannot_claim_builtin_name(root, name):
    results = root / "results"
    before = _files(results)
    with pytest.raises(SystemExit, match="built-in reader"):
        cli.main(["ensemble", "--bench", "p1447", f"{name}=readerv3,v8in"])
    assert _files(results) == before
    assert ensemble.registered() == {}


def test_legacy_builtin_named_ensemble_can_resume(root):
    members = ["readerv3", "v8in"]
    ensemble.registry_path().write_text(json.dumps({"readerv2": {"members": members}}))

    summary = ensemble.run(["readerv2=readerv3,v8in"], ["p1447"])

    assert summary["readerv2"]["built"]["maps"] == 2
    assert ensemble.registered() == {"readerv2": members}
    assert score.leakage("readerv2", "PHerc1447", "w058") == score.trained_on_any(members, "PHerc1447", "w058")


@pytest.fixture
def nonblocking_locks(monkeypatch):
    # Turn a second writer's wait into a deterministic error in this thread.
    import fcntl

    lock = fcntl.flock
    monkeypatch.setattr(fcntl, "flock", lambda fd, flags: lock(fd, flags | fcntl.LOCK_NB))


@pytest.mark.parametrize("second", ["shared", "other"])
@pytest.mark.parametrize("where", ["_registry", "atomic_write_text"])
def test_registry_writers(tmp_path, monkeypatch, nonblocking_locks, second, where):
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path / "new"))
    members = ["readerv3", "v8in"]
    original = getattr(ensemble, where)

    def interrupt(*args):
        monkeypatch.setattr(ensemble, where, original)
        with pytest.raises(BlockingIOError):
            ensemble._record(second, members, scores={"p0841": 0.9})
        return original(*args)

    monkeypatch.setattr(ensemble, where, interrupt)
    ensemble._record("shared", members, scores={"p1447": 0.8})
    ensemble._record(second, members, scores={"p0841": 0.9})
    registry = ensemble._registry()
    assert registry["shared"]["scores"]["p1447"] == 0.8
    assert registry[second]["scores"]["p0841"] == 0.9


@pytest.mark.parametrize("other", ["shared", "SHARED", "distinct"])
def test_ensemble_locks_outputs_before_checking_names(root, monkeypatch, nonblocking_locks, other):
    members = ["readerv3", "v8in"]
    original = ensemble._check_outputs
    directory = root / "results/preds"
    (directory / "check").mkdir()
    collision = other == "shared" or (other == "SHARED" and (directory / "CHECK").exists())

    def interrupt(name, registered):
        original(name, registered)
        monkeypatch.setattr(ensemble, "_check_outputs", original)
        if collision:
            with pytest.raises(BlockingIOError):
                ensemble.build(other, members, ["p1447"])
        else:
            assert ensemble.build(other, members, ["p1447"])["maps"] == 2

    monkeypatch.setattr(ensemble, "_check_outputs", interrupt)
    ensemble.run(["shared=readerv3,v8in"], ["p1447"])
    if collision and other != "shared":
        with pytest.raises(ensemble.EnsembleNameError, match="aliases"):
            ensemble.build(other, members, ["p1447"])
    assert set(ensemble.registered()) == ({"shared"} if collision else {"shared", other})


def test_ensemble_keeps_maps_stable_while_scoring(root, monkeypatch, nonblocking_locks):
    kind = score.BENCHMARKS["p1447"].kind
    original = score.SCORERS[kind]

    def interrupt(*args):
        with pytest.raises(BlockingIOError):
            ensemble.build("shared", ["readerv3", "v8in"], ["p1447"])
        return original(*args)

    monkeypatch.setitem(score.SCORERS, kind, interrupt)
    ensemble.run(["shared=readerv3,v8in"], ["p1447"])
    assert ensemble.build("shared", ["readerv3", "v8in"], ["p1447"])["maps"] == 2


@pytest.mark.parametrize("separate", [False, True])
def test_nested_build_holds_member_across_inputs(root, monkeypatch, nonblocking_locks, separate):
    members = ["readerv3", "v8in"]
    owner = root / "results"
    monkeypatch.setenv("INKBENCH_PREDS", str(owner / "preds"))
    assert ensemble.build("inner", members, ["p1447"])["maps"] == 2
    if separate:
        monkeypatch.setenv("INKBENCH_RESULTS", str(root / "other"))
    original = score._map
    seen = []

    def interrupt(inp, spec, orientation=None):
        data = original(inp, spec, orientation)
        if spec.name == "inner" and data is not None:
            seen.append(inp.key)
            with monkeypatch.context() as writer:
                writer.setenv("INKBENCH_RESULTS", str(owner))
                with pytest.raises(BlockingIOError):
                    ensemble.build("inner", members, ["p1447"])
        return data

    monkeypatch.setattr(score, "_map", interrupt)
    assert ensemble.run(["outer=inner,v8in"], ["p1447"])["outer"]["built"]["maps"] == 2
    assert len(set(seen)) == 2
    monkeypatch.setenv("INKBENCH_RESULTS", str(owner))
    assert ensemble.build("inner", members, ["p1447"])["maps"] == 2


def test_build_carries_nested_flags_after_moving_registry(root, monkeypatch):
    # Use real synthetic maps and reserve only the downstream output.
    monkeypatch.setenv("INKBENCH_PREDS", str(root / "results/preds"))
    assert ensemble.build("inner", ["readerv3", "v8in"], ["p1447"])["maps"] == 2
    (ensemble._map_lock("inner") / "owner.json").unlink()
    assert ensemble.build("outer", ["inner", "v8in"], ["p1447"])["maps"] == 2
    ensemble.registry_path().rename(root / "moved.json")
    monkeypatch.setenv("INKBENCH_RESULTS", str(root / "other"))
    assert ensemble.build("downstream", ["outer", "v8in"], ["p1447"])["maps"] == 2
    for name in ("outer", "downstream"):
        assert score.leakage(name, "PHerc0139", "20250108000000") == "yes"


def test_member_aliases_rejected_before_build(root, monkeypatch, nonblocking_locks):
    monkeypatch.setattr(ensemble, "_build", lambda *args: pytest.fail("alias reached build"))
    alias = "INNER" if (root / "RESULTS").exists() else "inner"
    with pytest.raises(ensemble.EnsembleNameError, match="aliases"):
        ensemble.build("inner", [alias, "v8in"])
    with pytest.raises(ensemble.EnsembleNameError, match="aliases"):
        ensemble.build("outer", ["inner", alias])


def test_reciprocal_builds_lock_maps_in_same_order(root, monkeypatch):
    import fcntl
    import os

    names = ["a", "b", "common"]
    for name in names:
        ensemble._map_lock(name).mkdir(parents=True)
    inodes = {name: ensemble._map_lock(name).stat().st_ino for name in names}
    original = fcntl.flock
    acquired = []

    def record(fd, mode):
        inode = os.fstat(fd).st_ino
        if inode in inodes.values():
            acquired.append((inode, mode))
        return original(fd, mode)

    monkeypatch.setattr(fcntl, "flock", record)
    monkeypatch.setattr(ensemble, "_build", lambda *args: {})
    for output, member in (("a", "b"), ("b", "a")):
        acquired.clear()
        ensemble.build(output, [member, "common"])
        assert acquired == sorted((inode, fcntl.LOCK_EX if name == output else fcntl.LOCK_SH)
                                  for name, inode in inodes.items())


@pytest.mark.parametrize("name", [".", "..", "a/b", "a\0b"])
def test_ensemble_requires_one_filename_component(root, name):
    with pytest.raises(ensemble.EnsembleNameError, match="single filename component"):
        ensemble.build(name, ["readerv3", "v8in"], ["p1447"])
    assert not ensemble.registry_path().exists()


def test_registered_name_is_reserved_before_files_exist(root):
    members = ["readerv3", "v8in"]
    ensemble._record("shared", members)
    if (root / "RESULTS").exists():
        with pytest.raises(ensemble.EnsembleNameError, match="aliases"):
            ensemble.build("SHARED", members, ["p1447"])
        assert list(ensemble.registered()) == ["shared"]
    else:
        assert ensemble.build("SHARED", members, ["p1447"])["maps"] == 2


@pytest.mark.parametrize("other", ["shared", "SHARED"])
def test_ensemble_reservation_follows_the_predictions(root, monkeypatch, other):
    members = ["readerv3", "v8in"]
    preds = root / "results/preds"
    monkeypatch.setenv("INKBENCH_PREDS", str(preds))
    assert ensemble.build("shared", members, ["p1447"])["maps"] == 2
    original = _files(preds)
    with monkeypatch.context() as second:
        second.setenv("INKBENCH_RESULTS", str(root / "second"))
        assert ensemble.registered() == {}
        if (preds / "PHerc1447/w058/ink" / other).exists():
            with pytest.raises(ensemble.EnsembleNameError, match="reserved"):
                with ensemble.reader_map_lock(other):
                    pytest.fail("prediction writer admitted")
            # A matching entry in a different registry does not grant ownership.
            ensemble._record("shared", members)
            with pytest.raises(ensemble.EnsembleNameError, match="reserved"):
                ensemble.build("shared", members, ["p1447"])
        else:
            with ensemble.reader_map_lock(other):
                pass
    assert _files(preds) == original
    assert ensemble.build("shared", members, ["p1447"])["maps"] == 2


def test_reserve_legacy_ensemble_before_sharing(root, monkeypatch):
    members = ["readerv3", "v8in"]
    ensemble._record("legacy", members)
    registry = ensemble.registry_path().read_bytes()
    preds = root / "results/preds"
    path = preds / "PHerc1447/w058/ink/legacy/raw/reading/d+00.tif"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"existing map")
    with pytest.raises(SystemExit, match="No ensemble"):
        cli.main(["reserve-ensemble", "unknown"])
    for _ in range(2):
        assert cli.main(["reserve-ensemble", "legacy"]) == 0
    assert ensemble.registry_path().read_bytes() == registry
    with monkeypatch.context() as second:
        second.setenv("INKBENCH_PREDS", str(preds))
        second.setenv("INKBENCH_RESULTS", str(root / "second"))
        with pytest.raises(ensemble.EnsembleNameError, match="reserved"):
            with ensemble.reader_map_lock("legacy"):
                pytest.fail("writer admitted")
        ensemble._record("legacy", members)
        with pytest.raises(SystemExit, match="reserved"):
            cli.main(["reserve-ensemble", "legacy"])
    assert path.read_bytes() == b"existing map"
    assert ensemble.build("legacy", members, ["p1447"])["maps"] == 2


def test_switching_predictions_cannot_replace_unrelated_maps(root, monkeypatch):
    members = ["readerv3", "v8in"]
    monkeypatch.setenv("INKBENCH_PREDS", str(root / "first"))
    ensemble._record("shared", members)
    assert cli.main(["reserve-ensemble", "shared"]) == 0
    monkeypatch.delenv("INKBENCH_PREDS")
    path = root / "results/preds/PHerc1447/w058/ink/shared/raw/reading/d+00.tif"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"unrelated reader")
    with pytest.raises(ensemble.EnsembleNameError, match="no ensemble reservation"):
        ensemble.build("shared", members, ["p1447"])
    assert path.read_bytes() == b"unrelated reader"


@pytest.mark.parametrize("fail_at", ["owner.json", "ensembles.json"])
def test_ensemble_reservation_retry(root, monkeypatch, fail_at):
    write = ensemble.atomic_write_text

    def interrupt(path, text):
        if path.name == fail_at:
            raise OSError("interrupted reservation")
        return write(path, text)

    members = ["readerv3", "v8in"]
    with monkeypatch.context() as patch:
        patch.setattr(ensemble, "atomic_write_text", interrupt)
        with pytest.raises(OSError, match="interrupted reservation"):
            ensemble.build("shared", members, ["p1447"])
    assert ensemble.registered() == {}
    assert not list((root / "results/preds").glob("*/*/ink/shared"))
    assert ensemble.build("shared", members, ["p1447"])["maps"] == 2


@pytest.mark.parametrize("name", ["custom", "hecate"])
def test_shared_ensemble_uses_the_same_calibration_and_training_flags(root, monkeypatch, name):
    members = ["readerv3", "v8in"]
    if name == "hecate":
        # An older registry may use a name that also identifies a built-in.
        ensemble._record(name, members)
    assert ensemble.build(name, members, ["p1447"])["maps"] == 2
    expected = score.score_benchmark("p1447", [name])
    original = (root / f"results/scores/p1447/{name}.json").read_bytes()
    monkeypatch.setenv("INKBENCH_PREDS", str(root / "results/preds"))
    monkeypatch.setenv("INKBENCH_RESULTS", str(root / "another"))
    assert ensemble.registered() == {}
    assert score.reader_spec(name).calibration == ensemble.ensemble_spec(name).calibration
    assert score.score_benchmark("p1447", [name], {name: "unused.py"}) == expected
    assert (root / f"another/scores/p1447/{name}.json").read_bytes() == original
    if (root / "results/preds/PHerc1447/w058/ink" / name.upper()).exists():
        with pytest.raises(ensemble.EnsembleNameError, match="aliases"):
            score.reader_spec(name.upper())

    ensemble._record(name, ["readerv3", "readerv2"])
    with pytest.raises(ensemble.EnsembleNameError, match="disagree"):
        score.score_benchmark("p1447", [name])
    assert (root / f"another/scores/p1447/{name}.json").read_bytes() == original


def test_standalone_scoring_locks_only_the_current_ensemble(root, monkeypatch, nonblocking_locks):
    members = ["readerv3", "v8in"]
    assert ensemble.build("shared", members, ["p1447"])["maps"] == 2
    monkeypatch.setenv("INKBENCH_PREDS", str(root / "results/preds"))
    monkeypatch.setenv("INKBENCH_RESULTS", str(root / "other"))
    original = score.reader_spec
    seen = []

    def resolve(name, plugins):
        seen.append(name)
        if name == "shared":
            with pytest.raises(BlockingIOError):
                with ensemble._locked(ensemble._map_lock(name)):
                    pass
        else:
            with ensemble._locked(ensemble._map_lock("shared")):
                pass
        return original(name, plugins)

    monkeypatch.setattr(score, "reader_spec", resolve)
    monkeypatch.setattr(score, "available_readers", lambda: ["shared", "readerv3"])
    score.score_benchmark("p1447")
    assert seen == ["shared", "readerv3"]


def test_standalone_scoring_releases_lock_on_failure(root, monkeypatch, nonblocking_locks):
    members = ["readerv3", "v8in"]
    assert ensemble.build("shared", members, ["p1447"])["maps"] == 2

    def fail(*args):
        with pytest.raises(BlockingIOError):
            ensemble.build("shared", members, ["p1447"])
        raise RuntimeError("interrupted score")

    monkeypatch.setattr(score, "leakage", fail)
    with pytest.raises(RuntimeError, match="interrupted score"):
        score.score_benchmark("p1447", ["shared"])
    assert ensemble.build("shared", members, ["p1447"])["maps"] == 2


def test_partial_rebuild_excludes_old_tiff_until_replaced(root):
    preds = root / "results/preds/PHerc1447"
    member = preds / "w060/ink/readerv3/raw/reading/d+00.tif"
    old = preds / "w060/ink/shared/raw/reading/d+00.tif"
    args = ["shared=readerv3,v8in"]
    ensemble.run(args, ["p1447"])
    original = old.read_bytes()
    hidden = member.rename(member.with_suffix(".bak"))
    assert ensemble.run(args, ["p1447"])["shared"]["built"] == {"maps": 1, "skipped": 3}
    assert old.read_bytes() == original

    report = root / "results/scores/p1447/shared.json"

    def check_partial_score():
        assert set(json.loads(report.read_text())["hf_mask"]["per_segment"]) == {"w058"}
        assert [t for t, _ in score.load_blocks("p1447", "shared", "hf_mask")] == ["w058"]

    check_partial_score()
    score.score_benchmark("p1447", ["shared"])
    check_partial_score()
    assert ensemble.build("outer", ["shared", "v8in"], ["p1447"])["maps"] == 1

    first = preds / "w058/ink/readerv3/raw/reading/d+00.tif"
    backup = first.rename(first.with_suffix(".bak"))
    with pytest.raises(RuntimeError, match="no input has maps"):
        ensemble.run(args, ["p1447"])
    score.score_benchmark("p1447", ["shared"])
    check_partial_score()

    backup.rename(first)
    hidden.rename(member)
    ensemble.run(args, ["p1447"])
    assert set(json.loads(report.read_text())["hf_mask"]["per_segment"]) == {"w058", "w060"}


def test_interrupted_rebuild_requires_original_inputs(root, monkeypatch):
    args = ["shared=readerv3,v8in"]
    ensemble.run(args, ["p1447"])
    preds = root / "results/preds"
    report = root / "results/scores/p1447/shared.json"
    original = report.read_bytes()
    write = tifffile.imwrite

    def fail_second(path, pixels):
        if "w060" in path.parts:
            path.write_bytes(b"partial TIFF")
            raise OSError("second write failed")
        write(path, 1 - pixels)

    with monkeypatch.context() as patch:
        patch.setattr(tifffile, "imwrite", fail_second)
        with pytest.raises(OSError, match="second write failed"):
            ensemble.run(args, ["p1447"])
    assert not list(preds.rglob("*.tmp.tif"))
    with pytest.raises(RuntimeError, match="unfinished rebuild"):
        ensemble.build("outer", ["shared", "v8in"], ["p1447"])
    assert report.read_bytes() == original

    moved = preds.rename(root / "moved")
    monkeypatch.setenv("INKBENCH_PREDS", str(moved))
    with monkeypatch.context() as patch:
        patch.setenv("INKBENCH_RESULTS", str(root / "other"))
        with pytest.raises(RuntimeError, match="unfinished rebuild"):
            score.score_benchmark("p1447", ["shared"])
    with monkeypatch.context() as patch:
        inputs = ensemble.inputs_for(["p1447"], both_orientations=True)
        patch.setattr(ensemble, "inputs_for", lambda *args, **kwargs: inputs[:1])
        with pytest.raises(RuntimeError, match="original inputs"):
            ensemble.run(args, ["p1447"])
    ensemble.run(args, ["p1447"])
    assert report.read_bytes() == original


@pytest.mark.parametrize("damage", ["codec", "rgb", "complex", "nan", "overflow"])
def test_invalid_member_preserves_scores_until_repaired(root, damage):
    args = ["pair=readerv3,v8in"]
    score.score_benchmark("p1447", ["readerv3"])
    initial = ensemble.run(args, ["p1447"])["pair"]["scores"]
    results = root / "results"
    raw = results / "preds/PHerc1447/w060/ink/readerv3/raw/reading/d+00.tif"
    clean = raw.read_bytes()
    if damage == "codec":
        tifffile.imwrite(raw, np.ones((16, 16), np.float32), compression="zlib")
        with tifffile.TiffFile(raw) as tiff:
            offset = tiff.pages[0].dataoffsets[0]
        with raw.open("r+b") as stream:
            stream.seek(offset)
            stream.write(b"\x00")
    elif damage == "rgb":
        tifffile.imwrite(raw, np.zeros((16, 16, 3), np.uint8), photometric="rgb")
    else:
        value = {"complex": 0.5 + 1j, "nan": np.nan, "overflow": 1e300}[damage]
        tifffile.imwrite(raw, np.full((16, 16), value))

    files = [results / f"{folder}/p1447/{name}.{ext}"
             for name in ("readerv3", "pair") for folder, ext in (("scores", "json"), ("blocks", "npz"))]
    before = {p: p.read_bytes() for p in [raw, *files]}
    with pytest.raises(RuntimeError) as exc:
        score.score_benchmark("p1447", ["readerv3"])
    assert str(raw) in str(exc.value)
    with pytest.raises(RuntimeError) as exc:
        ensemble.run(args, ["p1447"])
    assert str(raw) in str(exc.value)
    assert {p: p.read_bytes() for p in before} == before
    raw.write_bytes(clean)
    assert ensemble.run(args, ["p1447"])["pair"]["scores"] == initial
