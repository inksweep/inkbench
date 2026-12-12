"""Check nested training flags for known public overlaps, cycles, sharing and relocation."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from inkbench import ensemble, score


SAMPLE = "PHerc0139"
TRAINING_SEGMENT = "20250108000000"
OTHER_SEGMENT = "20200101000000"


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path / "owner"))
    monkeypatch.setenv("INKBENCH_PREDS", str(tmp_path / "predictions"))
    return tmp_path


@pytest.mark.parametrize("reserve", [False, True])
def test_nested_provenance_reaches_public_readers(results, reserve):
    ensemble._record("inner", ["readerv3", "ink9_s43"])
    ensemble._record("middle", ["inner", "ink9_s43"])
    ensemble._record("outer", ["middle", "inner"])
    if reserve:
        for name in ("inner", "middle", "outer"):
            ensemble.reserve_existing(name)

    assert score.leakage("inner", SAMPLE, TRAINING_SEGMENT) == "yes"
    assert score.leakage("outer", SAMPLE, TRAINING_SEGMENT) == "yes"
    assert score.leakage("outer", SAMPLE, OTHER_SEGMENT) == "no"


def test_legacy_cycle_retains_known_training_membership(results):
    ensemble._record("inner", ["outer", "readerv3"])
    ensemble._record("outer", ["inner", "ink9_s43"])

    assert score.leakage("outer", SAMPLE, OTHER_SEGMENT) == "unknown"
    assert score.leakage("outer", SAMPLE, TRAINING_SEGMENT) == "yes"


@pytest.mark.parametrize("legacy_member", [False, True])
def test_score_publishes_nested_flag_in_second_results_root(results, monkeypatch, legacy_member):
    ensemble._record("outer", ["inner", "hecate"])
    ensemble._record("inner", ["readerv3", "hecate"])
    if not legacy_member:
        ensemble.reserve_existing("inner")
    ensemble.reserve_existing("outer")
    (results / "owner").rename(results / "moved")

    destination = results / "other"
    monkeypatch.setenv("INKBENCH_RESULTS", str(destination))
    ensemble._record("inner", ["ink9_s43", "hecate"])
    seg = SimpleNamespace(tag="sample", sample=SAMPLE)
    monkeypatch.setitem(score.BENCHMARKS, "test", SimpleNamespace(kind="hp", segs=[seg]))
    monkeypatch.setattr(score, "local_segment", lambda _: Path(TRAINING_SEGMENT))
    monkeypatch.setattr(score, "score_external", lambda _: {})
    monkeypatch.setitem(score.SCORERS, "hp", lambda *_: ({"exact": {"per_segment": {"sample": 0.75}}}, {}))

    assert score.score_benchmark("test", ["outer"]) == {"outer": {"exact": 0.75}}
    report = json.loads((destination / "scores/test/outer.json").read_text())
    assert report["exact"]["trained_on"] == {"sample": "yes"}


def test_upgrade_uses_original_registry(results, monkeypatch):
    ensemble._record("outer", ["inner", "ink9_s43"])
    ensemble._record("inner", ["readerv3", "ink9_s43"])
    ensemble.reserve_existing("outer")
    path = ensemble._map_lock("outer") / "owner.json"
    old = json.loads(path.read_text())
    old.pop("training", None)
    path.write_text(json.dumps(old))
    assert score.leakage("outer", SAMPLE, TRAINING_SEGMENT) == "yes"

    destination = results / "unrelated"
    with monkeypatch.context() as other:
        other.setenv("INKBENCH_RESULTS", str(destination))
        ensemble._record("inner", ["ink9_s43", "unknown_plugin"])
        with pytest.raises(ensemble.EnsembleNameError, match="reserve-ensemble"):
            score.leakage("outer", SAMPLE, TRAINING_SEGMENT)
    ensemble.reserve_existing("outer")
    assert json.loads(path.read_text())["id"] == old["id"]
    monkeypatch.setenv("INKBENCH_RESULTS", str(destination))
    assert score.leakage("outer", SAMPLE, TRAINING_SEGMENT) == "yes"


def test_changed_training_readers_cannot_replace_existing_claim(results):
    ensemble._record("outer", ["inner", "hecate"])
    ensemble._record("inner", ["readerv3", "ink9_s43"])
    ensemble.reserve_existing("outer")
    path = ensemble._map_lock("outer") / "owner.json"
    before = path.read_bytes()
    records = ensemble._registry()
    records["inner"]["members"] = ["ink9_s43", "hecate"]
    ensemble.registry_path().write_text(json.dumps(records))
    with pytest.raises(ensemble.EnsembleNameError, match="Training readers changed"):
        ensemble.reserve_existing("outer")
    assert path.read_bytes() == before
    assert score.leakage("outer", SAMPLE, TRAINING_SEGMENT) == "yes"
