"""Keep the prediction entry points from writing registered ensemble maps."""
from queue import Queue
from types import SimpleNamespace

import pytest

from inkbench import ensemble, paths, predict
from inkbench.inputs import Input

io = pytest.importorskip("inksweep.io")
sweep = pytest.importorskip("inksweep.sweep")


@pytest.fixture
def prediction(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "results", lambda: tmp_path / "results")
    monkeypatch.setattr(paths, "preds", lambda: tmp_path / "preds")
    inp = Input("sample/segment", str(tmp_path), 8.0, "forward", ("forward",))
    refs = [predict.ReaderRef("reader")]
    spec = SimpleNamespace(name="reader")
    monkeypatch.setattr(predict, "build_spec", lambda ref: (spec, []))
    return inp, refs, spec


@pytest.mark.parametrize("ensemble_name", ["reader", "READER"])
def test_prediction_preflight_protects_existing_ensemble(prediction, ensemble_name, monkeypatch):
    inp, refs, spec = prediction
    original = predict._done(inp, ensemble_name, "reading")
    original.parent.mkdir(parents=True)
    original.write_bytes(b"ensemble map")
    ensemble._record(ensemble_name, ["a", "b"])
    target = predict._done(inp, spec.name, "reading")
    monkeypatch.setattr(predict.mp, "get_context", lambda *_: pytest.fail("dispatched a conflicting reader"))
    if target.exists():
        with pytest.raises(ValueError, match="reserved by ensemble"):
            predict.run([inp], refs, ["cpu"])
    else:
        with ensemble.reader_map_lock(spec.name):
            assert not target.exists()
    assert original.read_bytes() == b"ensemble map"


def test_worker_rechecks_after_planning(prediction, monkeypatch):
    inp, refs, spec = prediction
    original = predict._done(inp, spec.name, "reading")
    original.parent.mkdir(parents=True)
    original.write_bytes(b"ensemble map")
    ensemble._record(spec.name, ["a", "b"])
    monkeypatch.setattr(io, "open_surface", lambda *args, **kwargs: None)
    monkeypatch.setattr(predict, "_cfg", lambda *args: None)

    class Sweep:
        def __init__(self, *args, **kwargs):
            pass

        def run_reader(self, *args):
            original.write_bytes(b"reader map")
            return []

    monkeypatch.setattr(sweep, "Sweep", Sweep)
    messages = Queue()
    predict._worker(0, "cpu", [inp], messages, refs, "exact")
    kind, message = messages.get_nowait()
    assert kind == "error" and "reserved by ensemble" in message
    assert messages.get_nowait() == ("done", 0)
    assert original.read_bytes() == b"ensemble map"


def test_prediction_locks_allow_peers_but_exclude_an_ensemble(prediction, monkeypatch):
    import fcntl

    inp, _, spec = prediction
    lock = fcntl.flock
    monkeypatch.setattr(fcntl, "flock", lambda fd, flags: lock(fd, flags | fcntl.LOCK_NB))
    with ensemble.reader_map_lock(spec.name):
        with ensemble.reader_map_lock(spec.name):
            with pytest.raises(BlockingIOError):
                ensemble.build(spec.name, ["readerv3", "v8in"], ["p1447"])
        original = predict._done(inp, spec.name, "reading")
        original.parent.mkdir(parents=True)
        original.write_bytes(b"reader map")

    with pytest.raises(ensemble.EnsembleNameError, match="already exists"):
        ensemble.build(spec.name, ["readerv3", "v8in"], ["p1447"])
    assert original.read_bytes() == b"reader map"
    assert ensemble.registered() == {}


def test_completed_predictions_do_not_require_writable_locks(prediction, monkeypatch):
    inp, refs, _ = prediction
    monkeypatch.setattr(predict, "_is_done", lambda *args: True)
    monkeypatch.setattr(predict, "reader_map_lock", lambda name: pytest.fail("unexpected lock"))
    assert predict.run([inp], refs, ["cpu"]) == []
    assert not paths.preds().exists()
