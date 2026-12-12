"""Check saved prediction settings and raw maps during resume."""
import json

import numpy as np
import pytest
import tifffile

from inkbench import predict
from inkbench.inputs import Input

tiling = pytest.importorskip("inksweep.tiling")


@pytest.fixture
def surface(tmp_path, monkeypatch):
    monkeypatch.setenv("INKBENCH_PREDS", str(tmp_path / "preds"))
    monkeypatch.setattr(predict, "fetch_checkpoint", lambda key: tmp_path / key)
    return Input("sample/segment", str(tmp_path), 8.0, "forward", ("forward", "reverse"))


def save(surface, reader, side, mode="exact"):
    spec, _ = predict.build_spec(reader)
    raw = predict._done(surface, reader.name, side)
    raw.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(raw, np.ones((8, 8), np.float32))
    marker = surface.pred_dir / "ink" / reader.name / ".done" / f"{side}_{tiling.depth_tag(predict.DEPTH)}.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"digest": predict._cfg(surface, mode).digest(spec)}))
    return raw


@pytest.mark.parametrize("missing", ["earlier reader", "earlier orientation", "raw TIFF"])
def test_incompatible_marker_stops_before_dispatch(surface, monkeypatch, missing):
    reader = predict.ReaderRef("v8in")
    readers = [reader]
    if missing == "earlier reader":
        readers.insert(0, predict.ReaderRef("readerv3"))
    if missing != "earlier orientation":
        save(surface, reader, "reading")
    raw = save(surface, reader, "blind", mode="fast")
    if missing == "raw TIFF":
        raw.unlink()

    monkeypatch.setattr(predict.mp, "get_context", lambda *_: pytest.fail("reached worker setup"))
    with pytest.raises(RuntimeError, match="blind_.*made with other settings"):
        predict.run([surface], readers, ["cpu"])


def test_matching_settings_resume_only_incomplete_inputs(surface, monkeypatch):
    reader = predict.ReaderRef("v8in")
    save(surface, reader, "reading")
    raw = save(surface, reader, "blind")

    class WorkerSetup(Exception):
        pass

    def dispatch(method):
        assert method == "spawn"
        raise WorkerSetup

    monkeypatch.setattr(predict.mp, "get_context", dispatch)
    assert predict.run([surface], [reader], ["cpu"]) == []
    raw.unlink()
    with pytest.raises(WorkerSetup):
        predict.run([surface], [reader], ["cpu"])


@pytest.mark.parametrize("contents", [b'{"digest":', b'null', b'[]', b'\xff'])
def test_invalid_marker_names_the_file(surface, contents):
    reader = predict.ReaderRef("v8in")
    save(surface, reader, "blind")
    marker, = (surface.pred_dir / "ink/v8in/.done").glob("*.json")
    marker.write_bytes(contents)
    with pytest.raises(RuntimeError, match="invalid resume marker") as exc:
        predict.run([surface], [reader], ["cpu"])
    assert str(marker) in str(exc.value)
    assert marker.read_bytes() == contents


@pytest.mark.parametrize("damage", ["header", "strip", "complex", "stack"])
def test_invalid_raw_map_stops_resume(surface, damage):
    reader = predict.ReaderRef("v8in")
    raw = save(surface, reader, "blind")
    if damage == "header":
        raw.write_bytes(b"incomplete")
    elif damage == "strip":
        tifffile.imwrite(raw, np.ones((32, 32), np.float32), compression="zlib", rowsperstrip=8)
        raw.write_bytes(raw.read_bytes()[:-1])
    elif damage == "complex":
        tifffile.imwrite(raw, np.ones((8, 8), np.complex64))
    else:
        tifffile.imwrite(raw, np.ones((2, 8, 8), np.float32), photometric="minisblack")

    original = raw.read_bytes()
    with pytest.raises(RuntimeError, match="invalid raw prediction TIFF") as exc:
        predict.run([surface], [reader], ["cpu"])
    assert str(raw) in str(exc.value)
    assert raw.read_bytes() == original


def test_worker_checks_both_sides_after_an_empty_sweep(surface, monkeypatch):
    from queue import Queue
    from types import SimpleNamespace

    from inksweep import io, sweep

    reader = predict.ReaderRef("v8in")
    save(surface, reader, "reading")
    raw = save(surface, reader, "blind")
    raw.unlink()
    # A matching marker and a calibrated map can make InkSweep return
    # no records even though the scorer's raw TIFF is missing.
    records = []
    stub = SimpleNamespace(cfg=predict._cfg(surface, "exact"), run_reader=lambda *_: records)
    monkeypatch.setattr(io, "open_surface", lambda *args, **kwargs: None)
    monkeypatch.setattr(sweep, "Sweep", lambda *args, **kwargs: stub)

    def run():
        messages = Queue()
        predict._worker(0, "cpu", [surface], messages, [reader], "exact")
        return messages.get_nowait()

    kind, payload = run()
    assert kind == "error" and str(raw) in payload
    records.append(SimpleNamespace(orientation="reverse", skipped="window outside the stack"))
    kind, payload = run()
    assert kind == "ok" and payload["skipped"] == ["window outside the stack"]
