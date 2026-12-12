import pytest

from inkbench import cli, inputs, predict


@pytest.mark.parametrize("readers", [
    ["readerv3", "readerv3=plugin.py"],
    ["custom=first.py", "custom=second.py"],
    ["readerv3", "readerv3"],
])
def test_duplicate_names_fail_before_build(monkeypatch, readers):
    built = []
    monkeypatch.setattr(predict, "build_spec", lambda ref: built.append(ref) or (None, []))
    with pytest.raises(ValueError, match="duplicate reader name"):
        predict.run([], [predict.ReaderRef.parse(r) for r in readers], ["cpu"])
    assert not built


def test_prediction_builds_distinct_readers(monkeypatch):
    built = []
    monkeypatch.setattr(predict, "build_spec", lambda ref: built.append(ref) or (None, []))
    readers = [predict.ReaderRef("readerv3"), predict.ReaderRef("custom", "plugin.py")]
    assert predict.run([], readers, ["cpu"]) == []
    assert built == readers


@pytest.mark.parametrize("command, option", [("predict", "--readers"), ("all", "--predict-readers")])
def test_predict_cli_rejects_duplicate_before_setup(monkeypatch, command, option):
    monkeypatch.setattr(cli, "cmd_fetch", lambda _: pytest.fail("unexpected data fetch"))
    monkeypatch.setattr(inputs, "inputs_for", lambda _: pytest.fail("unexpected input loading"))
    monkeypatch.setattr(predict, "devices", lambda _: pytest.fail("unexpected device setup"))
    with pytest.raises(SystemExit, match="duplicate reader name 'readerv3'"):
        cli.main([command, option, "readerv3", "--plugin", "readerv3=plugin.py"])


@pytest.mark.parametrize("names", [("custom", "Custom"), ("café", "cafe\u0301")])
@pytest.mark.parametrize("resumed", [False, True])
def test_prediction_reader_output_alias(monkeypatch, tmp_path, names, resumed):
    import json
    from types import SimpleNamespace

    import numpy as np
    import tifffile
    from inksweep.tiling import depth_tag

    pred_root = tmp_path / "predictions"
    monkeypatch.setattr(predict.paths, "preds", lambda: pred_root)
    inp = inputs.Input("sample/segment", "unused", 8.0, "forward", ("forward",))
    readers = [predict.ReaderRef(name, "plugin.py") for name in names]
    specs = {name: SimpleNamespace(name=name, describe=lambda name=name: {"name": name}) for name in names}
    built = []
    monkeypatch.setattr(predict, "build_spec", lambda ref: built.append(ref) or (specs[ref.name], []))

    probe = tmp_path / names[0]
    probe.mkdir()
    aliases = (tmp_path / names[1]).exists()
    if resumed:
        monkeypatch.setattr(predict.tempfile, "TemporaryDirectory", lambda **kw: pytest.fail("unexpected probe"))
        for name in names[:1] if aliases else names:
            output = predict._done(inp, name, "reading")
            output.parent.mkdir(parents=True)
            tifffile.imwrite(output, np.ones((8, 8), np.float32))
            marker = inp.pred_dir / "ink" / name / ".done" / f"reading_{depth_tag(predict.DEPTH)}.json"
            marker.parent.mkdir()
            digest = predict._cfg(inp, "exact").digest(specs[name])
            marker.write_text(json.dumps({"digest": digest}))
    else:
        monkeypatch.setattr(predict, "_is_done", lambda *_: True)

    if aliases:
        with pytest.raises(ValueError, match="share a prediction directory"):
            predict.run([inp], readers, ["cpu"])
        assert built == []
    else:
        assert predict.run([inp], readers, ["cpu"]) == []
        assert built == readers
    if not resumed:
        assert not pred_root.exists()

    assert not list(tmp_path.glob(".inkbench-reader-*"))


def test_predict_cli_reports_directory_collision(monkeypatch):
    monkeypatch.setattr(inputs, "inputs_for", lambda _: [])
    monkeypatch.setattr(predict, "devices", lambda _: ["cpu"])

    def collision(*args):
        raise predict.ReaderNameError("reader names share a prediction directory")

    monkeypatch.setattr(predict, "_check_reader_directories", collision)
    with pytest.raises(SystemExit, match="share a prediction directory"):
        cli.main(["predict", "--readers", "custom,Custom"])
