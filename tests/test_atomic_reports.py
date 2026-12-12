import json
from pathlib import Path

import pytest

from inkbench import table, zio


@pytest.mark.parametrize(
    ("command", "name"),
    [
        (table.render, "TABLE.md"),
        (table.render, "REPRODUCTION.json"),
        (table.render, "COMPARISONS.json"),
        (table.render_reproduction, "REPRODUCTION.json"),
    ],
)
def test_interrupted_write_preserves_report(tmp_path, monkeypatch, command, name):
    monkeypatch.setattr(table.paths, "results", lambda: tmp_path)
    monkeypatch.setattr(table, "reproduction", lambda: [])
    monkeypatch.setattr(table, "comparisons", lambda *_: [])
    report = tmp_path / name
    prior = "# previous table\n" if name.endswith(".md") else '{"prior": true}\n'
    report.write_text(prior)
    write_text = Path.write_text

    def interrupted(path, contents, *args, **kwargs):
        if path.name == name:
            write_text(path, contents[:3], *args, **kwargs)
            raise OSError("interrupted report write")
        return write_text(path, contents, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", interrupted)
        with pytest.raises(OSError, match="interrupted report write"):
            command()

    assert report.read_text() == prior
    assert not list(tmp_path.glob(f".{name}.*"))
    rendered = command()
    if name == "TABLE.md":
        assert report.read_text() == rendered
    elif name == "REPRODUCTION.json":
        assert json.loads(report.read_text()) == {"rows": [], "counts": table.verdict_counts([])}
    else:
        assert json.loads(report.read_text()) == []


def test_render_serializes_companions_before_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(table.paths, "results", lambda: tmp_path)
    monkeypatch.setattr(table, "reproduction", lambda: [])
    monkeypatch.setattr(table, "comparisons", lambda *_: [{"ci95": [0, 1], "reader": object()}])
    monkeypatch.setattr(table, "_comparison_lines", lambda *_: [])

    prior = {
        "TABLE.md": "# previous table\n",
        "REPRODUCTION.json": '{"previous": true}\n',
        "COMPARISONS.json": "[]\n",
    }
    for name, content in prior.items():
        (tmp_path / name).write_text(content)

    with pytest.raises(TypeError):
        table.render()

    assert {name: (tmp_path / name).read_text() for name in prior} == prior


def test_atomic_text_writers_stage_independently(tmp_path, monkeypatch):
    destination = tmp_path / "TABLE.md"
    replace = zio.os.replace

    def interleaved(source, target):
        with monkeypatch.context() as nested:
            nested.setattr(zio.os, "replace", replace)
            zio.atomic_write_text(destination, "second report")
        assert destination.read_text() == "second report"
        replace(source, target)

    monkeypatch.setattr(zio.os, "replace", interleaved)
    zio.atomic_write_text(destination, "first report")
    assert destination.read_text() == "first report"
    assert list(tmp_path.iterdir()) == [destination]
