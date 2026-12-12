"""Failures between report writes and process exits during publication or rollback."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from inkbench import table

REPORTS = ("TABLE.md", "REPRODUCTION.json", "COMPARISONS.json")


def snapshot(root):
    return {name: (root / name).read_bytes() for name in REPORTS if (root / name).exists()}


@pytest.mark.parametrize("previous", [(), REPORTS[1:], REPORTS])
@pytest.mark.parametrize("failed", REPORTS)
@pytest.mark.parametrize("operation", ["write", "replace"])
def test_failed_refresh_preserves_report_set(tmp_path, monkeypatch, previous, failed, operation):
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    score = tmp_path / "scores/p1447/readerv2.json"
    score.parent.mkdir(parents=True)

    def update(value):
        record = {"mean": value, "per_segment": {"w058": value, "w060": value}}
        score.write_text(json.dumps({"hf_mask_edge200": record}))

    update(0.5)
    table.render(n_boot=2)
    for name in set(REPORTS) - set(previous):
        (tmp_path / name).unlink()
    before = snapshot(tmp_path)
    update(0.75)
    replace, write = os.replace, Path.write_text

    def fail_replace(src, dst, *args, **kwargs):
        if Path(dst) == tmp_path / failed:
            raise OSError("rename failed")
        return replace(src, dst, *args, **kwargs)

    def fail_write(path, text, *args, **kwargs):
        if path.name == failed:
            write(path, text[:7], *args, **kwargs)
            raise OSError("write failed")
        return write(path, text, *args, **kwargs)

    with monkeypatch.context() as patch:
        if operation == "replace":
            patch.setattr(os, "replace", fail_replace)
        else:
            patch.setattr(Path, "write_text", fail_write)
        with pytest.raises(OSError, match="failed"):
            table.render(n_boot=2)

    assert snapshot(tmp_path) == before
    assert {p.name for p in tmp_path.iterdir()} == {"scores", *previous}
    assert "0.750" in table.render(n_boot=2)
    rows = json.loads((tmp_path / "REPRODUCTION.json").read_text())["rows"]
    assert any(r["reader"] == "readerv2" and r["ours"] == 0.75 for r in rows)


def crash_after_replace(root, target):
    # Exit without running finally blocks, including when the next call starts by rolling back.
    child = subprocess.run([sys.executable, "-c", """
import os
from pathlib import Path
import sys
from inkbench import table

root = Path(sys.argv[1])
replace = os.replace

def interrupt(src, dst, *args, **kwargs):
    result = replace(src, dst, *args, **kwargs)
    if Path(dst) == root / sys.argv[2]:
        os._exit(73)
    return result

os.replace = interrupt
table.render(n_boot=2)
""", str(root), target], check=False)
    assert child.returncode == 73


@pytest.mark.parametrize("previous", [(), REPORTS[:1], REPORTS])
@pytest.mark.parametrize("target", REPORTS)
def test_standalone_reproduction_recovers_interrupted_render(tmp_path, monkeypatch, previous, target):
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    for name in previous:
        (tmp_path / name).write_text("previous")
    crash_after_replace(tmp_path, target)
    table.render_reproduction()
    assert {p.name for p in tmp_path.iterdir()} == {*previous, "REPRODUCTION.json"}
    assert "rows" in json.loads((tmp_path / "REPRODUCTION.json").read_text())
    for name in set(previous) - {"REPRODUCTION.json"}:
        assert (tmp_path / name).read_text() == "previous"


def test_rollback_can_itself_be_interrupted(tmp_path, monkeypatch):
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    for name in REPORTS:
        (tmp_path / name).write_text("previous")
    crash_after_replace(tmp_path, "COMPARISONS.json")
    crash_after_replace(tmp_path, "TABLE.md")
    table.render_reproduction()
    assert {p.name for p in tmp_path.iterdir()} == set(REPORTS)
    for name in ("TABLE.md", "COMPARISONS.json"):
        assert (tmp_path / name).read_text() == "previous"


@pytest.mark.parametrize("suffix", ["staging", "pending"])
@pytest.mark.parametrize("redirect", [False, True])
def test_unknown_files_survive_recovery(tmp_path, monkeypatch, suffix, redirect):
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    directory = tmp_path / f".inkbench-reports.{suffix}"
    if redirect:
        other = tmp_path / "unrelated"
        other.mkdir()
        directory.symlink_to(other, target_is_directory=True)
    else:
        directory.mkdir()
        (directory / ".inkbench-v1").touch()
    unrelated = directory / ("TABLE.md" if redirect else "notes")
    unrelated.write_text("keep me")
    with pytest.raises(OSError, match="Unexpected"):
        table.render_reproduction()
    assert unrelated.read_text() == "keep me"


def test_unmarked_directory_is_not_a_rollback_journal(tmp_path, monkeypatch):
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    pending = tmp_path / ".inkbench-reports.pending"
    pending.mkdir()
    (pending / "TABLE.md.absent").touch()
    report = tmp_path / "TABLE.md"
    report.write_text("keep me")
    with pytest.raises(OSError, match="Unexpected"):
        table.render_reproduction()
    assert report.read_text() == "keep me"


def test_standalone_reproduction_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    report = tmp_path / "REPRODUCTION.json"
    report.write_text("previous")
    replace = os.replace

    def fail_replace(src, dst, *args, **kwargs):
        if Path(dst) == report:
            raise PermissionError("rename failed")
        return replace(src, dst, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_replace)
        with pytest.raises(PermissionError, match="rename failed"):
            table.render_reproduction()
    assert list(tmp_path.iterdir()) == [report]
    assert report.read_text() == "previous"
