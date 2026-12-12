"""Published maps can be rescored or withdrawn while a report is running."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from inkbench import score, table


def test_withdrawal_during_report(tmp_path, monkeypatch):
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    output = tmp_path / "scores/p1447/_external.json"
    output.parent.mkdir(parents=True)
    output.write_text(json.dumps({"ext:map": {"w058": 0.83}}))
    read = Path.read_text

    def withdraw(path, *args, **kwargs):
        if path == output:
            monkeypatch.setattr(Path, "read_text", read)
            score._write_external(output, {})
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", withdraw)
    assert "Published map files scored directly" not in table.render(n_boot=2)
    assert not output.exists()


@pytest.mark.parametrize("when, expected", [("before", 0.83), ("after", 0.90)])
def test_retry_after_process_exit(tmp_path, monkeypatch, when, expected):
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    directory = tmp_path / "scores/p1447"
    directory.mkdir(parents=True)
    output = directory / "_external.json"
    legacy = directory / "_EXTERNAL.JSON"
    old = {"ext:map": {"w058": 0.83}}
    legacy.write_text(json.dumps(old))
    distinct = not output.exists()
    if distinct:
        output.write_text(json.dumps(old))

    for _ in range(2):
        child = subprocess.run([sys.executable, "-c", """
import os
from pathlib import Path
import sys
from inkbench import score

replace = os.replace
def interrupt(src, dst, *args, **kwargs):
    if sys.argv[2] == "before":
        os._exit(73)
    replace(src, dst, *args, **kwargs)
    os._exit(73)

os.replace = interrupt
score._write_external(Path(sys.argv[1]), {"ext:map": {"w058": 0.9}})
""", str(output), when], check=False)
        assert child.returncode == 73
        assert table._scores("p1447")["_external"]["ext:map"]["w058"] == expected

    assert len(set(directory.iterdir()) - {legacy, output}) <= 1
    score._write_external(output, {"ext:map": {"w058": 0.95}})
    assert "w058 0.950" in table.render(n_boot=2)
    assert len(list(directory.iterdir())) == 1 + distinct
    if distinct:
        assert json.loads(legacy.read_text()) == old


@pytest.mark.parametrize("withdraw", [False, True])
def test_score_writers_hold_directory_lock(tmp_path, monkeypatch, withdraw):
    import fcntl

    output = tmp_path / "_external.json"
    scores = {"ext:map": {"w058": 0.9}}
    output.write_text(json.dumps(scores))
    original = Path.unlink if withdraw else Path.replace
    calls = []

    def check_lock(path, *args, **kwargs):
        if not withdraw or path == output:
            fd = os.open(tmp_path, os.O_RDONLY)
            try:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                calls.append(path)
            finally:
                os.close(fd)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink" if withdraw else "replace", check_lock)
    score._write_external(output, {} if withdraw else scores)
    assert len(calls) == 1
