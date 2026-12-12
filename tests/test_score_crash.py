import json
import os
import subprocess
import sys

import numpy as np
import pytest

from inkbench import score, score_files
from test_pipeline import root  # noqa: F401


@pytest.mark.parametrize("had_pair", [False, True])
@pytest.mark.parametrize("stop_at", ["prepare", "archive", "report", "after_report"])
def test_score_process_exit(root, had_pair, stop_at):
    check_score_exit(root, had_pair, stop_at, empty=False)


@pytest.mark.parametrize("stop_at", ["report", "after_report"])
def test_first_report_only_process_exit(root, stop_at):
    check_score_exit(root, had_pair=False, stop_at=stop_at, empty=True)


def check_score_exit(root, had_pair, stop_at, empty):
    score.score_benchmark("p1447", ["v8in"])
    report = root / "results/scores/p1447/v8in.json"
    archive = root / "results/blocks/p1447/v8in.npz"
    if not had_pair:
        report.unlink()
        archive.unlink()
    old_report = report.read_bytes() if had_pair else None
    old_archive = archive.read_bytes() if had_pair else None
    script = """
import os
import sys
from pathlib import Path
import numpy as np
from inkbench import score_files

report, archive = map(Path, sys.argv[1:3])
stop_at = sys.argv[3]
empty = sys.argv[4] == "True"
replace = os.replace
def interrupted(source, destination):
    if (stop_at == "prepare" and destination.name.endswith(".npz.pending")
            or stop_at == "archive" and destination == archive
            or stop_at == "report" and destination == report):
        os._exit(17)
    result = replace(source, destination)
    if stop_at == "after_report" and destination == report:
        os._exit(17)
    return result
os.replace = interrupted
score_files.publish(report, {"new": 1}, archive, {} if empty else {"value": np.array([3])})
"""
    result = subprocess.run([sys.executable, "-c", script, str(report), str(archive), stop_at, str(empty)], timeout=30)
    assert result.returncode == 17

    if empty:
        assert (report.parent / f".{report.name}.pending").is_dir()
    score.load_blocks("p1447", "v8in", "hf_mask")
    if stop_at == "after_report":
        assert json.loads(report.read_text()) == {"new": 1}
        if empty:
            assert not archive.exists()
        else:
            with np.load(archive, allow_pickle=False) as blocks:
                assert blocks["value"].tolist() == [3]
    elif had_pair:
        assert report.read_bytes() == old_report
        assert archive.read_bytes() == old_archive
    else:
        assert not report.exists()
        assert not archive.exists()

    assert set(report.parent.iterdir()) == ({report} if report.is_file() else set())
    assert set(archive.parent.iterdir()) == ({archive} if archive.is_file() else set())

    score.score_benchmark("p1447", ["v8in"])
    assert {tag for tag, _ in score.load_blocks("p1447", "v8in", "hf_mask")} == {"w058", "w060"}


@pytest.mark.parametrize("failure", ["archive_write", "archive_replace", "score_encode", "score_replace"])
def test_failed_score_publication_preserves_previous_results(root, monkeypatch, failure):
    score.score_benchmark("p1447", ["readerv3"])
    results = root / "results"
    report = results / "scores/p1447/readerv3.json"
    archive = results / "blocks/p1447/readerv3.npz"
    previous = {path: path.read_bytes() for path in (report, archive)}
    files = sorted(path for path in results.rglob("*") if path.is_file())
    member, = (results / "preds/PHerc1447/w058").glob("**/readerv3/raw/reading/d+00.tif")
    member.unlink()
    files.remove(member)

    def fail(*args, **kwargs):
        raise OSError("injected publication failure")

    with monkeypatch.context() as patch:
        if failure == "archive_write":
            def write_partial_archive(path, **blocks):
                path.write_bytes(b"partial archive")
                fail()

            patch.setattr(score.np, "savez_compressed", write_partial_archive)
        elif failure in {"archive_replace", "score_replace"}:
            failed_target = archive if failure == "archive_replace" else report
            replace = os.replace

            def replace_or_fail(path, target):
                if target == failed_target:
                    fail()
                return replace(path, target)

            patch.setattr(os, "replace", replace_or_fail)
        else:
            # Inject failure when encoding the reader result, leaving unrelated JSON reads alone.
            patch.setattr(score_files.json, "dumps", fail)
        with pytest.raises(OSError, match="injected publication failure"):
            score.score_benchmark("p1447", ["readerv3"])

    assert {path: path.read_bytes() for path in previous} == previous
    assert sorted(path for path in results.rglob("*") if path.is_file()) == files

    result = score.score_benchmark("p1447", ["readerv3"])
    assert result["readerv3"]["hf_mask"] > 0.5
    assert set(json.loads(report.read_text())["hf_mask"]["per_segment"]) == {"w060"}
    assert [tag for tag, _ in score.load_blocks("p1447", "readerv3", "hf_mask")] == ["w060"]


def test_empty_rescore_clears_previous_blocks(root):
    score.score_benchmark("p1447", ["readerv3"])
    for path in (root / "results/preds").glob("**/readerv3/raw/reading/d+00.tif"):
        path.unlink()

    result = score.score_benchmark("p1447", ["readerv3"])
    assert result["readerv3"]["hf_mask"] is None
    assert score.load_blocks("p1447", "readerv3", "hf_mask") == []


@pytest.mark.parametrize("symlink", [False, True])
def test_recovery_leaves_unrelated_files_alone(tmp_path, symlink):
    report, archive = tmp_path / "reader.json", tmp_path / "reader.npz"
    staging = tmp_path / ".reader.npz.preparing"
    target = tmp_path / "other" if symlink else staging
    target.mkdir()
    if symlink:
        staging.symlink_to(target, target_is_directory=True)
    marker = target / ("previous.npz" if symlink else "unrelated.txt")
    marker.write_bytes(b"keep")
    with pytest.raises(OSError):
        score_files.publish(report, {}, archive, {})
    assert marker.read_bytes() == b"keep"
    assert not report.exists() and not archive.exists()
