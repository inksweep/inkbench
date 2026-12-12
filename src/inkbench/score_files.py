"""Publish and recover a reader's score JSON and bootstrap blocks on POSIX filesystems."""
import json
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def _finite_score_json(value):
    """Preserve score records while encoding unavailable statistics as JSON null."""
    if isinstance(value, dict):
        return {key: _finite_score_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_score_json(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


@contextmanager
def _score_lock(archive: Path):
    import fcntl

    # Writers and bootstrap readers share the directory lock across recovery and I/O.
    directory_fd = os.open(archive.parent, os.O_RDONLY)
    try:
        fcntl.flock(directory_fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(directory_fd)


def _recover_score(archive: Path, journal: Path, preparing: Path, pending_report: Path) -> None:
    for directory in (journal, preparing, pending_report.parent):
        if directory.is_symlink():
            raise OSError(f"Unexpected link at score staging path {directory}")
    if journal.is_dir():
        # The report rename commits the pair. Its source still exists until that rename.
        if pending_report.is_file() and not (journal / "next.npz").is_file():
            previous = journal / "previous.npz"
            if previous.is_file():
                os.replace(previous, archive)
            elif (journal / "no-previous").is_file():
                archive.unlink(missing_ok=True)
        # Retire the journal before removing any of the recovery files.
        os.replace(journal, preparing)

    # Never recursively remove staging directories. Only unlink our own files.
    if preparing.is_dir():
        for name in ("previous.npz", "no-previous", "next.npz"):
            (preparing / name).unlink(missing_ok=True)
        preparing.rmdir()
    if pending_report.parent.is_dir():
        pending_report.unlink(missing_ok=True)
        pending_report.parent.rmdir()


def _score_staging(report: Path, archive: Path) -> tuple[Path, Path, Path]:
    return (
        archive.with_name(f".{archive.name}.pending"),
        archive.with_name(f".{archive.name}.preparing"),
        report.parent / f".{report.name}.pending" / report.name,
    )


def publish(report: Path, scores: dict, archive: Path, blocks: dict) -> None:
    """Publish the score pair with enough state to recover after a process exit."""
    text = json.dumps(_finite_score_json(scores), indent=1, default=float, allow_nan=False)
    journal, preparing, pending_report = _score_staging(report, archive)
    with _score_lock(archive):
        _recover_score(archive, journal, preparing, pending_report)
        had_archive = archive.is_file()
        try:
            pending_report.parent.mkdir()
            pending_report.write_text(text)
            if not blocks and not had_archive:
                os.replace(pending_report, report)
                return

            preparing.mkdir()
            if had_archive:
                os.link(archive, preparing / "previous.npz")
            else:
                (preparing / "no-previous").touch()
            # An empty archive supersedes the last nonempty one after an empty rescore.
            np.savez_compressed(preparing / "next.npz", **blocks)
            os.replace(preparing, journal)
            os.replace(journal / "next.npz", archive)
            os.replace(pending_report, report)
        finally:
            _recover_score(archive, journal, preparing, pending_report)


def load_archive(report: Path, archive: Path) -> dict:
    """Recover interrupted publication before reading the block data."""
    if not archive.parent.is_dir():
        return {}
    with _score_lock(archive):
        _recover_score(archive, *_score_staging(report, archive))
        if not archive.is_file():
            return {}
        with np.load(archive, allow_pickle=False) as blocks:
            return dict(blocks)
