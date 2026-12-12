"""Publish the benchmark reports together on a local POSIX filesystem."""
from __future__ import annotations

import os
from pathlib import Path

_NAMES = ("TABLE.md", "REPRODUCTION.json", "COMPARISONS.json")
_MARKER = ".inkbench-v1"
_FILES = {_MARKER} | {name + suffix for name in _NAMES for suffix in ("", ".previous", ".absent")}


def _recover(root: Path, staging: Path, pending: Path) -> None:
    # A failed or killed writer leaves at most one of these directories. Never
    # follow a redirected directory or recursively delete unrecognized contents.
    for directory in (staging, pending):
        if directory.is_symlink():
            raise OSError(f"Unexpected link at {directory}")
        if directory.exists():
            entries = list(directory.iterdir())
            if entries and directory / _MARKER not in entries:
                raise OSError(f"Unexpected report directory {directory}")
            for item in entries:
                if item.name not in _FILES or item.is_symlink() or not item.is_file():
                    raise OSError(f"Unexpected report staging entry {item}")

    if pending.exists():
        for name in _NAMES:
            if (pending / name).exists():
                continue  # Not yet published.
            previous = pending / (name + ".previous")
            if previous.exists():
                previous.replace(root / name)
            elif (pending / (name + ".absent")).exists():
                (root / name).unlink(missing_ok=True)
        # An interruption during rollback is safe. Already restored backups
        # have moved out of pending, and removing a missing file is a no-op.
        pending.rename(staging)
    if staging.exists():
        for name in _FILES - {_MARKER}:
            (staging / name).unlink(missing_ok=True)
        (staging / _MARKER).unlink(missing_ok=True)
        staging.rmdir()


def publish(root: Path, reports: dict[str, str]) -> None:
    """Roll back failed replacements immediately or on the next report command.

    Each rename is atomic. Readers that bypass the writer lock can still see
    different generations during publication or before recovery.
    """
    import fcntl

    if not reports.keys() <= set(_NAMES):
        raise ValueError("Unknown report name")
    root.mkdir(parents=True, exist_ok=True)
    staging = root / ".inkbench-reports.staging"
    pending = root / ".inkbench-reports.pending"
    fd = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        _recover(root, staging, pending)
        staging.mkdir()
        try:
            (staging / _MARKER).touch()
            for name, text in reports.items():
                (staging / name).write_text(text)
                target = root / name
                if target.is_symlink():
                    raise OSError(f"Unexpected link at {target}")
                try:
                    os.link(target, staging / (name + ".previous"))
                except FileNotFoundError:
                    (staging / (name + ".absent")).touch()

            staging.rename(pending)
            for name in reports:
                (pending / name).replace(root / name)
            pending.rename(staging)  # Commit before removing any backups.
        finally:
            _recover(root, staging, pending)
    finally:
        os.close(fd)
