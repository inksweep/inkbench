"""Prediction-averaging ensembles, scored exactly like single readers.

For every benchmark input, each member's depth-0 map is read as the scorer reads it (the reference 8-bit map on the
render grid, so Hecate's 9.6 um maps are resized the same way), stretched to its own p1/p99.5 over the input's valid
pixels (any member > 0), clipped to [0, 1] and z-scored there: the per-model stretch and mean of z-scores of the
PHerc. 343 First Letters recipe (E. Nieuwlaar), at one depth. The members' mean z-score, mapped to [0, 1] by its own
min and max over the valid pixels, is written as the raw map of a pseudo-reader named after the ensemble, which the
regular scorer, the block statistics and the tables then treat as one more reader.

* The pseudo-reader is scored with Reader V3's map conventions (``trunc(255 p)``; its calibration label, so the
  Nieuwlaar protocols apply their ``(v - 64) / 128`` rescale for label-smoothed maps to the ensemble map as well).
* Its leakage flags are those of its members (:func:`inkbench.provenance.trained_on_any`).
* Members and scores are recorded in ``<results>/ensembles.json``.
"""
from __future__ import annotations

import json
import logging
import os
import uuid
from contextlib import ExitStack, contextmanager
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from . import paths
from .catalog import BENCHMARKS
from .inputs import inputs_for
from .zio import atomic_write_text

LOG = logging.getLogger("inkbench.ensemble")
BASE_READER = "readerv3"           # whose map conventions score an ensemble
MIN_VALID_PX = 1000


def registry_path() -> Path:
    return paths.results() / "ensembles.json"


def _registry() -> dict:
    p = registry_path()
    return json.loads(p.read_text()) if p.is_file() else {}


def registered() -> dict[str, list[str]]:
    """{ensemble name: member readers} of every ensemble built in this results folder."""
    return {name: list(rec["members"]) for name, rec in _registry().items()}


@contextmanager
def _locked(directory: Path, *, shared: bool = False):
    import fcntl

    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _record(name: str, members: list[str], built: Optional[dict] = None, scores: Optional[dict] = None) -> None:
    """Add or update an ensemble's entry in ensembles.json (scores are merged per benchmark)."""
    # Lock the stable parent, since each replacement gives the registry a new inode.
    path = registry_path()
    with _locked(path.parent):
        reg = _registry()
        rec = reg.setdefault(name, {})
        if rec.get("members", members) != members:
            raise EnsembleNameError(
                f"{name} is already an ensemble of {rec['members']} in {path}; pick another name"
            )
        rec["members"] = members
        if built is not None:
            rec["built"] = built
        if scores is not None:
            rec.setdefault("scores", {}).update(scores)
        atomic_write_text(path, json.dumps(reg, indent=1, default=float))


def ensemble_spec(name: str):
    """The inksweep ReaderSpec an ensemble is scored with: Reader V3's, renamed."""
    from inksweep.readers import get_reader

    return get_reader(BASE_READER).with_options(name=name)


class EnsembleNameError(ValueError):
    """An invalid ensemble definition or an output name collision."""


def parse(text: str) -> tuple[str, list[str]]:
    """``NAME=reader,reader,...`` -> (name, members)."""
    name, sep, rest = text.partition("=")
    name = name.strip()
    members = [m.strip() for m in rest.split(",") if m.strip()]
    if not sep or not name or len(members) < 2 or name in members or len(set(members)) != len(members):
        raise EnsembleNameError(f"{text!r}: an ensemble is NAME=reader,reader[,...] with two or more distinct members")
    return name, members


def stretch_z(m: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """One member: p1/p99.5 stretch over the valid pixels, clipped to [0, 1], then z-scored over the valid pixels."""
    v = m[valid].astype(np.float64)
    lo, hi = np.percentile(v, [1.0, 99.5])
    s = np.clip((m.astype(np.float64) - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    sv = s[valid]
    return (s - sv.mean()) / max(sv.std(), 1e-9)


def combine(maps: Sequence[np.ndarray], min_valid: int = MIN_VALID_PX) -> Optional[np.ndarray]:
    """The ensemble map of the members' 8-bit maps (float32 in [0, 1], 0 outside the valid pixels), or None when
    fewer than ``min_valid`` pixels are valid. Members are summed in the order given."""
    valid = np.zeros(maps[0].shape, bool)
    for m in maps:
        valid |= m > 0
    if valid.sum() < min_valid:
        return None
    z = np.mean([stretch_z(m, valid) for m in maps], axis=0)
    zv = z[valid]
    out = np.zeros(z.shape, np.float32)
    out[valid] = ((zv - zv.min()) / max(zv.max() - zv.min(), 1e-9)).astype(np.float32)
    return out


def _check_builtin_name(name: str, registered_name: bool) -> None:
    from inksweep.readers import builtin_readers

    # Scoring resolves registered ensembles before built-ins, even if the
    # reader has no maps yet. Allow existing ensembles to resume.
    if not registered_name and name.casefold() in {reader.casefold() for reader in builtin_readers()}:
        raise EnsembleNameError(f"ensemble name {name!r} is reserved for a built-in reader. Pick another name.")


def _check_outputs(name: str, registered_name: bool, *, reserve_existing: bool = False) -> None:
    _check_builtin_name(name, registered_name)
    # A name in ensembles.json affects scoring across all benchmarks, even
    # when this invocation is building just one subset.
    preds = paths.preds()
    maps = {folder / name for pattern in ("*/*/ink", "*/*/crop_*/ink") for folder in preds.glob(pattern)}
    outputs = sorted(maps)
    reserved = (_map_lock(name) / "owner.json").is_file()
    results = paths.results()
    outputs.extend(folder / f"{name}.{ext}" for kind, ext in (("scores", "json"), ("blocks", "npz"))
                   for folder in (results / kind).glob("*") if folder.is_dir())
    for output in outputs:
        if not output.exists() and not output.is_symlink():
            continue
        # A lookup can find a different spelling on case-insensitive volumes.
        if not any(entry.name == output.name for entry in output.parent.iterdir()):
            raise EnsembleNameError(f"ensemble output {output} aliases existing output on this filesystem")
        if not registered_name:
            raise EnsembleNameError(f"{output} already exists without a matching ensemble. Pick another name.")
        if output in maps and not reserve_existing and not reserved:
            raise EnsembleNameError(
                f"{output} has no ensemble reservation. Check INKBENCH_PREDS and INKBENCH_RESULTS. "
                f"If these are the original ensemble maps, run inkbench reserve-ensemble {name!r} first."
            )


def _build(name: str, members: Sequence[str], bench_names: Optional[Sequence[str]],
           existing: Optional[list[str]]) -> dict[str, int]:
    """Write the ensemble's raw maps for every input (both orientations where the members have them)."""
    import tifffile

    from .predict import _done, _skipped_map_marker
    from .score import _map, reader_spec

    members = list(members)
    if existing is not None and existing != members:
        _record(name, members)                       # raises with the explanation
    registered_name = existing is not None
    _check_outputs(name, registered_name)
    specs = [reader_spec(m) for m in members]
    inputs = inputs_for(list(bench_names or BENCHMARKS), both_orientations=True)
    destinations = [
        (inp, orientation, _done(inp, name, "reading" if orientation == inp.reading else "blind"))
        for inp in inputs for orientation in inp.orientations
    ]
    # A retry may include more inputs, but must finish every map from the
    # interrupted build. Keep the scope portable with the prediction tree.
    marker = _rebuild_marker(name)
    preds = paths.preds()
    selected = {str(dst.relative_to(preds)) for _, _, dst in destinations}
    if marker.is_file() and not selected.issuperset(json.loads(marker.read_text())):
        raise RuntimeError(f"{name!r} has an unfinished rebuild. Retry with all original inputs.")

    made = 0
    skipped = []
    for inp, orientation, dst in destinations:
        maps = [_map(inp, sp, orientation) for sp in specs]
        out = None if any(m is None for m in maps) else combine(maps)
        if out is None:
            skipped.append(dst)
            continue
        if made == 0:
            _reserve_maps(name, members)
            if not registered_name:
                _record(name, members)
        dst.parent.mkdir(parents=True, exist_ok=True)
        # The exclusive output lock lets retries reuse a single staging file.
        tmp = dst.with_name(f".{dst.stem}.tmp.tif")
        tmp.unlink(missing_ok=True)
        try:
            tifffile.imwrite(tmp, out)
            if made == 0:
                # Until the first replacement, the previous maps are still consistent.
                atomic_write_text(marker, json.dumps(sorted(selected)))
            os.replace(tmp, dst)
        finally:
            tmp.unlink(missing_ok=True)
        _skipped_map_marker(dst).unlink(missing_ok=True)
        made += 1

    if made:
        # Preserve old TIFFs for recovery without scoring them as new maps.
        # A run with no usable inputs leaves the previous build untouched.
        for dst in skipped:
            if dst.is_file():
                _skipped_map_marker(dst).touch()
        marker.unlink()
    return {"maps": made, "skipped": len(skipped)}


def _map_lock(name: str) -> Path:
    if name in {"", ".", ".."} or "/" in name or "\0" in name:
        raise EnsembleNameError("A reader or ensemble name must be a single filename component")
    return paths.preds() / ".ensemble-map-locks" / name


def _rebuild_marker(name: str) -> Path:
    return _map_lock(name) / "rebuild.json"


def _score_lock(name: str) -> Path:
    return paths.results() / ".ensemble-score-locks" / name


def _map_owner(name: str) -> Optional[dict]:
    path = _map_lock(name) / "owner.json"
    try:
        owner = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    if not isinstance(owner, dict) or not owner.get("name"):
        raise EnsembleNameError(f"Invalid ensemble reservation in {path}")
    if owner["name"] != name:
        raise EnsembleNameError(f"{name!r} aliases a map reserved by ensemble {owner['name']!r}")
    members = owner.get("members")
    if not isinstance(members, list) or not members or not all(isinstance(m, str) for m in members):
        raise EnsembleNameError(f"Invalid ensemble members for {name!r} in the prediction directory")
    if "training" in owner:
        training = owner["training"]
        if not (isinstance(training, dict) and isinstance(training.get("cycle"), bool)
                and isinstance(training.get("readers"), list)
                and all(isinstance(r, str) and r for r in training["readers"])
                and (training["readers"] or training["cycle"])):
            raise EnsembleNameError(f"Invalid ensemble training record in {path}")
    return owner


def _training_owner(name: str) -> Optional[dict]:
    owner = _map_owner(name)
    if owner is not None and "training" not in owner:
        # An older reservation may depend on a legacy member defined only
        # in the original registry. Never expand it using a foreign registry.
        key = _score_lock(name) / "id"
        if not key.is_file() or key.read_text() != owner.get("id"):
            raise EnsembleNameError(
                f"Run inkbench reserve-ensemble {name!r} with its original results before sharing these maps."
            )
    return owner


def scoring_ensemble(name: str) -> Optional[dict]:
    """Use the map's reservation, or the local registry for legacy predictions."""
    if _rebuild_marker(name).is_file():
        raise RuntimeError(f"{name!r} has an unfinished rebuild. Rerun the ensemble with all original inputs.")
    owner = _training_owner(name)
    local = registered().get(name)
    if owner is None:
        return dict(members=local) if local is not None else None
    if local is not None and local != owner["members"]:
        raise EnsembleNameError(f"Members of {name!r} in {registry_path()} disagree with the prediction directory")
    return owner


def training_readers(name: str, members: list[str]) -> dict:
    """Resolve a member graph once, including legacy records without a training snapshot."""
    registry = registered()
    graph = {name: members}
    pending = list(members)
    seen = {name}
    readers = set()
    cycle = False
    while pending:
        member = pending.pop()
        if member in seen:
            continue
        seen.add(member)
        owner = _training_owner(member)
        if owner is not None and "training" in owner:
            readers.update(owner["training"]["readers"])
            cycle |= owner["training"]["cycle"]
            continue
        children = owner["members"] if owner is not None else registry.get(member)
        if children is None:
            readers.add(member)
        else:
            graph[member] = children
            pending.extend(children)
    try:
        TopologicalSorter(graph).prepare()
    except CycleError:
        cycle = True
    return {"readers": sorted(readers), "cycle": cycle}


def _reserve_maps(name: str, members: list[str]) -> None:
    """Pair the two locked directories without relying on absolute paths or device IDs."""
    previous = _map_owner(name)
    key = _score_lock(name) / "id"
    try:
        identity = key.read_text()
    except FileNotFoundError:
        if previous is not None:
            raise EnsembleNameError(f"Map path for {name!r} is reserved by another results directory") from None
        # Persist the key first so an interrupted reservation can be retried.
        identity = uuid.uuid4().hex
        atomic_write_text(key, identity)
    claim = dict(name=name, members=members, id=identity)
    if previous is not None and any(previous.get(k) != v for k, v in claim.items()):
        raise EnsembleNameError(f"Map path for {name!r} is reserved by another ensemble. Pick another name.")
    # A different results directory may know nothing about a nested member
    # or even contain an unrelated ensemble with the same name.
    claim["training"] = training_readers(name, members)
    if previous is None or "training" not in previous:
        atomic_write_text(_map_lock(name) / "owner.json", json.dumps(claim))
    elif previous["training"] != claim["training"]:
        raise EnsembleNameError(f"Training readers changed for {name!r}. Pick another name.")


def _alias(lock: Path, other: str) -> bool:
    if other in {"", ".", ".."} or "/" in other or "\0" in other:
        return False
    alias = lock.with_name(other)
    return alias.exists() and alias.samefile(lock)


@contextmanager
def reader_map_lock(name: str):
    """Allow prediction workers on different inputs, but exclude ensemble builds of this name."""
    maps = _map_lock(name)
    with _locked(maps, shared=True):
        # The ensemble may belong to a different INKBENCH_RESULTS. Keep
        # checking the local registry too for ensembles built before this lock.
        owner = _map_owner(name)
        if owner is not None:
            raise EnsembleNameError(f"Reader {name!r} uses a map path reserved by ensemble {owner['name']!r}")
        for other in registered():
            if _alias(maps, other):
                raise EnsembleNameError(f"Reader {name!r} uses a map path reserved by ensemble {other!r}")
        yield


@contextmanager
def _lock_outputs(name: str, members: Sequence[str] = ()):
    # Keep the directories so waiters and future builds lock the same inodes.
    maps = _map_lock(name)
    scores = _score_lock(name)
    by_inode = {}
    for reader in (name, *members):
        directory = _map_lock(reader)
        directory.mkdir(parents=True, exist_ok=True)
        stat = directory.stat()
        key = (stat.st_dev, stat.st_ino)
        if key in by_inode:
            # Keep the more specific diagnostic for a reserved reader name.
            _check_builtin_name(name, name in registered())
            raise EnsembleNameError(f"{reader!r} aliases map {by_inode[key].name!r} in ensemble {name!r}")
        by_inode[key] = directory

    with _locked(scores), ExitStack() as locks:
        # A member must not be rebuilt between inputs. Reciprocal builds
        # take the same lock order even if the filesystem aliases spellings.
        for key in sorted(by_inode):
            directory = by_inode[key]
            locks.enter_context(_locked(directory, shared=directory != maps))
        registry = registered()
        # A map-only build may have no scores yet, and the two volumes can
        # have different case rules. Check registered names on both.
        for other in registry.keys() - {name}:
            if _alias(scores, other) or _alias(maps, other):
                raise EnsembleNameError(f"{name!r} aliases existing output for ensemble {other!r}")
        yield registry.get(name)


def reserve_existing(name: str) -> None:
    """Reserve one pre-upgrade ensemble using its original results and prediction directories."""
    with _lock_outputs(name) as members:
        if members is None:
            raise EnsembleNameError(f"No ensemble {name!r} registered in {registry_path()}")
        _check_outputs(name, True, reserve_existing=True)
        _reserve_maps(name, members)


def build(name: str, members: Sequence[str], bench_names: Optional[Sequence[str]] = None) -> dict[str, int]:
    """Build maps without scoring them."""
    with _lock_outputs(name, members) as existing:
        return _build(name, members, bench_names, existing)


def run(texts: Sequence[str], bench_names: Optional[Sequence[str]] = None) -> dict:
    """Build, register and score each ensemble ``NAME=reader,reader,...``; returns the ensembles.json records."""
    from .score import _score_benchmark

    benches = list(bench_names or BENCHMARKS)
    summary = {}
    for text in texts:
        name, members = parse(text)
        with _lock_outputs(name, members) as existing:
            built = _build(name, members, benches, existing)
            if built["maps"] == 0:
                raise RuntimeError(f"{name}: no input has maps of every member {members}; run "
                                   f"`inkbench predict --readers {','.join(members)}` first")
            _record(name, members, built=built)
            scores = {b: _score_benchmark(b, [name]).get(name) for b in benches}
            _record(name, members, scores=scores)
        summary[name] = dict(members=members, built=built, scores=scores)
        LOG.info("%s %s", name, json.dumps(summary[name], default=float))
    return summary
