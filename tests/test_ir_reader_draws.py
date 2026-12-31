"""The random placements for a 343P comparison depend on the truth masks alone."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from inkbench import metrics as M
from inkbench import score


@pytest.fixture
def readers(tmp_path, monkeypatch):
    pred = np.random.default_rng(7).integers(0, 256, (48, 64), dtype=np.uint8)
    ink = np.zeros_like(pred, bool)
    ink[8:24, 12:20] = True
    masks = Mock(return_value=(ink, ~ink, np.ones_like(ink)))
    draws = Mock(return_value=[(0, 3), (-4, 2)])
    maps = {"a": pred, "b": pred[::-1], "wrong": pred[:1]}
    inp = SimpleNamespace(reading="front", orientations=["front", "back"])
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    monkeypatch.setattr(score, "ir_masks", masks)
    monkeypatch.setattr(M, "ir_draws", draws)
    monkeypatch.setattr(score, "_input", lambda *_: inp)
    monkeypatch.setattr(score, "_map", lambda i, name, side=None: pred[:, ::-1] if side else maps.get(name))
    monkeypatch.setattr(score, "reader_spec", lambda name, plugins: name)
    monkeypatch.setattr(score, "local_segment", lambda seg: tmp_path)
    monkeypatch.setattr(score, "leakage", lambda *_: "unknown")
    monkeypatch.setattr(score, "score_external", lambda name: {})
    return masks, draws, maps


def test_no_placements_for_unscorable_readers(readers):
    _, draws, _ = readers
    summary = score.score_benchmark("p0343p_ir", ["missing", "wrong"])
    assert summary == {"missing": {"ir_camera": None}, "wrong": {"ir_camera": None}}
    draws.assert_not_called()


def test_placements_shared_only_within_one_run(readers, tmp_path):
    masks, draws, maps = readers
    bench = "p0343p_ir"
    for run in (1, 2):
        if run == 2:
            ink = np.roll(masks.return_value[0], 16, axis=1)
            masks.return_value = ink, ~ink, np.ones_like(ink)
            draws.return_value = [(3, -1), (1, 4), (-2, 5)]
        score.score_benchmark(bench, ["wrong", "a", "b"])
        assert draws.call_count == masks.call_count == run
        ink, noink, valid = masks.return_value
        draws.assert_called_with(ink, valid)
        blind = M.ir_truth_score(maps["a"][:, ::-1], ink, noink, valid, draws=[])
        for name in ("a", "b"):
            report = json.loads((tmp_path / "scores" / bench / f"{name}.json").read_text())["ir_camera"]
            expected = M.ir_truth_score(maps[name], ink, noink, valid, draws=draws.return_value)
            assert report["detail"] == expected
            assert report["blind_orientation"] == blind["auc"]
            (_, blocks), = score.load_blocks(bench, name, "ir_camera")
            assert round(blocks.stat(), 4) == expected["auc"]
