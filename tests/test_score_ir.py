from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from inkbench import metrics as M
from inkbench import score


@pytest.fixture
def masks(monkeypatch):
    ink = np.zeros((32, 48), bool)
    ink[4:16, 3:10] = True
    noink = np.zeros_like(ink)
    noink[2:30, 28:45] = True
    valid = np.ones_like(ink)
    valid[:2] = False
    monkeypatch.setattr(score, "ir_masks", lambda: (ink, noink, valid))
    return ink, noink, valid


@pytest.mark.parametrize("have_blind", [True, False])
def test_only_reading_orientation_runs_random_placements(monkeypatch, masks, have_blind):
    pred = np.random.default_rng(3).integers(0, 256, masks[0].shape, dtype=np.uint8)
    blind = pred[::-1] if have_blind else None
    inp = SimpleNamespace(reading="front", orientations=["front", "back"])
    monkeypatch.setattr(score, "_input", lambda *args: inp)
    monkeypatch.setattr(score, "_map", lambda i, spec, orientation=None: pred if orientation is None else blind)
    draws = Mock(return_value=[(0, 1), (2, -1)])
    monkeypatch.setattr(M, "ir_draws", draws)

    result, blocks = score.score_ir(score.BENCHMARKS["p0343p_ir"], None)
    report = result["ir_camera"]
    assert draws.call_count == 1
    assert report["detail"] == M.ir_truth_score(pred, *masks, draws=draws.return_value)
    assert round(blocks["ir_camera"][0][1].stat(), 4) == report["detail"]["auc"]
    if have_blind:
        assert report["blind_orientation"] == M.ir_truth_score(blind, *masks, draws=[])["auc"]
    else:
        assert "blind_orientation" not in report


def test_external_ir_maps_only_compute_observed_auc(monkeypatch, tmp_path, masks):
    wide = np.random.default_rng(6).integers(1000, 1400, masks[0].shape, dtype=np.uint16)
    wide[~masks[2]] = 65535  # invalid pixels must not set the quantisation range
    maps = {"wide.png": wide, "ties.png": wide // 128, "flat.png": np.zeros_like(wide)}
    folder = tmp_path / "ir_truth" / "maps"
    folder.mkdir(parents=True)
    for name in maps:
        (folder / name).touch()
    monkeypatch.setattr(score.paths, "data", lambda: tmp_path)
    monkeypatch.setattr(score, "read_image", lambda f: maps[f.name])
    draws = Mock(return_value=[])
    monkeypatch.setattr(M, "ir_draws", draws)

    external = score.score_external("p0343p_ir")
    assert draws.call_count == 0
    assert external == {f"ext:maps/{name}": {"343P_ir": M.ir_truth_score(p, *masks, draws=[])["auc"]}
                        for name, p in maps.items()}
