from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from inkbench import metrics as M
from inkbench import score
from inkbench.bootstrap import auc_blocks


@pytest.mark.parametrize("draws", [[], [(0, 5), (4, -3)]])
def test_ir_blocks_reuse_reading_map(monkeypatch, draws):
    pred = np.random.default_rng(12).integers(0, 4096, (64, 515), dtype=np.uint16)
    ink = np.zeros_like(pred, bool)
    ink[8:40, 8:24] = True
    ink[16:40, 290:300] = True
    valid = np.ones_like(ink)
    valid[:4] = False
    noink = valid & ~ink
    # The narrow final block contributes to the score but has too few labels for resampling.
    expected = M.ir_truth_score(pred, ink, noink, valid, draws=draws)
    reference = auc_blocks(M.ir_quantise(pred.astype(np.float32), valid), ink, noink)
    inp = SimpleNamespace(reading="front", orientations=["front"])
    monkeypatch.setattr(score, "ir_masks", lambda: (ink, noink, valid))
    monkeypatch.setattr(score, "_input", lambda *args: inp)
    monkeypatch.setattr(score, "_map", lambda *args: pred)
    monkeypatch.setattr(M, "ir_draws", lambda *args: draws)
    quantise = Mock(wraps=M.ir_quantise)
    monkeypatch.setattr(M, "ir_quantise", quantise)

    result, blocks = score.score_ir(score.BENCHMARKS["p0343p_ir"], None)

    quantise.assert_called_once()
    report = result["ir_camera"]
    assert report["detail"] == pytest.approx(expected, nan_ok=True)
    assert report["per_segment"] == {"343P_ir": expected["auc"]}
    (segment, actual), = blocks["ir_camera"]
    assert segment == "343P_ir"
    for key in ("pos", "neg"):
        np.testing.assert_array_equal(actual.block_ids[key], [0, 1])
        np.testing.assert_array_equal(actual.arrays[key], reference.arrays[key])
