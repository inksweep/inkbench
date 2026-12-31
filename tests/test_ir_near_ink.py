"""The IR null excludes negatives strictly within 12 pixels of translated ink."""
import numpy as np
import pytest
from scipy import ndimage

from inkbench import metrics as M


@pytest.mark.parametrize("shape", [(1, 1), (1, 31), (31, 1), (7, 8), (51, 61)])
def test_ir_near_ink_matches_distance_transform(shape):
    y, x = np.indices(shape)
    for mask in (y < 0, y >= 0, (y == 0) & (x == 0), (y * 19 + x * 23) % 811 == 0):
        for ink in (mask, mask[::-1, ::-1], mask.T, mask[::2, ::2]):
            expected = ndimage.distance_transform_edt(~ink) < 12
            np.testing.assert_array_equal(M._ir_near_ink(ink), expected, strict=True)


def test_ir_shifted_negatives(monkeypatch):
    y, x = np.indices((31, 47))
    ink = (y == 15) & (x == 14)
    valid = x != 3
    noink = valid & ~ink
    pred = x.astype(np.float32)
    q = M.ir_quantise(pred, valid)
    draws = [(0, 0), (1, -15), (-4, 25)]
    negatives = []
    auc_hist = M.auc_hist

    def capture(hp, hn):
        negatives.append(hn)
        return auc_hist(hp, hn)

    monkeypatch.setattr(M, "auc_hist", capture)
    M.ir_truth_score(pred, ink, noink, valid, draws=draws)
    assert len(negatives) == 1 + len(draws)
    for (dy, dx), hist in zip(draws, negatives[1:]):
        # Off-canvas lookups stay eligible, even if the shifted disk extends there.
        ya, xa = y - dy, x - dx
        inside = (0 <= ya) & (ya < 31) & (0 <= xa) & (xa < 47)
        excluded = inside & ((ya - 15) ** 2 + (xa - 14) ** 2 < 12 ** 2)
        np.testing.assert_array_equal(hist, M.hist256(q[noink & ~excluded]))
