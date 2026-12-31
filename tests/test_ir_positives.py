"""The positive class of each IR null draw is the translated ink inside the valid fragment."""
import numpy as np
import pytest

from inkbench import metrics as M


@pytest.mark.parametrize("case", ["padded", "few", "sparse", "extreme"])
def test_shifted_ink_histograms(case, monkeypatch):
    y, x = np.indices((65, 73))
    valid = (x != 12) & (y != 40)
    ink = valid & ((x + y) % 3 == 0)
    draws = [(0, 0), (-1, 4), (3, -7), (-64, -72), (64, 72), (0, 73), (1, -73), (65, 0)] * 4
    if case == "few":
        draws = draws[:3]
    elif case == "sparse":
        ink &= x == 0
    elif case == "extreme":
        draws.extend([(np.int64(2**63 - 1), -2), (3, -(1 << 80))])

    pred = ((x + y) % 4).astype(np.float32)  # many ties, including 0 and 255
    q = M.ir_quantise(pred, valid)
    histograms = []
    auc_hist = M.auc_hist

    def capture(hp, hn):
        histograms.append(hp)
        return auc_hist(hp, hn)

    monkeypatch.setattr(M, "auc_hist", capture)
    result = M.ir_truth_score(pred, ink, valid & ~ink, valid, draws=draws)
    assert result["n_draws"] == len(draws) == len(histograms) - 1
    coords = np.argwhere(ink).tolist()
    for (dy, dx), hp in zip(draws, histograms[1:]):
        # Use Python coordinates to avoid wrapping even for enormous custom translations.
        dy, dx = int(dy), int(dx)
        pixels = [q[i + dy, j + dx] for i, j in coords
                  if 0 <= i + dy < 65 and 0 <= j + dx < 73 and valid[i + dy, j + dx]]
        np.testing.assert_array_equal(hp, M.hist256(np.asarray(pixels, np.uint8)))


def test_ir_padding_respects_validity_and_size():
    q = np.full((41, 57), 255, np.uint8)
    valid = np.zeros_like(q, bool)
    ink = np.ones_like(valid)
    ink[:3] = False
    ink[:, -4:] = False
    draws = [(-4, 6), (0, 0)] * 16
    padded, offsets = M._ir_padded_scores(q, valid, *np.nonzero(ink), draws)
    assert padded.shape == (42, 59)  # only one row above and two columns to the right
    assert np.all(padded == 256)
    assert len(offsets) == ink.sum()
    assert M._ir_padded_scores(q, valid, *np.nonzero(ink), []) is None
    assert M._ir_padded_scores(q, valid, *np.nonzero(valid), draws) is None
    assert M._ir_padded_scores(q, valid, *np.nonzero(ink), draws + [(4096, 4096)]) is None
