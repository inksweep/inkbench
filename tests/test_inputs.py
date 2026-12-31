import numpy as np
import pytest

from inkbench.inputs import _window_sums, pick_crops
from inkbench.predict import ReaderRef, devices


@pytest.mark.parametrize("size, step", [(5, 2), (4, 4), (3, 6)])
def test_window_sums_match_direct_slices(size, step):
    # Strided scores with fractional values, truncated per pixel before summing.
    scores = (np.arange(17 * 39).reshape(17, 39) % 13 - 6) / 2
    scores = scores[::-1, ::2]
    sums, y, x = _window_sums(scores, size, step)
    rows = range(0, scores.shape[0] - size + 1, step)
    cols = range(0, scores.shape[1] - size + 1, step)
    expected = [[scores[i:i + size, j:j + size].astype(np.int64).sum() for j in cols] for i in rows]
    np.testing.assert_array_equal(sums, expected, strict=True)
    np.testing.assert_array_equal(y, np.broadcast_to(np.array(rows)[:, None], sums.shape))
    np.testing.assert_array_equal(x, np.broadcast_to(cols, sums.shape))


@pytest.mark.parametrize("shape, grid", [((4, 9), (0, 3)), ((9, 4), (3, 0)), ((0, 0), (0, 0))])
def test_window_sums_preserve_empty_grid_axes(shape, grid):
    sums, y, x = _window_sums(np.zeros(shape, bool), size=5, step=2)
    assert sums.shape == y.shape == x.shape == grid
    assert sums.dtype == np.int64


def test_pick_crops_at_valid_threshold_breaks_ties_by_position():
    valid = np.zeros((6, 15), bool)
    valid[1:4] = True
    valid[3, -1] = False
    score = np.zeros_like(valid)
    score[1:3, -1] = True
    # x=10 has the best score but only 14/25 valid pixels. All other windows have exactly 15/25.
    assert pick_crops(valid, score, crop=5, step=1) == [[1, 9], [1, 4]]


def test_pick_crops_takes_the_best_two_without_overlap():
    valid = np.ones((6000, 6000), bool)
    score = np.zeros_like(valid)
    score[4000:5000, 4000:5000] = True                     # the best area
    score[0:600, 0:600] = True                             # second best
    crops = pick_crops(valid, score, crop=2048, step=256)
    assert len(crops) == 2
    (y0, x0), (y1, x1) = crops
    assert abs(y0 - y1) >= 2048 or abs(x0 - x1) >= 2048
    assert y0 <= 4000 and y0 + 2048 >= 5000 and x0 <= 4000 and x0 + 2048 >= 5000


def test_pick_crops_respects_the_valid_fraction():
    valid = np.zeros((3000, 3000), bool)
    valid[:, :1000] = True
    assert pick_crops(valid, valid, crop=2048, step=256) == []


def test_reader_ref_parse():
    assert ReaderRef.parse("readerv3") == ReaderRef("readerv3")
    r = ReaderRef.parse("mine=/x/plugin.py:/c/a.pt+/c/b.pt")
    assert r.name == "mine" and r.plugin == "/x/plugin.py" and r.checkpoints == ("/c/a.pt", "/c/b.pt")
    assert ReaderRef.parse("mine=/x/plugin.py").checkpoints == ()


def test_devices(monkeypatch):
    assert devices("0,2") == ["cuda:0", "cuda:2"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,6,7")
    assert devices() == ["cuda:0", "cuda:1", "cuda:2"]          # relative to the visible set
