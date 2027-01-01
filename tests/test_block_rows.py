import numpy as np
import pytest

from inkbench import bootstrap as B


def test_block_rows_keep_edge_blocks_and_independent_grid():
    score = np.arange(35, dtype=np.uint8).reshape(5, 7)[:, ::-1]
    mask = score % 3 != 0
    mask[:3, :3] = False
    grid = np.ones_like(mask)
    grid[3:, 3:6] = False
    ids, hist = B.hist_blocks(score, mask, block=3)
    np.testing.assert_array_equal(ids, np.arange(6))
    a = score.astype(np.float32)
    b = 2 * a - 10
    hp = B.hp_blocks(a, b, mask, block=3, grid_mask=grid, min_px=2)
    np.testing.assert_array_equal(hp.block_ids["sums"], [0, 1, 2, 3, 5])

    expected = []
    for i, (y, x) in enumerate(np.ndindex(2, 3)):
        area = np.s_[3 * y:3 * y + 3, 3 * x:3 * x + 3]
        m = mask[area]
        np.testing.assert_array_equal(hist[i], np.bincount(score[area][m], minlength=256))
        if grid[area].sum() >= 2:
            p, k = a[area][m], b[area][m]
            expected.append([len(p), p.sum(), k.sum(), p @ p, k @ k, p @ k])
    np.testing.assert_array_equal(hp.arrays["sums"], expected)


@pytest.mark.parametrize("kind", ["hist", "hp"])
def test_dense_bincount_inputs_fit_one_block_row(monkeypatch, kind):
    score = np.ones((17, 13), dtype=np.uint8)
    mask = np.ones_like(score, dtype=bool)
    block = 4
    bincount = np.bincount

    def bounded(values, *args, **kwargs):
        assert values.size <= block * score.shape[1]
        return bincount(values, *args, **kwargs)

    monkeypatch.setattr(np, "bincount", bounded)
    if kind == "hist":
        B.hist_blocks(score, mask, block=block)
    else:
        B.hp_blocks(score, score, mask, block=block, min_px=1)


def test_extra_rows_are_not_silently_ignored():
    mask = np.ones((8, 4), dtype=bool)
    score = np.zeros((9, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="shape"):
        B.hist_blocks(score, mask, block=4)
    with pytest.raises(ValueError, match="shape"):
        B.hp_blocks(score, score, mask, block=4)


@pytest.mark.parametrize("block", [4, B.BLOCK])
def test_empty_selection_can_keep_grid_blocks(block):
    mask = np.zeros((block + 1, 4), dtype=bool)
    score = np.ones_like(mask, dtype=np.float32)
    hp = B.hp_blocks(score, score, mask, block=block, grid_mask=~mask, min_px=4)
    np.testing.assert_array_equal(hp.block_ids["sums"], [0, 1])
    np.testing.assert_array_equal(hp.arrays["sums"], np.zeros((2, 6), np.intp), strict=True)


def test_default_histograms_bound_work_to_one_tile(monkeypatch):
    score = np.arange(513 * 769, dtype=np.uint8).reshape(513, 769)[:, ::-1]
    mask = np.ones_like(score, dtype=bool)
    mask[:256, 256:512] = False
    mask[:256, 512:768] = score[:256, 512:768] > 100
    mask[256:512] = False
    mask[512] = score[512] == 255
    bincount = np.bincount

    def bounded(values, *args, **kwargs):
        assert values.size <= B.BLOCK**2
        return bincount(values, *args, **kwargs)

    monkeypatch.setattr(np, "bincount", bounded)
    ids, hist = B.hist_blocks(score, mask)
    np.testing.assert_array_equal(ids, np.arange(12))
    assert hist.dtype == np.float64
    for i, (y, x) in enumerate(np.ndindex(3, 4)):
        area = np.s_[256 * y:256 * (y + 1), 256 * x:256 * (x + 1)]
        np.testing.assert_array_equal(hist[i], bincount(score[area][mask[area]], minlength=256))


def test_single_column_broadcast_histograms():
    score = np.arange(100, dtype=np.uint8)[:, None]
    mask = score % 3 == 0
    for a, m in [(score, np.broadcast_to(True, mask.shape)), (np.broadcast_to(np.uint8(255), score.shape), mask)]:
        ids, hist = B.hist_blocks(a, m)
        np.testing.assert_array_equal(ids, [0])
        np.testing.assert_array_equal(hist[0], np.bincount(a[m], minlength=256))


def test_default_hp_reductions_fit_one_tile(monkeypatch):
    pred = np.zeros((257, 771), np.float64)[:, ::-1]
    pred[0, :4] = [2**54, 1, -2**54, 1]  # Sequential accumulation leaves one.
    pred[:, 768:] = 2
    key = np.ones_like(pred)
    mask = np.ones_like(pred, dtype=bool)
    mask[:, 256:512] = False
    mask[0, 768:] = False
    grid = np.ones_like(mask)
    grid[:, 512:768] = False
    bincount = np.bincount

    def bounded(values, *args, **kwargs):
        assert values.size <= B.BLOCK**2
        return bincount(values, *args, **kwargs)

    monkeypatch.setattr(np, "bincount", bounded)
    hp = B.hp_blocks(pred, key, mask, grid_mask=grid)
    np.testing.assert_array_equal(hp.block_ids["sums"], [0, 1, 3])
    n, edge = 256**2, 255 * 3
    np.testing.assert_array_equal(hp.arrays["sums"], [
        [n, 1, n, 2.0**109, n, 1],
        [0, 0, 0, 0, 0, 0],
        [edge, 2 * edge, edge, 4 * edge, edge, 2 * edge],
    ])
