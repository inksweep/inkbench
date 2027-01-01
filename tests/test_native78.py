"""Native 78 keV AUC uses the same score ordering as the float reference, including ties."""
from types import SimpleNamespace

import numpy as np
import pytest

from inkbench import metrics as M, refs, score


def test_nieuwlaar_subsamples_the_combined_selection_before_splitting_classes():
    rng = np.random.default_rng(18)
    q = rng.integers(0, 256, (73, 87), dtype=np.uint8)[:, ::-1]
    labels = rng.integers(0, 3, q.shape)
    ink, noink = labels == 2, labels == 1
    sel = ink | noink
    idx = np.random.default_rng(20260803).choice(sel.sum(), size=317, replace=False)
    y = ink[sel][idx]
    for scores in (q, q + rng.random(q.shape)):
        s = scores[sel][idx]
        assert M.auc_nieuwlaar(ink, noink, scores, max_n=317) == M.auc_rank(s[y], s[~y])
    assert np.isnan(M.auc_nieuwlaar(ink, np.zeros_like(ink), q))


@pytest.mark.parametrize("calibration", ["label_smoothing_0.5", "probability"])
def test_native78_uses_histograms_for_auc_and_controls(monkeypatch, calibration):
    rng = np.random.default_rng(19)
    q = rng.integers(0, 256, (137, 173), dtype=np.uint8)
    teacher = rng.integers(1, 256, q.shape, dtype=np.uint8)
    valid = rng.random(q.shape) > 0.1
    ink, noink, _, _ = M.native78_classes(teacher, valid)
    p = M.nieuwlaar_pred(q) if calibration == "label_smoothing_0.5" else q.astype(np.float32) / 255.0
    expected = M.auc_rank(p[ink], p[noink])
    controls = M.misregistration_auc(p, ink, noink, valid)
    assert all(np.isfinite(v) for v in controls.values())

    bench = SimpleNamespace(protocols=["auc78_exact"], segs=[SimpleNamespace(tag="sample")])
    ref = SimpleNamespace(valid_max=valid, teacher=lambda channel, route: teacher)
    monkeypatch.setattr(refs, "SegmentRefs", lambda path: ref)
    monkeypatch.setattr(score, "local_segment", lambda seg: None)
    monkeypatch.setattr(score, "_input", lambda bench, seg: None)
    monkeypatch.setattr(score, "_map", lambda inp, spec: q)
    monkeypatch.setattr(M, "auc_rank", lambda *args: pytest.fail("unexpected float sort"))
    result, blocks = score.score_native78(bench, SimpleNamespace(calibration=calibration))
    assert result["auc78_exact"]["per_segment"]["sample"] == expected
    assert result["auc78_exact"]["misreg_max"]["sample"] == controls["max"]
    assert blocks["auc78_exact"][0][1].stat() == expected


def test_misregistration_counts_masked_scores_in_bounded_blocks(monkeypatch):
    import cv2

    rng = np.random.default_rng(23)
    shape = (1027, 1031)
    score = rng.integers(0, 9, shape, dtype=np.uint8)[:, ::-1]
    ink = rng.random(shape) < 0.2
    noink = rng.random(shape) < 0.5  # Overlaps count only towards ink.
    valid = rng.random(shape) < 0.9
    expected = M.misregistration_auc(score.astype(np.float32), ink, noink, valid)
    calc_hist = cv2.calcHist
    sizes = []

    def record(images, channels, mask, *args):
        if mask is not None:
            assert mask.shape == images[0].shape
        sizes.append(images[0].size)
        return calc_hist(images, channels, mask, *args)

    monkeypatch.setattr(cv2, "calcHist", record)
    monkeypatch.setattr(M, "auc_any", lambda *args: pytest.fail("unexpected full-class gather"))
    assert M.misregistration_auc(score, ink, noink, valid) == expected
    assert max(sizes) <= 1 << 20
    assert len(sizes) >= 3 * 2


@pytest.mark.parametrize("n", [999, 1000])
def test_misregistration_minimum_applies_after_excluding_ink(n):
    score = np.zeros((50, 50), np.uint8)
    score.flat[:1000] = 255
    ink = score > 0
    noink = np.arange(score.size).reshape(score.shape) < 1000 + n
    result = M.misregistration_auc(score, ink, noink, np.ones_like(ink), shift_px=0)
    if n == 999:
        assert all(np.isnan(v) for v in result.values())
    else:
        assert result["shift_x"] == result["shift_y"] == result["max"] == 1.0


def test_masked_hist_counts_sparse_blocks_and_skips_empty_ones():
    score = np.broadcast_to(np.arange(256, dtype=np.uint8), (8193, 256))
    mask = np.zeros(score.shape, bool)
    mask[4096:, ::97] = True
    np.testing.assert_array_equal(M._masked_hist(score, mask), np.bincount(score[mask], minlength=256))


def test_nieuwlaar_counts_unsampled_union_without_gathering_scores(monkeypatch):
    # Three positives (including both overlaps), two negatives and one unlabelled pixel.
    score = np.array([[7, 2, 8], [7, 1, 5]], np.uint8)[:, ::-1]
    ink = np.array([[1, 0, 0], [1, 0, 1]], bool)
    noink = np.array([[1, 1, 0], [0, 1, 1]], bool)
    score.flags.writeable = ink.flags.writeable = noink.flags.writeable = False
    expected = M.auc_rank(score[ink], score[noink & ~ink])
    monkeypatch.setattr(M, "auc_any", lambda *args: pytest.fail("unexpected full-class gather"))
    assert M.auc_nieuwlaar(ink, noink, score, max_n=5) == expected


def test_nieuwlaar_empty_image():
    mask = np.empty((0, 3), bool)
    assert np.isnan(M.auc_nieuwlaar(mask, mask, np.empty(mask.shape, np.uint8)))
