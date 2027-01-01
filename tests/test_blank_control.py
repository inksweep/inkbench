"""The blank control needs calibrated probabilities, including for percentile interpolation."""
from types import SimpleNamespace

import numpy as np
import pytest

from inkbench import inputs, metrics as M, refs, score


@pytest.mark.parametrize("calibration", ["label_smoothing_0.5", "probability"])
def test_blank_calibrates_only_a_byte_table(monkeypatch, calibration):
    teacher = np.full((60, 160), 20, np.float32)
    q47 = np.zeros(teacher.shape, np.uint8)
    for x, level in ((5, 63), (60, 131), (115, 192)):
        teacher[5:45, x:x + 40] = 254.5
        q47[5:45, x:x + 40] = level
        q47[5:9, x:x + 40] = level + 2
    q53 = np.arange(256, dtype=np.uint8).reshape(8, 32)[:, ::-1]
    valid47 = np.ones_like(teacher, bool)
    valid53 = q53 % 7 != 0
    calibrate = M.nieuwlaar_pred if calibration == "label_smoothing_0.5" else lambda q: q.astype(np.float32) / 255.0
    expected = M.nieuwlaar_fp_control(np.rint(teacher).astype(np.uint8), valid47, calibrate(q47),
                                     valid53, calibrate(q53))
    assert expected["n_components"] == 3
    assert 0 < expected["blank_flagged_valid_frac"] < 1

    maps = {score.W047: q47, score.W053: q53}
    segments = {score.W047: SimpleNamespace(valid_max=valid47, teacher=lambda kind, route: teacher),
                score.W053: SimpleNamespace(valid_max=valid53)}
    monkeypatch.setattr(inputs, "blank_crops", lambda: {})
    monkeypatch.setattr(refs, "SegmentRefs", segments.__getitem__)
    monkeypatch.setattr(score, "local_segment", lambda seg: seg)
    monkeypatch.setattr(score, "_input", lambda bench, seg: seg)
    monkeypatch.setattr(score, "_map", lambda seg, spec: maps[seg])
    original = score._nieuwlaar_scores

    def check_size(q, spec):
        assert q.size <= 256
        return original(q, spec)

    monkeypatch.setattr(score, "_nieuwlaar_scores", check_size)
    bench = SimpleNamespace(protocols=("fa80_nieuwlaar",))
    result, _ = score.score_blank(bench, SimpleNamespace(calibration=calibration))
    assert result["fa80_nieuwlaar"]["detail"] == expected


def test_fp_control_counts_across_label_blocks(monkeypatch):
    # Both components straddle the first 2**20 pixels. Only the 1597-pixel one qualifies.
    teacher = np.zeros((1044, 1024), np.uint8)
    teacher[-40:, :40] = 255
    teacher[-40:, 50:90] = 255
    teacher[-40, :3] = 0
    teacher[-40, 50:54] = 0
    valid = np.ones_like(teacher, bool)
    pred = np.zeros(teacher.shape, np.float32)
    pred[:, :40] = 0.75
    blank = np.array([[0.5, 0.75]])
    bincount = np.bincount

    def bounded_count(values, **kwargs):
        if values.dtype == np.int32:
            assert values.size <= 1 << 20
        return bincount(values, **kwargs)

    monkeypatch.setattr(np, "bincount", bounded_count)
    assert M.nieuwlaar_fp_control(teacher, valid, pred, np.ones_like(blank, bool), blank) == dict(
        theta_star=0.75, component_recall=1., n_components=1, blank_flagged_valid_frac=0.5)


def test_blank_teacher_rounds_in_blocks_without_clipping(monkeypatch):
    # A reversed, read-only canvas with a partial final block.
    teacher = np.zeros((1025, 1024), np.float32)[:, ::-1]
    teacher[-2:, :8] = [np.nan, -1.5, 0.5, 1.5, 2.5, 254.5, 255.5, 257]
    teacher.flags.writeable = False
    expected = np.rint(np.nan_to_num(teacher)).astype(np.uint8)
    original = np.nan_to_num

    def check_size(block):
        assert block.size <= 1 << 20
        return original(block)

    monkeypatch.setattr(np, "nan_to_num", check_size)
    np.testing.assert_array_equal(score._blank_teacher_u8(teacher), expected, strict=True)


@pytest.mark.parametrize("calibration", ["label_smoothing_0.5", "probability"])
@pytest.mark.parametrize("speckles", [False, True])
def test_fp_control_groups_dense_bytes_without_sorting_pixels(monkeypatch, calibration, speckles):
    teacher = np.zeros((1044, 1024), np.uint8)
    teacher[:, :500] = teacher[:, 501:931] = 255
    if speckles:
        # Isolated pixels make a 256-bin table per label too large for one block.
        teacher[:980:2, 934::2] = 255
    # Both small components straddle the block boundary. Only the first qualifies.
    teacher[-40:, 940:980] = teacher[-40:, 982:1022] = 255
    teacher[-40, 940:943] = teacher[-40, 982:986] = 0
    valid = np.ones_like(teacher, bool)
    pred = np.full_like(teacher, 192)[:, ::-1]
    pred[:, :500] = 63
    pred[:, :50] = 65  # P90 interpolates across the lower clipping point.
    pred[:, 940:980] = 131
    pred[:, 982:1022] = 0
    blank = np.arange(256, dtype=np.uint8).reshape(8, 32)
    bv = np.ones_like(blank, bool)
    lut = np.arange(256, dtype=np.uint8)
    lut = M.nieuwlaar_pred(lut) if calibration == "label_smoothing_0.5" else lut.astype(np.float32) / 255
    expected = M.nieuwlaar_fp_control(teacher, valid, lut[pred], bv, lut[blank])
    assert expected["n_components"] == 3
    argsort = np.argsort

    def small_sort(values, **kwargs):
        assert values.size <= 256
        return argsort(values, **kwargs)

    monkeypatch.setattr(np, "argsort", small_sort)
    assert M.nieuwlaar_fp_control(teacher, valid, pred, bv, blank, score_lut=lut) == expected


@pytest.mark.parametrize("calibration", ["label_smoothing_0.5", "probability"])
def test_fp_control_single_component_after_rejected_label(calibration):
    # A 1596-pixel label precedes the one kept component, which has a hole in the valid area.
    teacher = np.full((1051, 1042), 255, np.uint8)
    teacher[:, :42] = 0
    teacher[:40, :40] = 255
    teacher[0, :4] = 0
    valid = np.ones_like(teacher, bool)
    valid[500:525, 500:540] = False
    pred = np.full_like(teacher, 63)[:, ::-1]
    pred[:, :42] = 255
    pred[:105, 42:] = 65  # Exactly 10% of 1,050,000 pixels. P90 crosses the clipping point.
    blank = np.arange(256, dtype=np.uint8).reshape(8, 32)
    bv = np.ones_like(blank, bool)
    lut = np.arange(256, dtype=np.uint8)
    lut = M.nieuwlaar_pred(lut) if calibration == "label_smoothing_0.5" else lut.astype(np.float32) / 255
    expected = M.nieuwlaar_fp_control(teacher, valid, lut[pred], bv, lut[blank])
    assert expected["n_components"] == 1
    assert lut[63] < expected["theta_star"] < lut[65]
    assert M.nieuwlaar_fp_control(teacher, valid, pred, bv, blank, score_lut=lut) == expected


def test_fp_control_weights_valid_pixels_across_blank_blocks(monkeypatch):
    import cv2

    teacher = np.full((40, 40), 255, np.uint8)
    ink = np.full_like(teacher, 128)
    # Each full block spans 511 rows. The middle block is empty and the short tail has three valid pixels.
    blank = np.zeros((1026, 513), np.uint8)[:, ::-1]
    valid = np.zeros_like(blank, bool)[:, ::-1]
    valid[:511] = True
    valid[0, 0] = False
    blank[:250] = 128
    valid[-1, -3:] = True
    blank[-1, -1] = 7
    lut = np.arange(256, dtype=np.float32) / 255
    lut[7] = lut[128]  # The threshold is inclusive, even for non-monotone tables.
    expected = M.nieuwlaar_fp_control(teacher, teacher > 0, lut[ink], valid, lut[blank])
    assert expected["blank_flagged_valid_frac"] == (250 * 513) / (511 * 513 + 2)

    lookup = cv2.LUT
    sizes = []

    def bounded_lookup(values, table):
        if table.dtype == np.uint8:
            sizes.append(values.size)
        return lookup(values, table)

    monkeypatch.setattr(cv2, "LUT", bounded_lookup)
    assert M.nieuwlaar_fp_control(teacher, teacher > 0, ink, valid, blank, score_lut=lut) == expected
    assert len(sizes) > 1 and 0 < min(sizes) <= max(sizes) <= 1 << 18
    valid[:] = False
    result = M.nieuwlaar_fp_control(teacher, teacher > 0, ink, valid, blank, score_lut=lut)
    assert np.isnan(result["blank_flagged_valid_frac"])


def test_fp_control_broadcast_blank_column():
    # Exercise zero row strides on the prediction and the mask independently.
    teacher = np.full((40, 40), 255, np.uint8)
    ink = np.full_like(teacher, 128)
    lut = np.arange(256, dtype=np.float32) / 255
    data = np.zeros((7, 1), np.uint8)
    data[0] = 128
    mask = data > 0
    blank = np.broadcast_to(data[:1], data.shape)
    valid = np.broadcast_to(mask[:1], mask.shape)
    for q, v in ((blank, np.ones_like(mask)), (np.full_like(data, 128), valid)):
        result = M.nieuwlaar_fp_control(teacher, teacher > 0, ink, v, q, score_lut=lut)
        assert result["blank_flagged_valid_frac"] == 1.0


def test_fp_control_only_builds_the_high_class(monkeypatch):
    # P85 exceeds the floor. The invalid high column splits the two qualifying components.
    teacher = np.full((40, 121), 200, np.uint8)
    teacher[:, :81] = 240
    teacher[:, -1] = 0
    valid = np.arange(121) != 40
    pred = np.full(teacher.shape, 0.75, np.float32)
    pred[:, 81:] = 1
    blank = np.array([[0.5, 0.75]], np.float32)
    teacher.flags.writeable = valid.flags.writeable = False

    def unused(*args):
        pytest.fail("the blank control does not need the no-ink mask")

    monkeypatch.setattr(M, "native78_classes", unused)
    assert M.nieuwlaar_fp_control(teacher, valid, pred, np.ones_like(blank, bool), blank) == dict(
        theta_star=0.75, component_recall=1., n_components=2, blank_flagged_valid_frac=0.5)


@pytest.mark.parametrize("pixels", [0, 1596, 1597, 1600])
def test_fp_control_skips_label_histogram_with_at_most_one_foreground_label(monkeypatch, pixels):
    teacher = np.zeros((40, 40), np.uint8)
    teacher.flat[:pixels] = 255
    valid = np.ones_like(teacher, bool)
    scores = np.full(teacher.shape, 0.5, np.float32)
    bincount = np.bincount

    def no_label_counts(values, **kwargs):
        assert values.dtype != np.int32
        return bincount(values, **kwargs)

    monkeypatch.setattr(np, "bincount", no_label_counts)
    result = M.nieuwlaar_fp_control(teacher, valid, scores, valid, scores)
    if pixels < 1597:
        assert result["n_components"] == 0
        assert np.isnan(result["theta_star"])
    else:
        assert result == dict(theta_star=0.5, component_recall=1., n_components=1, blank_flagged_valid_frac=1.)
