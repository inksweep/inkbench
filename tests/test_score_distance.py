from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage

from inkbench import refs, score


@pytest.mark.parametrize("radius, compare", [(200, np.greater_equal), (214, np.less_equal)])
def test_distance_mask_matches_full_edt(radius, compare):
    def check(mask):
        expected = compare(ndimage.distance_transform_edt(mask), radius)
        actual = score._distance_mask(mask, radius, compare)
        assert actual.dtype == np.bool_
        np.testing.assert_array_equal(actual, expected)

    # Cross the first strip boundary in both directions, including equality.
    for y in (1024 - radius, 1023 + radius):
        mask = np.ones((2357, 13), bool)
        mask[y, 6] = False
        check(mask)
        check(mask[::-1, ::-1])

    # The first strip is all foreground. The full image has a zero far below it.
    mask = np.ones((2301, 1), bool)
    mask[-1] = False
    check(mask)
    check(~mask)
    check(np.zeros_like(mask))
    wide = np.ones((1, 65537), bool)
    wide[0, 0] = False
    check(wide)  # squaring the largest horizontal offsets would overflow int32
    check(np.random.default_rng(7).random((2473, 319)) > 0.99997)
    for shape in ((1, 431), (2201, 1), (2201, 237)):
        check(np.ones(shape, bool))  # no zero anywhere


def test_near_ink_bounds_transform_size(monkeypatch):
    # Exercise the scorer on an image with ink in every strip.
    ink = np.zeros((3329, 32), bool)
    ink[::13] = True
    labels = {"inklabels": ink, "ink_frac": ink.astype(np.float32)}
    segment = SimpleNamespace(tag="s")
    bench = SimpleNamespace(name="p0841", segs=[segment], protocols=["human_near2mm_exact"])
    monkeypatch.setattr(score, "_input", lambda b, s: s)
    monkeypatch.setattr(score, "_map", lambda inp, spec: ink.astype(np.uint8))
    monkeypatch.setattr(score, "local_segment", lambda s: s)
    ref = SimpleNamespace(valid_mid=np.ones_like(ink), labels=lambda route: labels)
    monkeypatch.setattr(refs, "SegmentRefs", lambda d: ref)
    edt = ndimage.distance_transform_edt
    heights = []

    def track(mask, **kwargs):
        heights.append(len(mask))
        return edt(mask, **kwargs)

    monkeypatch.setattr(ndimage, "distance_transform_edt", track)
    res, _ = score.score_human_map(bench, None)
    assert res["human_near2mm_exact"]["per_segment"]["s"] == 1.0
    assert max(heights) <= 1024 + 2 * 214
