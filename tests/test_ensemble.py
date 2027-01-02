import numpy as np
import pytest

from inkbench import ensemble as E


def test_parse():
    assert E.parse("ens=readerv3,hecate") == ("ens", ["readerv3", "hecate"])
    for bad in ("ens", "ens=readerv3", "=a,b", "ens=a,a", "a=a,b"):
        with pytest.raises(ValueError):
            E.parse(bad)


def test_stretch_z_is_standardised_over_the_valid_pixels():
    rng = np.random.default_rng(0)
    m = rng.integers(0, 256, (200, 300)).astype(np.uint8)
    valid = m > 20
    z = E.stretch_z(m, valid)
    assert z[valid].mean() == pytest.approx(0.0, abs=1e-12) and z[valid].std() == pytest.approx(1.0, abs=1e-9)
    lo, hi = np.percentile(m[valid].astype(np.float64), [1.0, 99.5])
    s = np.clip((m.astype(np.float64) - lo) / (hi - lo), 0, 1)
    assert np.allclose(z, (s - s[valid].mean()) / s[valid].std())


def test_combine_is_the_rescaled_mean_z_score():
    rng = np.random.default_rng(1)
    a = rng.integers(1, 256, (120, 100)).astype(np.uint8)
    b = rng.integers(1, 256, (120, 100)).astype(np.uint8)
    a[:10] = 0
    b[:10] = 0                                                       # invalid in both: stays 0
    out = E.combine([a, b])
    valid = (a > 0) | (b > 0)
    z = (E.stretch_z(a, valid) + E.stretch_z(b, valid)) / 2
    want = (z[valid] - z[valid].min()) / (z[valid].max() - z[valid].min())
    assert out.dtype == np.float32 and np.allclose(out[valid], want, atol=1e-6)
    assert out[valid].min() == 0.0 and out[valid].max() == 1.0 and not out[~valid].any()
    assert E.combine([a[:15], b[:15]]) is None                     # 500 valid pixels: fewer than 1000


def test_combine_of_identical_members_keeps_the_ranking():
    rng = np.random.default_rng(2)
    a = rng.integers(1, 256, (64, 64)).astype(np.uint8)
    out = E.combine([a, a, a])
    order = np.argsort(a.ravel(), kind="stable")
    assert np.all(np.diff(out.ravel()[order]) >= -1e-7)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def test_combine_matches_stacked_mean_on_read_only_views(dtype):
    rng = np.random.default_rng(19)
    data = rng.integers(0, 16, (9, 41, 62), dtype=np.uint8).astype(dtype)
    data[data < 12] = 0
    data[0] = 0
    data[:, :3] = 0
    if dtype != np.uint8:
        data /= 7
    data.setflags(write=False)
    maps = [m[::-1, ::2] for m in data]
    valid = np.any(data[:, ::-1, ::2] > 0, axis=0)

    # Reference the full stack, including zeros where only another member has a score.
    members = []
    for m in maps:
        lo, hi = np.percentile(m[valid].astype(np.float64), [1.0, 99.5])
        s = np.clip((m.astype(np.float64) - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
        z = (s - s[valid].mean()) / max(s[valid].std(), 1e-9)
        np.testing.assert_array_equal(E.stretch_z(m, valid), z, strict=True)
        members.append(z)
    mean = np.mean(members, axis=0)[valid]
    expected = np.zeros(valid.shape, np.float32)
    expected[valid] = (mean - mean.min()) / (mean.max() - mean.min())

    count = int(valid.sum())
    np.testing.assert_array_equal(E.combine(maps, count), expected, strict=True)
    assert E.combine(maps, count + 1) is None


def test_combine_constant_maps():
    a = np.full((40, 25), 7, np.uint8)
    np.testing.assert_array_equal(E.combine([a, a]), np.zeros(a.shape, np.float32), strict=True)


def test_combine_preserves_pixel_order_on_disjoint_maps():
    a = np.array([[0, 255, 0, 31], [17, 0, 0, 0]], np.uint8).T
    b = np.array([[512, 0, 0, 0], [0, 19, 0, 800]], np.uint16).T
    before = a.copy(), b.copy()
    valid = (a > 0) | (b > 0)
    z = (E.stretch_z(a, valid)[valid] + E.stretch_z(b, valid)[valid]) / 2
    expected = np.zeros(valid.shape, np.float32)
    expected[valid] = (z - z.min()) / (z.max() - z.min())

    np.testing.assert_array_equal(E.combine([a, b], min_valid=6), expected, strict=True)
    np.testing.assert_array_equal(a, before[0])
    np.testing.assert_array_equal(b, before[1])
