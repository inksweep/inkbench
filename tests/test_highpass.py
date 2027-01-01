import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from inkbench import metrics as M


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.uint8, np.int32])
@pytest.mark.parametrize("sigma", [0, M.HP_SIGMA_PX])
def test_highpass_readonly_views(dtype, sigma):
    rng = np.random.default_rng(123)
    img = rng.integers(0, 255, size=(90, 160)).astype(dtype)[::-1, ::2]
    mask = np.zeros((90, 160), bool)[:, ::2]
    mask[10:40, 20:50] = True
    img.flags.writeable = mask.flags.writeable = False
    w = gaussian_filter(mask.astype(np.float32), sigma)
    expected = img - gaussian_filter(img * mask, sigma) / np.maximum(w, 1e-3)
    actual = M.highpass(img, mask, sigma)
    np.testing.assert_array_equal(actual, expected, strict=True)
    assert not np.shares_memory(img, actual)


def test_highpass_reuses_private_filter_buffers(monkeypatch):
    img = np.ones((24, 32), np.float32)
    mask = np.ones_like(img, bool)
    outputs = []

    def track(a, sigma, **kwargs):
        result = gaussian_filter(a, sigma, **kwargs)
        assert np.shares_memory(result, a)
        assert not np.shares_memory(result, img)
        assert not np.shares_memory(result, mask)
        outputs.append(result)
        return result

    monkeypatch.setattr("scipy.ndimage.gaussian_filter", track)
    hp = M.highpass(img, mask)
    assert any(np.shares_memory(hp, a) for a in outputs)
    np.testing.assert_array_equal(hp, 0)
