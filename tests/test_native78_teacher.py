"""Conversion of the native 78 keV teacher to the byte classes used for AUC."""
import numpy as np
import pytest

from inkbench.score import _native78_teacher_u8


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native78_teacher_rows(monkeypatch, dtype):
    values = [np.nan, -np.inf, np.inf, -3, 0.5, 1.5, 2.5, 40.5, 127.5, 128.5, 254.5, 255.5, 300]
    teacher = np.resize(np.array(values, dtype=dtype), (1027, 1025))[::-1, ::-1]
    teacher.flags.writeable = False
    expected = np.rint(np.nan_to_num(teacher)).clip(0, 255).astype(np.uint8)

    nan_to_num = np.nan_to_num

    def check_size(block):
        assert block.size <= 1 << 20
        return nan_to_num(block)

    monkeypatch.setattr(np, "nan_to_num", check_size)
    np.testing.assert_array_equal(_native78_teacher_u8(teacher), expected, strict=True)


@pytest.mark.parametrize("shape", [(0, 5), (4, 0), (2, (1 << 20) + 1)])
def test_native78_teacher_empty_or_wide(shape):
    teacher = np.full(shape, 127.5, dtype=np.float32)
    np.testing.assert_array_equal(_native78_teacher_u8(teacher), np.full(shape, 128, dtype=np.uint8), strict=True)
