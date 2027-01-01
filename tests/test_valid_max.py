"""Validity on wide surface volumes, including the smaller final row strip."""

from itertools import pairwise

import numpy as np
import pytest
import zarr

from inkbench import zio


@pytest.mark.parametrize("fmt, shards, stops", [
    (2, None, [12, 23]),
    (3, None, [12, 23]),
    (3, (3, 4, 8), [8, 16, 23]),
])
def test_valid_max_reads_whole_storage_units(monkeypatch, fmt, shards, stops):
    a = np.random.default_rng(1).integers(-4, 2, (3, 9, 23)).astype(np.float32)
    a[:, 0, 0] = [1, 0, np.nan]  # max > 0 differs from any positive sample
    vol = zarr.create_array(store=zarr.storage.MemoryStore(), shape=a.shape, dtype=a.dtype,
                            chunks=(3, 4, 4), shards=shards, zarr_format=fmt)
    vol[:] = a
    # Four rows fit 14 columns. The last row fits in one read.
    monkeypatch.setattr(zio, "_VALID_TILE_BYTES", 3 * 4 * 14 * a.itemsize)
    reads = []
    get = type(vol).__getitem__

    def record(self, key):
        depth, y, x = key
        assert depth == slice(None)
        reads.append((y.start, x.start, min(x.stop, a.shape[2])))
        return get(self, key)

    monkeypatch.setattr(type(vol), "__getitem__", record)
    np.testing.assert_array_equal(zio.valid_max(vol, step=4), a.max(0) > 0, strict=True)
    expected = [(y, start, end) for y in (0, 4) for start, end in pairwise([0, *stops])]
    assert reads == expected + [(8, 0, 23)]


def test_valid_max_oversized_chunk(monkeypatch):
    a = np.arange(-24, 10, dtype=np.int16).reshape(2, 1, 17)
    vol = zarr.create_array(store=zarr.storage.MemoryStore(), shape=a.shape, dtype=a.dtype, chunks=(2, 1, 8))
    vol[:] = a
    monkeypatch.setattr(zio, "_VALID_TILE_BYTES", 1)
    np.testing.assert_array_equal(zio.valid_max(vol), a.max(0) > 0, strict=True)


def test_valid_max_strided_and_empty(monkeypatch):
    a = np.arange(-60, 6, dtype=np.int16).reshape(2, 3, 11)
    a.flags.writeable = False
    monkeypatch.setattr(zio, "_VALID_TILE_BYTES", 20)
    for v in (a[:, ::-1, ::2], a[:, :0], a[:, :, :0]):
        np.testing.assert_array_equal(zio.valid_max(v, step=2), v.max(0) > 0, strict=True)
    with pytest.raises(ValueError):
        zio.valid_max(a[:0, :, :0])
