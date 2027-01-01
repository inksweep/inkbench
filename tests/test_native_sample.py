"""Nieuwlaar draws once from the union of both classes, in row-major order."""
from weakref import ref

import numpy as np
import pytest

from inkbench import metrics as M


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("max_n", [9, 16, 17])
def test_native_sample_matches_selected_pairs(dtype, max_n):
    # Sixteen labelled pixels in a non-contiguous view, with ties across classes.
    i = np.arange(24).reshape(4, 6)
    ink, noink = (i % 3 == 0)[:, ::-1], (i % 3 == 1)[:, ::-1]
    score = (i % 5).astype(dtype)[:, ::-1]
    selected = np.flatnonzero(ink | noink)
    if len(selected) > max_n:
        selected = np.random.default_rng(12).choice(selected, max_n, replace=False)
    labels, scores = ink.flat[selected], score.flat[selected]
    pos, neg = scores[labels, None], scores[~labels]
    expected = ((pos > neg) + 0.5 * (pos == neg)).mean()
    assert M.auc_nieuwlaar(ink, noink, score, max_n=max_n, seed=12) == expected


def test_native_sample_releases_temporary_arrays_before_ranking(monkeypatch):
    buffers = []
    rank = M.auc_rank

    class Mask(np.ndarray):
        def __or__(self, other):
            sel = super().__or__(other)
            buffers.append(ref(sel))
            return sel

    class Draw:
        def choice(self, n, size, replace):
            idx = np.arange(size)
            buffers.append(ref(idx))
            return idx

    def check_rank(pos, neg):
        assert len(buffers) == 2 and all(r() is None for r in buffers)
        return rank(pos, neg)

    monkeypatch.setattr(np.random, "default_rng", lambda seed: Draw())
    monkeypatch.setattr(M, "auc_rank", check_rank)
    score = np.arange(12, dtype=np.float32)
    ink = (score % 2 == 1).view(Mask)
    assert M.auc_nieuwlaar(ink, ~ink, score, max_n=8) == 10 / 16
