"""A segment's dense arrays should not survive into the next scoring step."""
from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest

from inkbench import refs, score


@pytest.mark.parametrize("calibration", ["label_smoothing_0.5", None])
def test_native78_releases_maps_between_protocols_and_segments(monkeypatch, calibration):
    shape = (128, 129)
    rng = np.random.default_rng(42)
    segment, protocol = [], []
    classes, blocks = score.M.native78_classes, score.auc_blocks

    class Refs:
        def __init__(self, seg):
            self.tag = seg.tag
            self.valid_max = np.ones(shape, bool)
            segment.append(ref(self.valid_max))

        def teacher(self, kind, route):
            assert all(r() is None for r in protocol)
            if self.tag == "partial" and route == "exact":
                raise ValueError("bad mesh")
            if self.tag == "empty":
                return None
            t = rng.random(shape, dtype=np.float32) * 255
            protocol.append(ref(t))
            return t

    def prediction(seg, spec):
        assert all(r() is None for r in segment + protocol)
        if seg.tag == "missing":
            return None
        q = rng.integers(0, 256, shape, dtype=np.uint8)
        segment.append(ref(q))
        return q

    def track_classes(t8, valid):
        ink, noink, lo, hi = classes(t8, valid)
        protocol.extend(ref(a) for a in (t8, ink, noink))
        return ink, noink, lo, hi

    def track_blocks(qb, ink, noink):
        segment.append(ref(qb))
        return blocks(qb, ink, noink)

    monkeypatch.setattr(score, "_input", lambda bench, seg: seg)
    monkeypatch.setattr(score, "_map", prediction)
    monkeypatch.setattr(score, "local_segment", lambda seg: seg)
    monkeypatch.setattr(refs, "SegmentRefs", Refs)
    monkeypatch.setattr(score.M, "native78_classes", track_classes)
    monkeypatch.setattr(score, "auc_blocks", track_blocks)
    tags = ("full", "partial", "missing", "empty", "last")
    bench = SimpleNamespace(protocols=("native78_compat", "native78_exact"),
                            segs=[SimpleNamespace(tag=t) for t in tags])
    res, out = score.score_native78(bench, SimpleNamespace(calibration=calibration))
    assert all(r() is None for r in segment + protocol)
    assert res["native78_exact"]["notes"] == ["partial: bad mesh"]
    assert res["native78_compat"]["notes"] == []
    for proto in bench.protocols:
        expected = ["full", "partial", "last"] if proto == "native78_compat" else ["full", "last"]
        assert list(res[proto]["per_segment"]) == list(res[proto]["misreg_max"]) == expected
        assert [tag for tag, _ in out[proto]] == expected
