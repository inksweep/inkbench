"""Human protocols can share one segment's labels, even with other routes in between."""
import json
import weakref
from dataclasses import replace

import numpy as np
import pytest

from inkbench import refs, score
from inkbench.catalog import BENCHMARKS
from inkbench.zio import atomic_savez


@pytest.fixture
def human(monkeypatch, tmp_path):
    q = (np.indices((64, 64)).sum(0) % 2).astype(np.uint8)
    bench = BENCHMARKS["p0841"]
    for seg in bench.segs[:2]:
        d = tmp_path / seg.tag
        d.mkdir()
        (d / "segment.json").write_text(json.dumps({"labels": {"vol": {"date": "test"}}}))
    monkeypatch.setattr(score, "local_segment", lambda s: tmp_path / s.tag)
    monkeypatch.setattr(score, "_input", lambda b, s: s)
    monkeypatch.setattr(score, "_map", lambda inp, spec: q)
    monkeypatch.setattr(refs, "open_array", lambda path: np.ones((1, *q.shape), np.uint8))
    return replace(bench, segs=bench.segs[:2]), q


def test_reuse_by_segment_and_route(human, monkeypatch, tmp_path):
    bench, q = human
    for i, seg in enumerate(bench.segs):
        for j, route in enumerate(("exact", "compat")):
            ink = q == int(i == j)
            atomic_savez(tmp_path / seg.tag / f"labels_{route}.npz", inklabels=ink, ink_frac=ink.astype(np.float32),
                         supervision=np.ones_like(ink), validation=np.ones_like(ink))

    loads, live = [], []
    original = refs.SegmentRefs.labels

    def labels(self, route):
        loads.append((self.dir.name, route))
        result = original(self, route)
        live.extend(weakref.ref(a) for a in result.values())
        return result

    def teacher(self, *args):
        # Both human routes have finished before the first map protocol.
        assert all(ref() is None for ref in live)
        return None

    monkeypatch.setattr(refs.SegmentRefs, "labels", labels)
    monkeypatch.setattr(refs.SegmentRefs, "teacher", teacher)
    report, blocks = score.score_human_map(bench, None)
    tags = [s.tag for s in bench.segs]
    assert loads == [(tag, route) for tag in tags for route in ("exact", "compat")]
    for proto in bench.protocols[:4]:
        assert list(report[proto]["per_segment"].values()) == ([1, 0] if proto.endswith("exact") else [0, 1])
        assert [tag for tag, _ in blocks[proto]] == tags


def test_retry_failed_load_and_skip_missing_labels(human, monkeypatch):
    bench, q = human
    calls = []

    def labels(self, route):
        calls.append(route)
        if route == "compat":
            return None
        if len(calls) == 1:
            raise LookupError("no mesh")
        return {"inklabels": q > 0, "ink_frac": q.astype(np.float32)}

    monkeypatch.setattr(refs.SegmentRefs, "labels", labels)
    report, blocks = score.score_human_map(replace(bench, segs=bench.segs[:1]), None)
    assert calls == ["exact", "compat", "exact"]
    assert report["human_strict_exact"]["notes"] == ["w00: skipped: no mesh"]
    assert report["human_near2mm_exact"]["per_segment"] == {"w00": 1}
    assert not blocks["human_sup_compat"] and not blocks["human_union_compat"]
