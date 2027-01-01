"""The high-pass and human scores share predictions, but their full-size intermediates needn't overlap."""
from types import SimpleNamespace
from weakref import ref

import numpy as np

from inkbench import refs, score


def test_hp_releases_maps_between_stages(monkeypatch):
    shape = (128, 128)
    rng = np.random.default_rng(42)
    hp_maps, label_maps = [], []
    hp_score = score.M.hp_score

    class Refs:
        def __init__(self, seg):
            self.valid_mid = np.ones(shape, bool)

        def teacher(self, kind, route):
            teacher = rng.random(shape, dtype=np.float32) * 255
            hp_maps.append(ref(teacher))
            return teacher

        def labels(self, route):
            assert all(r() is None for r in hp_maps)
            frac = (rng.random(shape) > 0.9).astype(np.float32)
            label_maps.append(ref(frac))
            return {"ink_frac": frac}

    def track_hp(key, pred, valid):
        assert all(r() is None for r in hp_maps)
        h = hp_score(key, pred, valid)
        hp_maps.extend(ref(a) for a in (key, valid, h["_hp_pred"], h["_hp_key"], h["_mask"]))
        return h

    def prediction(seg, spec):
        assert all(r() is None for r in label_maps)
        return rng.integers(1, 256, shape, dtype=np.uint8)

    monkeypatch.setattr(score, "_input", lambda bench, seg: seg)
    monkeypatch.setattr(score, "_map", prediction)
    monkeypatch.setattr(score, "local_segment", lambda seg: seg)
    monkeypatch.setattr(score.M, "hp_score", track_hp)
    monkeypatch.setattr(refs, "SegmentRefs", Refs)
    bench = SimpleNamespace(protocols=("hp_exact", "human_near2mm_exact"),
                            segs=[SimpleNamespace(tag=t) for t in ("a", "b")])
    res, blocks = score.score_hp(bench, None)
    for protocol in bench.protocols:
        assert list(res[protocol]["per_segment"]) == ["a", "b"]
        assert [tag for tag, _ in blocks[protocol]] == ["a", "b"]
