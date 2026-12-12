import json
from types import SimpleNamespace

import numpy as np
import pytest

from inkbench import refs, score


def _reject_constant(token):
    pytest.fail(f"Nonstandard JSON token: {token}")


def _saved_score(root):
    path = root / "scores" / "hp8" / "fixture.json"
    return json.loads(path.read_text(), parse_constant=_reject_constant)


def test_blank_high_pass_scores_are_null(tmp_path, monkeypatch):
    teacher = np.tile(np.arange(64, dtype=np.uint8), (64, 1))
    segment_refs = SimpleNamespace(
        valid_mid=np.ones(teacher.shape, dtype=bool),
        teacher=lambda *_: teacher,
        labels=lambda *_: None,
    )
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    monkeypatch.setattr(score, "reader_spec", lambda *_: None)
    monkeypatch.setattr(score, "_input", lambda *_: None)
    monkeypatch.setattr(score, "_map", lambda *_: np.zeros_like(teacher))
    monkeypatch.setattr(score, "local_segment", lambda *_: tmp_path)
    monkeypatch.setattr(refs, "SegmentRefs", lambda *_: segment_refs)

    assert score.score_benchmark("hp8", ["fixture"])["fixture"]["hp_exact"] is None
    result = _saved_score(tmp_path)["hp_exact"]
    for field in ("per_segment", "null_max"):
        assert result[field]
        assert all(value is None for value in result[field].values())


def test_mean_uses_only_finite_segment_scores(tmp_path, monkeypatch):
    per_segment = dict(finite=np.float32(0.5), zero=0.0, empty=None,
                       positive=np.float32(np.inf), negative=-np.inf)
    record = dict(per_segment=per_segment, null_max={"finite": np.float32(0.25)}, notes=["kept"])
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    monkeypatch.setattr(score, "reader_spec", lambda *_: None)
    monkeypatch.setattr(score, "local_segment", lambda *_: tmp_path)
    monkeypatch.setitem(score.SCORERS, "hp", lambda *_: ({"hp_exact": record}, {}))

    assert score.score_benchmark("hp8", ["fixture"])["fixture"]["hp_exact"] == 0.25
    result = _saved_score(tmp_path)["hp_exact"]
    assert result["per_segment"] == dict(finite=0.5, zero=0.0, empty=None, positive=None, negative=None)
    assert result["mean"] == 0.25
    assert result["null_max"] == {"finite": 0.25}
    assert result["notes"] == ["kept"]


def test_interrupted_reader_score_preserves_previous_result(tmp_path, monkeypatch):
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    monkeypatch.setattr(score, "reader_spec", lambda *_: None)
    monkeypatch.setattr(score, "local_segment", lambda *_: tmp_path)
    value = 0.5

    def score_fixture(*_):
        return {"hp_exact": {"per_segment": {"finite": value}}}, {}

    monkeypatch.setitem(score.SCORERS, "hp", score_fixture)
    score.score_benchmark("hp8", ["fixture"])
    target = tmp_path / "scores" / "hp8" / "fixture.json"
    previous = target.read_bytes()
    value = 0.75

    write_text = type(target).write_text

    def interrupted_write(path, text, *args, **kwargs):
        if path.name == target.name:
            write_text(path, text[:7])
            raise OSError("interrupted score write")
        return write_text(path, text, *args, **kwargs)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(type(target), "write_text", interrupted_write)
        with pytest.raises(OSError, match="interrupted score write"):
            score.score_benchmark("hp8", ["fixture"])

    assert target.read_bytes() == previous
    assert list(target.parent.iterdir()) == [target]

    assert score.score_benchmark("hp8", ["fixture"]) == {"fixture": {"hp_exact": 0.75}}
    assert _saved_score(tmp_path)["hp_exact"]["mean"] == 0.75
