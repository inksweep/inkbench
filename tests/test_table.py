"""The table logic on hand-made score files (no data, no inksweep)."""
import json
from pathlib import Path

import pytest

from inkbench import score, table


def test_leak_cell():
    s = {"a": {"trained_on": {"w00": "unknown", "ag896": "yes", "ag405": "no"}}}
    assert table.leak_cell(s, ["a"]) == "ag896,w00?"
    assert table.leak_cell({"a": {"trained_on": {"x": "no"}}}, ["a"]) == "no"
    assert table.leak_cell({"a": {"trained_on": {"x": "n/a"}}}, ["a"]) == "n/a"
    assert table.leak_cell({"a": {"trained_on": {}}}, ["a"]) == "no"


def _put(root, bench, reader, proto, per_segment):
    p = root / "scores" / bench / f"{reader}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    s = json.loads(p.read_text()) if p.is_file() else {}
    s[proto] = {"per_segment": per_segment}
    p.write_text(json.dumps(s))


def test_reproduction_verdicts(tmp_path, monkeypatch):
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    _put(tmp_path, "p0139_blank", "readerv3", "fa80_russo", {"w053": 0.0545 + 0.001})
    _put(tmp_path, "p0139_blank", "readerv2", "fa80_russo", {"w053": 0.0925 + 0.02})
    _put(tmp_path, "p0139_blank", "hecate", "fa80_russo", {"w053": 0.5765 - 0.05})
    _put(tmp_path, "p0139_blank", "readerv3", "auc78_w047", {"w047": 0.9298 + 0.05})
    _put(tmp_path, "p0841", "readerv2", "human_union_compat", {"w00": 0.832, "ag896": 0.8387})   # one segment short
    _put(tmp_path, "p0841", "dnative", "human_union_compat", {"w00": 0.8287, "ag896": 0.8256, "ag405": 0.7454})
    rows = {(r["benchmark"], r["protocol"], r["reader"]): r for r in table.reproduction()}
    assert len(rows) == 44
    assert rows["p0139_blank", "fa80_russo", "readerv3"]["verdict"] == "PASS"
    assert rows["p0139_blank", "fa80_russo", "readerv2"]["verdict"] == "WARN"
    assert rows["p0139_blank", "fa80_russo", "hecate"]["verdict"] == "INFO"            # an "approx" row
    assert rows["p0139_blank", "auc78_w047", "readerv3"]["verdict"] == "FAIL"
    assert rows["p0139_blank", "auc78_w047", "readerv2"]["verdict"] == "missing"
    assert rows["p0841", "human_union_compat", "readerv2"]["verdict"] == "missing"
    r = rows["p0841", "human_union_compat", "dnative"]
    assert r["verdict"] == "PASS" and r["delta"] == 0.0 and r["worst_segment_delta"] == 0.0
    counts = table.verdict_counts(list(rows.values()))
    assert counts == {"PASS": 2, "WARN": 1, "FAIL": 1, "INFO": 1, "missing": 39, "n/a": 0}
    text = table.render_reproduction()
    assert "| p0139_blank | auc78_w047 | readerv3 | 0.9298 | 0.9798 | 0.0500 | FAIL |" in text
    assert json.loads((tmp_path / "REPRODUCTION.json").read_text())["counts"] == counts


@pytest.mark.parametrize("name", ["_external", "_EXTERNAL"])
def test_published_map_scores_with_legacy_filename(tmp_path, monkeypatch, name):
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    _put(tmp_path, "p1447", "readerv3", "hf_mask", {"w058": 0.9})
    _put(tmp_path, "p1447", name, "hf_mask", {"w058": 0.5})
    legacy = tmp_path / "scores/p1447" / f"{name}.json"
    before = legacy.read_bytes()
    aliases = legacy.with_name("_external.json").exists()
    assert "Published map files scored directly" not in table.render(n_boot=10)

    monkeypatch.setattr(score, "available_readers", lambda: [])
    monkeypatch.setattr(score, "score_external", lambda _: {"ext:predictions/v8in.png": {"w058": 0.8}})
    score.score_benchmark("p1447")
    text = table.render(n_boot=10)
    assert "Published map files scored directly: ext:predictions/v8in.png" in text
    assert "| _EXTERNAL |" not in text
    if not aliases:
        assert legacy.read_bytes() == before


def test_published_scores_without_readers(tmp_path, monkeypatch):
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    external = tmp_path / "scores/p1447/_external.json"
    external.parent.mkdir(parents=True)
    external.write_text(json.dumps({"ext:predictions/v8in.png": {"w058": None, "w060": 1.0}}))

    text = table.render(n_boot=10)
    assert "## p1447" in text
    assert "Published map files scored directly: ext:predictions/v8in.png: w058 -, w060 1.000" in text
    assert "\n| reader |" not in text


def test_interrupted_published_score_and_retry(tmp_path, monkeypatch):
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    monkeypatch.setattr(score, "available_readers", lambda: [])
    maps = {"ext:predictions/v8in.png": {"w058": 0.75, "w060": 1.0}}
    monkeypatch.setattr(score, "score_external", lambda _: maps)
    score.score_benchmark("p1447")
    external = tmp_path / "scores/p1447/_external.json"
    previous = external.read_bytes()
    maps["ext:predictions/v8in.png"]["w058"] = float("nan")
    write = Path.write_text

    def fail(path, text, *args, **kwargs):
        write(path, text[:7], *args, **kwargs)
        raise OSError("short write")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", fail)
        with pytest.raises(OSError, match="short write"):
            score.score_benchmark("p1447")
    assert external.read_bytes() == previous
    assert list(external.parent.iterdir()) == [external]

    score.score_benchmark("p1447")
    assert json.loads(external.read_text()) == {"ext:predictions/v8in.png": {"w058": None, "w060": 1.0}}
    maps.clear()
    score.score_benchmark("p1447")
    assert not external.exists()
    maps["ext:predictions/v8in.png"] = {"w058": 0.8}
    score.score_benchmark("p1447")
    assert json.loads(external.read_text()) == maps


@pytest.mark.parametrize("before", [b'{"hf_mask": {}}', b'{"ext:truncated', b'["ext:not-a-score"]'])
def test_no_published_maps_preserves_unrelated_files(tmp_path, monkeypatch, before):
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    monkeypatch.setattr(score, "available_readers", lambda: [])
    monkeypatch.setattr(score, "score_external", lambda _: {})
    legacy = tmp_path / "scores/p1447/_external.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(before)
    score.score_benchmark("p1447")
    assert legacy.read_bytes() == before
