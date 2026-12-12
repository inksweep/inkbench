"""The table logic on hand-made score files (no data, no inksweep)."""
import json

from inkbench import table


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


def _reject_constant(token):
    raise ValueError(f"invalid JSON constant {token}")


def test_reproduction_exports_unavailable_scores(tmp_path, monkeypatch):
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    benchmark = "p1447"
    tags = [seg.tag for seg in table.BENCHMARKS[benchmark].segs]
    reader = "ext:predictions/v8in.png"
    external = tmp_path / "scores" / benchmark / "_external.json"
    external.parent.mkdir(parents=True)
    _put(tmp_path, "p0139_blank", "readerv3", "fa80_russo", {"w053": float("-inf")})

    for values, expected_mean, expected_worst in (
        ([float("nan"), float("nan")], None, None),
        ([0.9, float("inf")], None, abs(0.9 - 0.862)),
        ([0.862, 0.810], (0.862 + 0.810) / 2, 0.0),
    ):
        external.write_text(json.dumps({reader: dict(zip(tags, values))}))
        for render in (table.render_reproduction, table.render):
            render()
            saved = json.loads((tmp_path / "REPRODUCTION.json").read_text(), parse_constant=_reject_constant)
            row = next(row for row in saved["rows"] if row["reader"] == reader)
            assert row["ours"] == expected_mean
            assert row["delta"] == (None if expected_mean is None else 0.0)
            assert row["worst_segment_delta"] == expected_worst
            assert (row["verdict"] == "missing") == (expected_mean is None)
            scalar = next(row for row in saved["rows"]
                          if (row["benchmark"], row["reader"], row["protocol"])
                          == ("p0139_blank", "readerv3", "fa80_russo"))
            assert scalar["ours"] is None and scalar["delta"] is None
            assert scalar["verdict"] == "missing"


def test_saved_comparison_json_handles_unavailable_statistics(tmp_path, monkeypatch):
    import numpy as np

    from inkbench.bootstrap import hp_blocks

    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    key = np.tile([-1.0, 1.0], (32, 16))
    full_mask = np.ones_like(key, dtype=bool)
    half_mask = np.indices(key.shape)[0] < 16
    blocks = tmp_path / "blocks" / "hp8"
    blocks.mkdir(parents=True)
    for reader, pred in (("candidate", key), ("reference", -key)):
        scores = {"short": 0.5, "full": 0.5}
        _put(tmp_path, "hp8", reader, "hp_exact", scores)
        _put(tmp_path, "hp8", reader, "human_near2mm_exact", scores)
        short = hp_blocks(pred, key, half_mask, block=32)
        full = hp_blocks(pred, key, full_mask, block=32)
        np.savez_compressed(
            blocks / f"{reader}.npz",
            **short.save_dict("hp_exact|short"),
            **full.save_dict("human_near2mm_exact|full"),
        )

    for draws in (20, 0):
        report = table.render("reference", n_boot=draws)
        saved = tmp_path / "COMPARISONS.json"
        rows = {r["protocol"]: r for r in json.loads(saved.read_text(), parse_constant=_reject_constant)}
        unavailable = rows["hp_exact"]
        for field in ("stat_a", "stat_b", "diff", "p_diff_le_0", "sd", "mde_80pct"):
            assert unavailable[field] is None
        assert unavailable["ci95"] == [None, None]
        assert unavailable["n_boot"] == 0
        assert unavailable["significant_better"] is False
        valid = rows["human_near2mm_exact"]
        assert valid["diff"] == 2.0
        assert valid["ci95"] == ([2.0, 2.0] if draws else [None, None])
        assert valid["n_boot"] == draws
        assert valid["significant_better"] is bool(draws)
        assert "[-, -]" in report


def test_table_uses_missing_cells_for_legacy_nonfinite_scores(tmp_path, monkeypatch):
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    scores = tmp_path / "scores" / "p1447"
    scores.mkdir(parents=True)
    (scores / "candidate.json").write_text(json.dumps({
        "hf_mask": {"mean": float("-inf")},
        "hf_mask_edge200": {"mean": 0.75},
    }))
    (scores / "_external.json").write_text(json.dumps({
        "ext:fixture": {"nan": float("nan"), "pos": float("inf"), "neg": float("-inf"), "finite": 0.0},
    }))
    (scores / "overflow.json").write_text('{"hf_mask": {"mean": 1e400, "per_segment": {"w058": -1e400}}}')
    report = table.render(n_boot=5)
    assert "| overflow | - | - | no |" in report
    assert "| candidate | - | 0.750 [-, -] | no |" in report
    assert "ext:fixture: nan -, pos -, neg -, finite 0.000" in report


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
