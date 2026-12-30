"""The two w047 teachers share crop inputs but select different ink pixels."""
from dataclasses import replace

import numpy as np
import pytest

from inkbench import inputs, metrics, predict, refs, score
from inkbench.catalog import BENCHMARKS


@pytest.fixture
def crops(tmp_path, monkeypatch):
    n = 32
    rng = np.random.default_rng(53)
    maps = rng.integers(0, 256, (3, n, n), dtype=np.uint8)
    valid = rng.random(maps.shape) > 0.1
    compat = np.tile(np.arange(n) * 8, (n, 2))
    exact = 255 - compat
    np.save(tmp_path / "ref78_torch_area.npy", compat)
    (tmp_path / "segment.json").write_text("{}")
    records = {tag: dict(segment=tag, voxel_um=9.36,
                         crops=[dict(x0=k * n, y0=0, path=str(i)) for k, i in enumerate(indices)])
               for tag, indices in (("w047", [0, 1]), ("w053", [2]))}
    reads, layers = [], []

    def read(inp, spec, orientation, shape):
        reads.append(inp.surface)
        return maps[int(inp.surface)]

    def layer(path):
        layers.append(path)
        return {14: valid[int(path)]}

    monkeypatch.setattr(score, "CROP", n)
    monkeypatch.setattr(inputs, "blank_crops", lambda: records)
    monkeypatch.setattr(score, "local_segment", lambda seg: tmp_path)
    monkeypatch.setattr(refs, "open_array", lambda path: valid)
    monkeypatch.setattr(refs.SegmentRefs, "teacher", lambda *args: exact)
    monkeypatch.setattr(predict, "score_map", read)
    monkeypatch.setattr(score, "open_array", layer)
    return maps, valid, compat, exact, reads, layers


def test_shared_crops(crops):
    maps, valid, compat, exact, reads, layers = crops
    bench = replace(BENCHMARKS["p0139_blank"], protocols=("fa80_russo", "fa80_exact", "auc78_w047"))
    result, blocks = score.score_blank(bench, None)
    blank = maps[2][valid[2]]
    for proto, ref in (("fa80_russo", compat), ("fa80_exact", exact)):
        pos = valid[:2] & (np.stack(np.split(ref, 2, axis=1)) >= 128)
        fa, threshold = metrics.fa_at_recall(maps[:2][pos], blank)
        assert result[proto] == dict(per_segment={"w053": fa}, threshold=threshold, notes=[])
        tag, sb = blocks[proto][0]
        assert tag == "w053"
        np.testing.assert_array_equal(sb.block_ids["pos"], [0, 10_000_000])
        np.testing.assert_array_equal(sb.block_ids["blank"], [0])
        for i in range(2):
            np.testing.assert_array_equal(sb.arrays["pos"][i], np.bincount(maps[i][pos[i]], minlength=256))
        np.testing.assert_array_equal(sb.arrays["blank"][0], np.bincount(blank, minlength=256))

    masks = np.stack(np.split(compat, 2, axis=1))
    pos, neg = valid[:2] & (masks >= 128), valid[:2] & (masks <= 40)
    assert result["auc78_w047"]["per_segment"]["w047"] == metrics.auc_russo(maps[:2][pos], maps[:2][neg])
    tag, sb = blocks["auc78_w047"][0]
    assert tag == "w047"
    for key, mask in (("pos", pos), ("neg", neg)):
        np.testing.assert_array_equal(sb.block_ids[key], [0, 10_000_000])
        for i in range(2):
            np.testing.assert_array_equal(sb.arrays[key][i], np.bincount(maps[i][mask[i]], minlength=256))
    assert reads == ["0", "1", "2"]
    assert layers == reads


def test_missing_prediction_stops_before_whole_segment(crops, monkeypatch):
    def missing(*args):
        raise FileNotFoundError

    monkeypatch.setattr(predict, "score_map", missing)
    monkeypatch.setattr(score, "_input", lambda *args: pytest.fail("unexpected whole segment"))
    result, blocks = score.score_blank(BENCHMARKS["p0139_blank"], None)
    assert all(r == dict(per_segment={}, notes=[]) for r in result.values())
    assert not any(blocks.values())


def test_exact_route_error_keeps_compat(crops, monkeypatch):
    def unavailable(*args):
        raise LookupError("missing mesh")

    monkeypatch.setattr(refs.SegmentRefs, "teacher", unavailable)
    bench = replace(BENCHMARKS["p0139_blank"], protocols=("fa80_russo", "fa80_exact"))
    result, blocks = score.score_blank(bench, None)
    assert result["fa80_exact"]["notes"] == ["w047: missing mesh"]
    assert not blocks["fa80_exact"]
    assert blocks["fa80_russo"]
