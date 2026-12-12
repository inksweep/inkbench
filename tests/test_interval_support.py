import json

import numpy as np
import pytest

from inkbench import table
from inkbench.bootstrap import hp_blocks
from inkbench.metrics import hp_score


def test_hp_table_labels_interval_with_its_block_mean(tmp_path, monkeypatch):
    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    # The rightmost block has 384 valid pixels, below the 500-pixel cutoff.
    key = np.tile(np.where(np.arange(128) % 2, 0.8, 0.2)[:, None], (1, 259))
    valid = np.ones_like(key, dtype=bool)
    pred = np.zeros_like(key)
    pred[:, :12] = key[:, :12]
    pred[:, 256:] = 1 - key[:, 256:]
    result = hp_score(key, pred, valid)
    block = hp_blocks(result["_hp_pred"], result["_hp_key"], result["_mask"], grid_mask=valid)
    assert result["px"] == 1920
    assert block.arrays["sums"][:, 0].tolist() == [1536]
    assert result["hp_r"] == pytest.approx(0.6, abs=0.01)
    assert block.stat() == pytest.approx(1.0)

    score = tmp_path / "scores" / "hp8" / "candidate.json"
    score.parent.mkdir(parents=True)
    score.write_text(json.dumps({"hp_exact": {"mean": result["hp_r"]}}))
    archive = tmp_path / "blocks" / "hp8" / "candidate.npz"
    archive.parent.mkdir(parents=True)
    np.savez(archive, **block.save_dict("hp_exact|segment"))
    report = table.render(n_boot=5)
    assert f"{result['hp_r']:.3f} (block mean 1.000 [1.000, 1.000])" in report

    archive.unlink()
    report = table.render(n_boot=5)
    assert f"| candidate | {result['hp_r']:.3f} [-, -] |" in report


def test_auc_table_labels_interval_with_its_block_mean(tmp_path, monkeypatch):
    from inkbench.bootstrap import auc_blocks
    from inkbench.metrics import auc_tauil

    monkeypatch.setenv("INKBENCH_RESULTS", str(tmp_path))
    labels = np.tile(np.arange(128)[:, None] % 2 == 0, (1, 259))
    valid = np.zeros_like(labels)
    valid[:, :12] = True
    valid[:, 256:] = True
    prediction = np.where(labels, 255, 0).astype(np.uint8)
    prediction[:, 256:] = 255 - prediction[:, 256:]
    pos, neg = labels & valid, ~labels & valid
    score = auc_tauil(prediction[pos], prediction[neg])
    blocks = auc_blocks(prediction, pos, neg)
    assert score == pytest.approx(0.64)
    assert blocks.stat() == pytest.approx(1.0)

    summary = tmp_path / "scores" / "p1447" / "candidate.json"
    summary.parent.mkdir(parents=True)
    summary.write_text(json.dumps({
        "hf_mask": {"mean": score},
        "hf_mask_edge200": {"mean": 0.75},
    }))
    archive = tmp_path / "blocks" / "p1447" / "candidate.npz"
    archive.parent.mkdir(parents=True)
    np.savez(archive, **blocks.save_dict("hf_mask|segment"))

    report = table.render(n_boot=5)
    assert "| candidate | 0.640 (block mean 1.000 [1.000, 1.000]) | 0.750 [-, -] |" in report
    assert "| candidate | 0.640 [-, -] | 0.750 [-, -] |" in table.render(n_boot=0)
