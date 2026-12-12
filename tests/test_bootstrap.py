import numpy as np
import pytest

from inkbench import bootstrap as B
from inkbench import metrics as M


def _maps(seed=0, shift=0.0, h=1024, w=1024):
    rng = np.random.default_rng(seed)
    lab = np.zeros((h, w), bool)
    lab[::64, :] = True
    lab = np.roll(lab, 3, 0) | lab
    score = rng.normal(0, 1, (h, w)) + (1.0 + shift) * lab
    q = np.clip((score + 3) / 8 * 255, 0, 255).astype(np.uint8)
    return q, lab, ~lab


def test_block_auc_equals_full_auc():
    q, pos, neg = _maps()
    sb = B.auc_blocks(q, pos, neg)
    assert sb.stat() == pytest.approx(M.auc_u8(q[pos], q[neg]), abs=1e-12)


def test_paired_bootstrap_identical_and_better():
    q, pos, neg = _maps(0)
    a = [B.auc_blocks(q, pos, neg)]
    same = B.paired_bootstrap(a, a, n_boot=200)
    assert same["diff"] == 0 and same["ci95"] == [0.0, 0.0]
    q2, _, _ = _maps(1, shift=1.0)
    better = B.paired_bootstrap([B.auc_blocks(q2, pos, neg)], a, n_boot=200)
    assert better["diff"] > 0 and better["ci95"][0] > 0 and better["p_diff_le_0"] == 0.0


def test_fa_and_hp_block_stats():
    rng = np.random.default_rng(2)
    pos_s = rng.integers(80, 256, (512, 512)).astype(np.uint8)
    blank = rng.integers(0, 200, (512, 512)).astype(np.uint8)
    m = np.ones((512, 512), bool)
    sb = B.fa_blocks(pos_s, m, blank, m)
    fa, _ = M.fa_at_recall(pos_s[m], blank[m])
    assert sb.stat() == pytest.approx(fa, abs=1e-12)
    a = rng.normal(size=(512, 512))
    b = a + rng.normal(size=(512, 512))
    hb = B.hp_blocks(a, b, m)
    assert hb.stat() == pytest.approx(np.corrcoef(a.ravel(), b.ravel())[0, 1], abs=1e-9)


def test_save_roundtrip_and_alignment():
    q, pos, neg = _maps()
    sb = B.auc_blocks(q, pos, neg)
    d = sb.save_dict("p|t")
    back = B.SegBlocks.from_dict({k: np.asarray(v) for k, v in d.items()}, "p|t")
    assert back.kind == "auc" and back.stat() == pytest.approx(sb.stat())
    half = B.SegBlocks("auc", {k: v[::2] for k, v in sb.arrays.items()}, {k: v[::2] for k, v in sb.block_ids.items()})
    r = B.paired_bootstrap([sb], [half], n_boot=50)
    assert r["diff"] == pytest.approx(0.0, abs=1e-12)          # aligned to the common blocks before comparing


def _hp_summary(counts, correlation):
    # Zero means, unit variances and a fixed covariance in each block.
    rows = np.zeros((len(counts), 6))
    rows[:, [0, 3, 4]] = np.asarray(counts)[:, None]
    rows[:, 5] = np.asarray(counts) * correlation
    return B.SegBlocks("hp", {"sums": rows}, {"sums": np.arange(len(counts))})


def test_paired_bootstrap_uses_only_segments_scorable_by_both_readers():
    shared = _hp_summary([600, 600], 0.5)
    valid = _hp_summary([600, 600], 1.0)
    insufficient = _hp_summary([600, 399], 1.0)

    result = B.paired_bootstrap([shared, valid], [shared, insufficient], n_boot=200)
    assert result["stat_a"] == result["stat_b"] == 0.5
    assert result["diff"] == 0.0
    assert result["ci95"] == [0.0, 0.0]
    assert result["n_blocks"] == 2
    assert result["segment_indices"] == [0]

    no_pair = B.paired_bootstrap([valid], [insufficient], n_boot=200)
    assert np.isnan(no_pair["diff"])
    assert no_pair["n_blocks"] == no_pair["n_boot"] == 0


def test_paired_bootstrap_discards_draws_that_cannot_score_all_paired_segments():
    shared = _hp_summary([600, 600], 0.5)
    dense = _hp_summary([600, 600], 1.0)
    uneven = _hp_summary([800, 400], 1.0)

    result = B.paired_bootstrap([shared, dense], [shared, uneven], n_boot=200)
    assert result["stat_a"] == result["stat_b"] == 0.75
    assert result["ci95"] == [0.0, 0.0]
    assert 0 < result["n_boot"] < 200
    assert result["segment_indices"] == [0, 1]

    only_uneven = B.paired_bootstrap([dense], [uneven], n_boot=200)
    assert 0 < only_uneven["n_boot"] < 200
    assert only_uneven["ci95"] == [0.0, 0.0]


def test_auc_counts_shared_spatial_blocks_once():
    q, pos, neg = _maps(h=512, w=512)
    full = B.auc_blocks(q, pos, neg)
    subset = B.SegBlocks(
        "auc",
        {name: rows[:3] for name, rows in full.arrays.items()},
        {name: ids[:3] for name, ids in full.block_ids.items()},
    )
    result = B.paired_bootstrap([full], [subset], n_boot=20)
    assert result["diff"] == 0
    assert result["ci95"] == [0.0, 0.0]
    assert result["n_blocks"] == 3


def test_false_alarm_counts_both_independent_strata():
    q, pos, _ = _maps(h=512, w=512)
    blank_valid = np.ones(q.shape, dtype=bool)
    blank_valid[256:] = False
    blocks = B.fa_blocks(q, pos, q, blank_valid)
    result = B.paired_bootstrap([blocks], [blocks], n_boot=20)
    # The two blank blocks share grid IDs with ink blocks on a different segment.
    assert result["n_blocks"] == 4 + 2


@pytest.mark.parametrize("value", [0.0, 0.1])
@pytest.mark.parametrize("constant_prediction", [True, False])
def test_hp_constant_input_is_unscorable(value, constant_prediction):
    varying = np.tile([-1.0, 1.0], (64, 32))
    constant = np.full_like(varying, value)
    mask = np.ones(varying.shape, dtype=bool)
    pred, key = (constant, varying) if constant_prediction else (varying, constant)
    blocks = B.hp_blocks(pred, key, mask, block=32)
    assert np.isnan(blocks.stat())
    assert np.isnan(blocks.stat({"sums": np.array([0, 1, 1, 2])}))


def test_hp_small_but_nonconstant_maps_keep_their_correlation():
    varying = np.tile([-1e-10, 1e-10], (64, 32))
    mask = np.ones(varying.shape, dtype=bool)
    blocks = B.hp_blocks(varying, -varying, mask, block=32)
    assert blocks.stat() == pytest.approx(-1.0)


def test_hp_bootstrap_drops_constant_draws():
    pred = np.repeat([[0.0, 1.0]], 32, axis=0).repeat(32, axis=1)
    mask = np.ones(pred.shape, dtype=bool)
    blocks = B.hp_blocks(pred, pred, mask, block=32)
    result = B.paired_bootstrap([blocks], [blocks], n_boot=100, seed=0)
    assert result["stat_a"] == 1.0
    assert result["ci95"] == [0.0, 0.0]
    assert 0 < result["n_boot"] < 100


def test_single_reader_interval_uses_fixed_segment_support():
    stable = np.tile([-1.0, 1.0], (32, 32))
    fragile = np.zeros_like(stable)
    fragile[:, 32:] = 1
    mask = np.ones_like(stable, dtype=bool)
    segments = [
        B.hp_blocks(stable, stable, mask, block=32),
        B.hp_blocks(fragile, -fragile, mask, block=32),
    ]
    assert B.bootstrap_ci(segments, n_boot=100) == [0.0, 0.0]

    unscorable = B.hp_blocks(np.full_like(stable, 0.1), stable, mask, block=32)
    assert B.bootstrap_ci([*segments, unscorable], n_boot=100) == [0.0, 0.0]
    assert np.isnan(B.bootstrap_ci([unscorable], n_boot=100)).all()
    assert np.isnan(B.bootstrap_ci(segments, n_boot=0)).all()


@pytest.mark.parametrize("copies", [1, 16, 256, 4096])
def test_repeating_identical_hp_blocks_preserves_nonzero_variance(copies):
    # All blocks are balanced pairs of 1 +/- 2**-17. Binary moments are exact.
    n = 65536
    square = n * (1.0 + 2.0**-34)
    rows = np.tile([n, n, n, square, square, square], (copies, 1))
    blocks = B.SegBlocks("hp", {"sums": rows}, {"sums": np.arange(copies)})
    assert blocks.stat() == pytest.approx(1.0)
    assert blocks.stat({"sums": np.ones(copies)}) == pytest.approx(1.0)
