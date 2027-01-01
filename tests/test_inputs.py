import numpy as np

from inkbench.inputs import pick_crops
from inkbench.predict import ReaderRef, devices


def test_pick_crops_takes_the_best_two_without_overlap():
    valid = np.ones((6000, 6000), bool)
    score = np.zeros_like(valid)
    score[4000:5000, 4000:5000] = True                     # the best area
    score[0:600, 0:600] = True                             # second best
    crops = pick_crops(valid, score, crop=2048, step=256)
    assert len(crops) == 2
    (y0, x0), (y1, x1) = crops
    assert abs(y0 - y1) >= 2048 or abs(x0 - x1) >= 2048
    assert y0 <= 4000 and y0 + 2048 >= 5000 and x0 <= 4000 and x0 + 2048 >= 5000


def test_pick_crops_respects_the_valid_fraction():
    valid = np.zeros((3000, 3000), bool)
    valid[:, :1000] = True
    assert pick_crops(valid, valid, crop=2048, step=256) == []


def test_reader_ref_parse():
    assert ReaderRef.parse("readerv3") == ReaderRef("readerv3")
    r = ReaderRef.parse("mine=/x/plugin.py:/c/a.pt+/c/b.pt")
    assert r.name == "mine" and r.plugin == "/x/plugin.py" and r.checkpoints == ("/c/a.pt", "/c/b.pt")
    assert ReaderRef.parse("mine=/x/plugin.py").checkpoints == ()


def test_devices(monkeypatch):
    assert devices("0,2") == ["cuda:0", "cuda:2"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,6,7")
    assert devices() == ["cuda:0", "cuda:1", "cuda:2"]          # relative to the visible set


def test_blank_crops_releases_buffers_between_stages(tmp_path, monkeypatch):
    import json
    import weakref

    from inkbench import inputs

    for seg in (inputs.W047, inputs.W053):
        d = tmp_path / seg.tag
        d.mkdir()
        meta = {"sv_voxel_um": 9, "teachers": {"78kev": {"file": "teacher.tif"}}}
        (d / "segment.json").write_text(json.dumps(meta))

    buffers = []

    def resize(teacher, shape):
        ref = np.full(shape, 128, np.float32)
        buffers.extend([weakref.ref(teacher), weakref.ref(ref)])
        return ref

    def pick(valid, score):
        assert all(buf() is None for buf in buffers)  # teacher and resized reference
        buffers.extend([weakref.ref(valid), weakref.ref(score)])
        return [[0, 0], [0, 4]]

    class Volume:
        shape = (16, 4, 8)

        def __getitem__(self, key):
            if key == 14:
                return np.ones(self.shape[1:], np.uint8)
            assert all(buf() is None for buf in buffers)  # masks and any previous crop
            crop = np.ones((16, 4, 4), np.uint8)
            buffers.append(weakref.ref(crop))
            return crop

    monkeypatch.setattr(inputs, "local_segment", lambda seg: tmp_path / seg.tag)
    monkeypatch.setattr(inputs, "open_array", lambda path: Volume())
    monkeypatch.setattr(inputs, "read_image", lambda path: np.zeros((8, 16), np.uint8))
    monkeypatch.setattr(inputs, "area_resize_torch", resize)
    monkeypatch.setattr(inputs, "pick_crops", pick)
    monkeypatch.setattr(inputs, "CROP", 4)
    records = inputs.blank_crops()
    assert [len(rec["crops"]) for rec in records.values()] == [2, 2]
