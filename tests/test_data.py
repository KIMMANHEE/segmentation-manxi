import numpy as np
import pytest

from cellseg.data import (Augmenter, CopyPasteSynthesizer, DefectCropSampler,
                          load_image, save_image)
from cellseg.data.dataset import DatasetItem, DatasetManager, lot_based_split
from cellseg.data.image_io import (ImageIntegrityError, parse_filename_meta,
                                   to_uint8, verify_integrity)
from cellseg.data.simulate import CellSimulator
from cellseg.data.sources import FolderWatchSource, ListSource
from cellseg.data.synthesis import ParametricDefectGenerator


def test_image_roundtrip(tmp_path, flat_image):
    p = tmp_path / "a.png"
    save_image(flat_image, p)
    loaded = load_image(p)
    assert np.array_equal(loaded, flat_image)


def test_raw_load(tmp_path):
    arr = np.arange(200, dtype=np.uint8).reshape(10, 20)
    p = tmp_path / "img.raw"
    arr.tofile(p)
    loaded = load_image(p, raw_width=20, raw_height=10)
    assert np.array_equal(loaded, arr)
    with pytest.raises(ImageIntegrityError):
        load_image(p, raw_width=21, raw_height=10)


def test_16bit_lut():
    arr16 = np.array([[0, 65535]], dtype=np.uint16)
    out = to_uint8(arr16)
    assert out.dtype == np.uint8
    assert out[0, 0] == 0 and out[0, 1] == 255


def test_integrity_check(flat_image):
    verify_integrity(flat_image, expected_width=512, expected_height=128)
    with pytest.raises(ImageIntegrityError):
        verify_integrity(flat_image, expected_width=16384)


def test_filename_meta():
    pattern = r'(?P<line>[A-Za-z0-9]+)_(?P<lot>[A-Za-z0-9-]+)_(?P<cell_id>[A-Za-z0-9-]+)_(?P<captured_at>\d{14})'
    meta = parse_filename_meta("L1_LOT-42_C001_20260704120000.png", pattern)
    assert meta == {"line": "L1", "lot": "LOT-42", "cell_id": "C001",
                    "captured_at": "20260704120000"}


def test_lot_based_split_no_leakage():
    items = [DatasetItem(f"im{i}", f"/x/{i}.png", lot=f"lot{i % 6}") for i in range(60)]
    split = lot_based_split(items, seed=1)
    lots = {k: {it.lot for it in v} for k, v in split.items()}
    assert not (lots["train"] & lots["test"])
    assert not (lots["train"] & lots["val"])
    assert sum(len(v) for v in split.values()) == 60


def test_dataset_versioning(tmp_path):
    dm = DatasetManager(tmp_path)
    items = [DatasetItem(f"im{i}", f"/x/{i}.png", lot=f"lot{i % 4}") for i in range(12)]
    m1 = dm.create_version("ds", items)
    m2 = dm.create_version("ds", items[:8])
    assert (m1["version"], m2["version"]) == (1, 2)
    assert dm.latest_version("ds") == 2
    loaded = dm.load_version("ds", 1)
    assert loaded["manifest_hash"] == m1["manifest_hash"]


def test_sampler_defect_centered():
    gen = ParametricDefectGenerator(0)
    img = np.full((256, 512), 128, np.uint8)
    lbl = np.zeros((256, 512), np.int64)
    img, lbl = gen.add_pinhole(img, lbl, 1, center=(100, 300))
    sampler = DefectCropSampler({"a": img}, {"a": lbl}, crop_size=64,
                                defect_crop_ratio=1.0, jitter_px=8, seed=0)
    assert len(sampler.instances) == 1
    for _ in range(5):
        _, lc = sampler.sample()
        assert (lc > 0).any()  # 결함 중심 crop이므로 결함 포함


def test_augmenter_label_alignment():
    img = np.full((64, 64), 100, np.uint8)
    lbl = np.zeros((64, 64), np.int64)
    lbl[30:34, 30:34] = 1
    aug = Augmenter({"hflip_prob": 1.0}, seed=0)
    ia, la = aug(img, lbl)
    assert la.sum() == lbl.sum()  # 기하 변환에서 라벨 보존
    assert la[30:34, 30:34].sum() == 16  # hflip 대칭 위치


def test_copy_paste():
    gen = ParametricDefectGenerator(0)
    img = np.full((128, 128), 128, np.uint8)
    lbl = np.zeros((128, 128), np.int64)
    img, lbl = gen.add_pinhole(img, lbl, 2, center=(64, 64), radius_range=(2, 3))
    cp = CopyPasteSynthesizer(prob=1.0, seed=0)
    assert cp.add_to_bank(img, lbl) == 1
    clean = np.full((128, 128), 128, np.uint8)
    empty = np.zeros((128, 128), np.int64)
    _, lbl2 = cp(clean, empty)
    assert (lbl2 == 2).any()  # 결함이 합성됨


def test_list_source(tmp_path, flat_image):
    for i in range(3):
        save_image(flat_image, tmp_path / f"im{i}.png")
    src = ListSource(folder=tmp_path)
    items = list(src)
    assert len(items) == 3
    assert items[0][0] == "im0"


def test_folder_watch_source(tmp_path, flat_image):
    save_image(flat_image, tmp_path / "pre.png")
    src = FolderWatchSource(tmp_path, poll_interval=0.01, stop_after_idle=0.3)
    got = [image_id for image_id, _ in src]
    assert "pre" in got


def test_simulator_structure():
    sim = CellSimulator(512, 96, seed=0)
    cell = sim.generate("t", defect_spec={"electrode": [("pinhole", 2)]})
    assert set(np.unique(cell.roi_label)) == {0, 1, 2, 3}
    assert (cell.defect_labels["electrode"] > 0).any()
    # 결함 라벨은 ROI 내부에만 존재 (LBL-10 규칙)
    assert not (cell.defect_labels["electrode"][cell.roi_label != 1] > 0).any()
    no_tab = sim.generate("t2", tab_mode="no_tab")
    assert no_tab.structural_defects == ["no_tab"]
    assert not (no_tab.roi_label == 3).any()
