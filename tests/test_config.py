import pytest

from cellseg import CONFIG_ROOT
from cellseg.config import config_diff, load_config
from cellseg.config.loader import ConfigError


def test_three_tier_inheritance():
    cfg = load_config(CONFIG_ROOT / "experiments" / "exp_0001_baseline_m2.yaml")
    assert len(cfg["_meta"]["chain"]) == 3
    assert cfg.get_path("optim.lr") == 5.0e-4          # 실험 계층
    assert cfg.get_path("loss.tversky_beta") == 0.7    # 프리셋 계층
    assert cfg.get_path("stage2.tile_size") == 1024    # 시스템 계층


def test_config_diff():
    base = load_config(CONFIG_ROOT / "system_default.yaml")
    exp = load_config(CONFIG_ROOT / "experiments" / "exp_0001_baseline_m2.yaml")
    d = config_diff(base, exp)
    assert "optim.lr" in d
    assert d["optim.lr"] == (1.0e-3, 5.0e-4)


def test_validation_rejects_bad_values(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("optim: {lr: 5.0}\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)


def test_validation_rejects_overlap_dependency(tmp_path):
    bad = tmp_path / "bad2.yaml"
    bad.write_text("stage2: {tile_size: 256, tile_overlap: 200}\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)


def test_schema_heads(schema):
    assert schema.heads() == {"electrode": 9, "insulation": 4, "tab": 4}
    assert schema.roi_index("tab") == 3
    assert schema.defect_index("electrode", "pin_hole") == 1
    assert schema.size_bin_of(7) == "2-10px"
    assert schema.size_bin_of(500) == "100-1000px"
    assert schema.size_bin_of(1) is None
    assert "no_tab" in schema.structural_defects["tab"]
