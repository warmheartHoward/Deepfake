"""Tests for configuration loading."""
import pytest
from src.core.config import Config


def test_default_config():
    cfg = Config()
    assert cfg.mode == "photo"
    assert cfg.face_swap.model == "inswapper_128"
    assert cfg.face_enhancement.fidelity_weight == 0.7
    assert cfg.temporal.enabled is True
    assert cfg.hardware.device == "cuda"


def test_config_from_yaml(tmp_path):
    yaml_content = """
mode: anime
face_enhancement:
  model: gfpgan
  fidelity_weight: 0.5
video:
  frame_limit: 30
"""
    yaml_path = tmp_path / "test.yaml"
    yaml_path.write_text(yaml_content)

    cfg = Config.from_yaml(str(yaml_path))
    assert cfg.mode == "anime"
    assert cfg.face_enhancement.model == "gfpgan"
    assert cfg.face_enhancement.fidelity_weight == 0.5
    assert cfg.video.frame_limit == 30

    # Defaults still apply for unspecified fields
    assert cfg.face_swap.model == "inswapper_128"
    assert cfg.temporal.enabled is True


def test_config_paths():
    cfg = Config()
    assert "models" in str(cfg.get_models_dir()).lower()
    assert "temp" in str(cfg.get_temp_dir()).lower()
    assert "output" in str(cfg.get_output_dir()).lower()
