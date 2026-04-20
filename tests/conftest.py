import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest


@pytest.fixture
def project_root():
    return Path(__file__).parent.parent


@pytest.fixture
def models_dir(project_root):
    return project_root / "models"


@pytest.fixture
def fixtures_dir():
    return Path(__file__).parent / "fixtures"


@pytest.fixture
def default_config():
    from src.core.config import Config
    cfg = Config()
    # Use test-friendly settings
    cfg.video.frame_limit = 5
    cfg.face_enhancement.enabled = False
    cfg.temporal.enabled = False
    return cfg
