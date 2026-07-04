import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cellseg.config import load_class_schema  # noqa: E402


@pytest.fixture(scope="session")
def schema():
    return load_class_schema()


@pytest.fixture()
def flat_image():
    rng = np.random.default_rng(0)
    return rng.normal(120, 5, (128, 512)).clip(0, 255).astype(np.uint8)
