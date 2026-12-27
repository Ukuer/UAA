import os
from pathlib import Path

import pytest

from models.backbones import get_identity_encoder
from models.generator import PalmGenerator
from utils.checkpoint import load_module_weights

WEIGHTS = Path(os.environ.get("UAA_WEIGHTS", Path(__file__).resolve().parents[1] / "weights"))


@pytest.mark.parametrize("name,build", [
    ("generator.pth", lambda: PalmGenerator(size=128)),
    ("identity_encoder.pth", get_identity_encoder),
])
def test_weights_load_strictly(name, build):
    path = WEIGHTS / name
    if not path.is_file():
        pytest.skip(f"Optional weight missing: {name}")
    load_module_weights(build(), str(path))
