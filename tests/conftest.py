import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch.set_num_threads(1)


@pytest.fixture(scope="session")
def random_model():
    from models.AlphaZero import AlphaZeroModel

    torch.manual_seed(0)
    model = AlphaZeroModel()
    model.eval()
    return model


@pytest.fixture(scope="session")
def supervised_model():
    from config.paths import SUPERVISED_MODEL_PATH
    from models.checkpoint import load_model

    if not SUPERVISED_MODEL_PATH.exists():
        pytest.skip("supervised checkpoint not present")
    return load_model(SUPERVISED_MODEL_PATH)
