"""Loading model weights from the different checkpoint formats used in this project."""
from pathlib import Path

import torch

from models.AlphaZero import AlphaZeroModel


def load_model(path, device="cpu") -> AlphaZeroModel:
    """Load an AlphaZeroModel from `path` and put it in eval mode.

    Accepts a raw state_dict or a dict with a "model_state_dict" key.
    Raises FileNotFoundError with a clear message if the file is missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model weights not found at {path}. "
            "Put a checkpoint there or set CHESS_AI_MODEL to its path."
        )
    checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    model = AlphaZeroModel().to(device)
    model.load_state_dict(checkpoint)
    model.eval()
    return model
