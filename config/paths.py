"""Project paths, resolved relative to this file so the code runs on any machine.

Override any of them with environment variables:
  CHESS_AI_ROOT      project root (defaults to the repository folder)
  CHESS_AI_DATA      folder with the SQLite games DB and processed .npy shards
  CHESS_AI_MODEL     model weights the GUI and evaluation scripts load
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("CHESS_AI_ROOT", Path(__file__).resolve().parents[1]))

DATASETS_DIR = Path(os.environ.get("CHESS_AI_DATA", PROJECT_ROOT / "datasets"))
GAMES_DB_PATH = PROJECT_ROOT / "data" / "datachess_games.db"  # written by data/pgn_to_sqlite.py
PROCESSED_DIR = DATASETS_DIR / "processed"

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
TRAINING_DIR = PROJECT_ROOT / "training"
GUI_DIR = PROJECT_ROOT / "gui"
ANALYSIS_DIR = PROJECT_ROOT / "analysis"
LOGS_DIR = TRAINING_DIR / "logs"

RL_DIR = TRAINING_DIR / "rl"
CHECKPOINTS_DIR = RL_DIR / "checkpoints"
SELFPLAY_DIR = RL_DIR / "selfplay_data"

SUPERVISED_MODEL_PATH = TRAINING_DIR / "alpha_zero_supervised.pth"
RL_MODEL_PATH = CHECKPOINTS_DIR / "alpha_zero_rl_checkpoint_final.pth"


def default_model_path() -> Path:
    """Weights used for play: $CHESS_AI_MODEL, else the RL checkpoint, else the supervised model."""
    env = os.environ.get("CHESS_AI_MODEL")
    if env:
        return Path(env)
    for candidate in (RL_MODEL_PATH, MODELS_DIR / RL_MODEL_PATH.name, SUPERVISED_MODEL_PATH):
        if candidate.exists():
            return candidate
    return RL_MODEL_PATH


def ensure_dirs():
    for d in (DATASETS_DIR, PROCESSED_DIR, CHECKPOINTS_DIR, SELFPLAY_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
