import importlib

import pytest


def test_paths_import_anywhere(tmp_path, monkeypatch):
    monkeypatch.setenv("CHESS_AI_ROOT", str(tmp_path))
    import config.paths as paths

    importlib.reload(paths)
    assert paths.PROJECT_ROOT == tmp_path
    monkeypatch.delenv("CHESS_AI_ROOT")
    importlib.reload(paths)


def test_missing_weights_fail_loudly(tmp_path):
    from models.checkpoint import load_model

    with pytest.raises(FileNotFoundError, match="CHESS_AI_MODEL"):
        load_model(tmp_path / "nope.pth")


def test_supervised_checkpoint_loads(supervised_model):
    assert sum(p.numel() for p in supervised_model.parameters()) > 0
