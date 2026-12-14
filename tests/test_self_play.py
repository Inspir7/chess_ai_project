import chess
import numpy as np
import torch

import training.self_play as sp
from training.board_encoding import board_to_input, canonical_move
from training.move_encoding import move_to_index


def test_black_policy_target_is_in_side_to_move_frame(random_model, monkeypatch):
    """Regression test: Black's policy targets used to be stored in raw coordinates."""
    recorded = []

    class FakeMCTS:
        def __init__(self, *a, **k):
            pass

        def run(self, board, move_number=None):
            mv = next(iter(board.legal_moves))
            recorded.append((board.copy(), mv))
            return {mv: 1.0}

    monkeypatch.setattr(sp, "MCTS", FakeMCTS)
    examples, _, _ = sp.play_episode(random_model, torch.device("cpu"), max_steps=6)

    assert len(examples) == 6
    for (state, pi, _), (board, mv) in zip(examples, recorded):
        assert np.array_equal(state, board_to_input(board))
        assert pi.argmax() == move_to_index(canonical_move(mv, board.turn))


def test_checkmate_gives_true_result(random_model, monkeypatch):
    """Regression test: a `while ... else` overwrote real results with the timeout branch."""
    fools_mate = ["f2f3", "e7e5", "g2g4", "d8h4"]

    class ScriptedMCTS:
        def __init__(self, *a, **k):
            pass

        def run(self, board, move_number=None):
            return {chess.Move.from_uci(fools_mate[board.ply()]): 1.0}

    monkeypatch.setattr(sp, "MCTS", ScriptedMCTS)
    examples, result, ply = sp.play_episode(random_model, torch.device("cpu"), base_temperature=0.0)
    assert result == "0-1" and ply == 4
    values = [v for _, _, v in examples]
    assert values == [-1.0, 1.0, -1.0, 1.0]


def test_frozen_opponent_moves_are_not_recorded(random_model, monkeypatch):
    class FirstMoveMCTS:
        def __init__(self, *a, **k):
            pass

        def run(self, board, move_number=None):
            return {next(iter(board.legal_moves)): 1.0}

    monkeypatch.setattr(sp, "MCTS", FirstMoveMCTS)
    examples, _, ply = sp.play_episode(
        random_model, torch.device("cpu"), frozen_model=random_model, max_steps=10
    )
    assert ply == 10
    assert len(examples) == 5
