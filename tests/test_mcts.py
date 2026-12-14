import chess
import numpy as np
import torch

from training.mcts import MCTS


def test_mcts_returns_legal_distribution(random_model):
    board = chess.Board()
    pi = MCTS(random_model, torch.device("cpu"), simulations=32).run(board)
    assert set(pi) == set(board.legal_moves)
    assert abs(sum(pi.values()) - 1.0) < 1e-5


def test_mcts_finds_mate_in_one_with_random_network(random_model):
    # Back-rank mate: Qd8#. Terminal detection alone should find it.
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1")
    mcts = MCTS(random_model, torch.device("cpu"), simulations=400)
    pi = mcts.run(board)
    assert max(pi, key=pi.get) == chess.Move.from_uci("d1d8")


def test_mcts_finds_mate_in_one_as_black(random_model):
    board = chess.Board("3q2k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1")
    mcts = MCTS(random_model, torch.device("cpu"), simulations=400)
    pi = mcts.run(board)
    assert max(pi, key=pi.get) == chess.Move.from_uci("d8d1")


def test_no_root_noise_by_default(random_model):
    """Play mode must be deterministic: same position, same visit counts."""
    board = chess.Board()
    a = MCTS(random_model, torch.device("cpu"), simulations=48).run(board)
    b = MCTS(random_model, torch.device("cpu"), simulations=48).run(board)
    assert a == b


def test_noise_changes_search_in_self_play_mode(random_model):
    np.random.seed(0)
    board = chess.Board()
    runs = [MCTS(random_model, torch.device("cpu"), simulations=48, add_noise=True).run(board) for _ in range(3)]
    assert runs[0] != runs[1] or runs[1] != runs[2]
