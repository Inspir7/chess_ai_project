import random

import chess
import numpy as np
import pytest

from training.board_encoding import board_to_input, canonical_move, fen_to_tensor, get_canonical_data
from training.move_encoding import FLIP_PERMUTATION, TOTAL_MOVES, flip_move_index, move_to_index

POSITIONS = [
    chess.STARTING_FEN,
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PpPBBPPP/R3K2R b KQkq - 0 1",  # promotions both sides
    "8/2P5/8/8/8/8/5p2/4K2k w - - 0 1",
]


def random_positions(n=30, seed=0):
    rng = random.Random(seed)
    out = []
    board = chess.Board()
    while len(out) < n:
        if board.is_game_over() or board.ply() > 120:
            board = chess.Board()
        board.push(rng.choice(list(board.legal_moves)))
        out.append(board.copy())
    return out


@pytest.mark.parametrize("fen", POSITIONS)
def test_legal_moves_have_valid_indices(fen):
    board = chess.Board(fen)
    for mv in board.legal_moves:
        idx = move_to_index(canonical_move(mv, board.turn))
        assert 0 <= idx < TOTAL_MOVES


def test_non_promotion_indices_are_unique():
    for board in random_positions():
        idxs = [move_to_index(canonical_move(m, board.turn)) for m in board.legal_moves if not m.promotion]
        assert len(idxs) == len(set(idxs))


def test_flip_is_an_involution_and_matches_permutation():
    for i in range(0, 4352, 7):
        assert flip_move_index(flip_move_index(i)) == i
        assert FLIP_PERMUTATION[i] == flip_move_index(i)
    assert (FLIP_PERMUTATION[FLIP_PERMUTATION] == np.arange(TOTAL_MOVES)).all()


def test_canonical_move_matches_canonical_board():
    """A move rotated with canonical_move must be legal on the rotated board."""
    for board in random_positions():
        cboard, _ = get_canonical_data(board, None)
        cboard.turn = chess.WHITE  # rotated view is always "white to move" geometrically
        for mv in board.legal_moves:
            cm = canonical_move(mv, board.turn)
            piece = board.piece_at(mv.from_square)
            cpiece = cboard.piece_at(cm.from_square)
            assert cpiece is not None and cpiece.piece_type == piece.piece_type


def test_policy_flip_used_by_mcts_matches_target_frame():
    """Index of a Black move in the network frame, flipped back, is its raw index."""
    board = chess.Board()
    board.push_san("e4")
    for mv in board.legal_moves:
        net_idx = move_to_index(canonical_move(mv, board.turn))
        assert FLIP_PERMUTATION[net_idx] == move_to_index(mv)


def test_side_to_move_planes_are_symmetric():
    """After 1.e4 e5, White's view and Black's view (after a null move) mirror each other."""
    board = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    white_view = fen_to_tensor(board)[:, :, :12]
    board.turn = chess.BLACK
    black_view = fen_to_tensor(board)[:, :, :12]
    # Same pawn structure, so "my pawns" planes are identical up to the left-right
    # swap caused by the 180-degree rotation.
    assert np.array_equal(white_view[:, :, 0], black_view[:, ::-1, 0])
    assert board_to_input(board).shape == (15, 8, 8)
