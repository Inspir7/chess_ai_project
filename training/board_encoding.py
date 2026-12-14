"""Board -> network input encoding, shared by data generation, self-play, MCTS and the GUI.

The network always sees the position from the side to move. When Black is to move,
the board is rotated 180 degrees and the piece colours are swapped, so "my" pieces are
always in planes 0-5 and move from the bottom of the board.

Any move target fed to the network must be put in the same frame with `canonical_move`.
"""
import chess
import numpy as np

NUM_PLANES = 15

_PIECE_VALUES = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}

_WHITE_TO_MOVE_PLANES = {
    "P": 0, "N": 1, "B": 2, "R": 3, "Q": 4, "K": 5,
    "p": 6, "n": 7, "b": 8, "r": 9, "q": 10, "k": 11,
}
_BLACK_TO_MOVE_PLANES = {
    "p": 0, "n": 1, "b": 2, "r": 3, "q": 4, "k": 5,
    "P": 6, "N": 7, "B": 8, "R": 9, "Q": 10, "K": 11,
}


def determine_phase(board: chess.Board) -> int:
    """Game phase from total material: 0 = opening, 1 = middlegame, 2 = endgame."""
    total = sum(_PIECE_VALUES[p.symbol().lower()] for p in board.piece_map().values())
    if total > 20:
        return 0
    if total > 10:
        return 1
    return 2


def _rotate_square(sq: int) -> int:
    return 63 - sq


def canonical_move(move: chess.Move, turn: chess.Color) -> chess.Move:
    """Express `move` in the side-to-move frame used by `fen_to_tensor`."""
    if turn == chess.WHITE:
        return move
    return chess.Move(
        _rotate_square(move.from_square),
        _rotate_square(move.to_square),
        promotion=move.promotion,
    )


def canonical_board(board: chess.Board) -> chess.Board:
    if board.turn == chess.WHITE:
        return board
    return board.transform(chess.flip_vertical).transform(chess.flip_horizontal)


def get_canonical_data(board: chess.Board, next_move: chess.Move | None):
    """Return (board, move) both in the side-to-move frame."""
    move = canonical_move(next_move, board.turn) if next_move is not None else None
    return canonical_board(board), move


def fen_to_tensor(input_data) -> np.ndarray:
    """Encode a chess.Board or FEN string as an (8, 8, 15) float32 array (HWC)."""
    board = chess.Board(input_data) if isinstance(input_data, str) else input_data

    planes = _WHITE_TO_MOVE_PLANES if board.turn == chess.WHITE else _BLACK_TO_MOVE_PLANES
    view = canonical_board(board)

    tensor = np.zeros((8, 8, NUM_PLANES), dtype=np.float32)
    for square, piece in view.piece_map().items():
        rank, file = divmod(square, 8)
        tensor[7 - rank, file, planes[piece.symbol()]] = 1.0

    tensor[:, :, 12] = 1.0
    tensor[:, :, 13] = board.fullmove_number / 100.0
    tensor[:, :, 14] = determine_phase(board)
    return tensor


def board_to_input(board: chess.Board) -> np.ndarray:
    """Encode as a (15, 8, 8) CHW array, the layout the model takes."""
    return fen_to_tensor(board).transpose(2, 0, 1)
