"""Board and move encodings.

v2 (default for new networks)
-----------------------------
Everything is in the side-to-move frame. For Black the board is mirrored vertically
(rank r -> 7 - r, files unchanged) and colours are swapped, so the network always plays
"up the board" and the king starts on the e-file for both colours.

Input: 21 planes of 8x8, stored as uint8 (see `planes_to_tensor` for scaling):
   0-5   my pawns, knights, bishops, rooks, queens, king
   6-11  opponent's pieces in the same order
   12    position has occurred before (twofold)
   13    position has occurred twice before (threefold)
   14-15 my castling rights: kingside, queenside
   16-17 opponent castling rights: kingside, queenside
   18    en passant target square (one-hot)
   19    halfmove clock (raw count, divided by 100 in `planes_to_tensor`)
   20    all ones (lets convolutions see the board edge)

Policy: 8x8x73 = 4672 logits, index = plane * 64 + from_square (in frame).
   planes 0-55   queen-like moves: 8 directions x distance 1-7 (queen promotions included)
   planes 56-63  knight moves
   planes 64-72  underpromotions: (capture left, push, capture right) x (knight, bishop, rook)

v1 (legacy, for checkpoints trained before December 2026)
---------------------------------------------------------
Wraps training/board_encoding.py and training/move_encoding.py.
"""
from __future__ import annotations

import chess
import numpy as np
import torch

# ------------------------------------------------------------------ v2 constants
NUM_PLANES_V2 = 21
POLICY_SIZE = 4672
HALFMOVE_PLANE = 19

# (d_rank, d_file) for N, NE, E, SE, S, SW, W, NW
_QUEEN_DIRS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
_KNIGHT_DIRS = [(2, 1), (1, 2), (-1, 2), (-2, 1), (-2, -1), (-1, -2), (1, -2), (2, -1)]
_UNDERPROMO_PIECES = [chess.KNIGHT, chess.BISHOP, chess.ROOK]

_QUEEN_PLANE = {}
for _d, (_dr, _df) in enumerate(_QUEEN_DIRS):
    for _dist in range(1, 8):
        _QUEEN_PLANE[(_dr * _dist, _df * _dist)] = _d * 7 + (_dist - 1)
_KNIGHT_PLANE = {d: 56 + i for i, d in enumerate(_KNIGHT_DIRS)}


def _frame_square(sq: int, turn: chess.Color) -> int:
    return sq if turn == chess.WHITE else sq ^ 56


def move_to_index_v2(move: chess.Move, turn: chess.Color) -> int:
    """Policy index of `move` played by `turn`."""
    f = _frame_square(move.from_square, turn)
    t = _frame_square(move.to_square, turn)
    dr = (t >> 3) - (f >> 3)
    df = (t & 7) - (f & 7)
    if move.promotion and move.promotion != chess.QUEEN:
        plane = 64 + (df + 1) * 3 + _UNDERPROMO_PIECES.index(move.promotion)
    elif (dr, df) in _KNIGHT_PLANE:
        plane = _KNIGHT_PLANE[(dr, df)]
    else:
        plane = _QUEEN_PLANE[(dr, df)]
    return plane * 64 + f


def index_to_move_v2(index: int, board: chess.Board) -> chess.Move | None:
    """Inverse of move_to_index_v2 for the side to move; None if not legal."""
    for mv in board.legal_moves:
        if move_to_index_v2(mv, board.turn) == index:
            return mv
    return None


def mirror_index_v2(index: int) -> int:
    """Index of the same move with files mirrored (a<->h). Used only for tests/analysis."""
    plane, f = divmod(index, 64)
    f_m = f ^ 7
    if plane < 56:
        d, dist = divmod(plane, 7)
        dr, df = _QUEEN_DIRS[d]
        plane = _QUEEN_DIRS.index((dr, -df)) * 7 + dist
    elif plane < 64:
        dr, df = _KNIGHT_DIRS[plane - 56]
        plane = 56 + _KNIGHT_DIRS.index((dr, -df))
    else:
        k = plane - 64
        dfi, piece = divmod(k, 3)
        plane = 64 + (2 - dfi) * 3 + piece
    return plane * 64 + f_m


def encode_board_v2(board: chess.Board) -> np.ndarray:
    """(21, 8, 8) uint8 planes for the side to move. Uses the move stack for repetitions."""
    planes = np.zeros((NUM_PLANES_V2, 8, 8), dtype=np.uint8)
    us = board.turn
    flip = 0 if us == chess.WHITE else 56

    for color, offset in ((us, 0), (not us, 6)):
        for pt in range(1, 7):
            bb = board.pieces_mask(pt, color)
            while bb:
                sq = (bb & -bb).bit_length() - 1
                bb &= bb - 1
                s = sq ^ flip
                planes[offset + pt - 1, s >> 3, s & 7] = 1

    if board.is_repetition(2):
        planes[12] = 1
        if board.is_repetition(3):
            planes[13] = 1

    them = not us
    if board.has_kingside_castling_rights(us):
        planes[14] = 1
    if board.has_queenside_castling_rights(us):
        planes[15] = 1
    if board.has_kingside_castling_rights(them):
        planes[16] = 1
    if board.has_queenside_castling_rights(them):
        planes[17] = 1

    if board.ep_square is not None and board.has_legal_en_passant():
        s = board.ep_square ^ flip
        planes[18, s >> 3, s & 7] = 1

    planes[HALFMOVE_PLANE] = min(board.halfmove_clock, 255)
    planes[20] = 1
    return planes


class EncodingV2:
    name = "v2"
    num_planes = NUM_PLANES_V2
    policy_size = POLICY_SIZE

    @staticmethod
    def encode(board: chess.Board) -> np.ndarray:
        return encode_board_v2(board)

    @staticmethod
    def move_index(move: chess.Move, turn: chess.Color) -> int:
        return move_to_index_v2(move, turn)

    @staticmethod
    def to_tensor(planes: np.ndarray | torch.Tensor, device=None) -> torch.Tensor:
        """uint8 planes (B, 21, 8, 8) -> float32 tensor with the halfmove plane scaled."""
        x = torch.as_tensor(planes, device=device).float()
        x[:, HALFMOVE_PLANE] *= 0.01
        return x


# ------------------------------------------------------------------ v1 adapter
class EncodingV1:
    """Old 15-plane / 64x64+promo encoding, so pre-v2 checkpoints keep working."""

    name = "v1"
    num_planes = 15
    policy_size = 4672

    @staticmethod
    def encode(board: chess.Board) -> np.ndarray:
        from training.board_encoding import board_to_input

        return board_to_input(board)

    @staticmethod
    def move_index(move: chess.Move, turn: chess.Color) -> int:
        from training.board_encoding import canonical_move
        from training.move_encoding import move_to_index

        return move_to_index(canonical_move(move, turn))

    @staticmethod
    def to_tensor(planes, device=None) -> torch.Tensor:
        return torch.as_tensor(planes, device=device).float()


ENCODINGS = {"v1": EncodingV1, "v2": EncodingV2}


def planes_to_tensor(planes, device=None) -> torch.Tensor:
    return EncodingV2.to_tensor(planes, device)


# ------------------------------------------------------------------ compact storage
# Binary planes (everything except the halfmove clock and the constant plane) are
# bit-packed for on-disk shards: 19 planes x 64 bits = 152 bytes per position.
_BINARY_PLANES = [i for i in range(NUM_PLANES_V2) if i not in (HALFMOVE_PLANE, 20)]


def pack_planes(planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 21, 8, 8) uint8 -> (packed bits (N, 152) uint8, halfmove (N,) uint8)."""
    bits = np.packbits(planes[:, _BINARY_PLANES].reshape(len(planes), -1), axis=1)
    return bits, planes[:, HALFMOVE_PLANE, 0, 0].copy()


def unpack_planes(bits: np.ndarray, halfmove: np.ndarray) -> np.ndarray:
    n = len(bits)
    out = np.zeros((n, NUM_PLANES_V2, 8, 8), dtype=np.uint8)
    out[:, _BINARY_PLANES] = np.unpackbits(bits, axis=1)[:, : len(_BINARY_PLANES) * 64].reshape(
        n, len(_BINARY_PLANES), 8, 8
    )
    out[:, HALFMOVE_PLANE] = halfmove[:, None, None]
    out[:, 20] = 1
    return out
