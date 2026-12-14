import random

import chess
import numpy as np
import pytest
import torch

from az.encoding import (
    EncodingV2,
    encode_board_v2,
    index_to_move_v2,
    mirror_index_v2,
    move_to_index_v2,
    pack_planes,
    unpack_planes,
)
from az.engine import Engine
from az.evaluator import Evaluator
from az.mcts import Tree, run_search
from az.model import ChessNet, NetConfig, load_any, save_checkpoint


def random_boards(n=400, seed=0):
    rng = random.Random(seed)
    board, out = chess.Board(), []
    while len(out) < n:
        if board.is_game_over() or board.ply() > 150:
            board = chess.Board()
        board.push(rng.choice(list(board.legal_moves)))
        out.append(board.copy())
    return out


@pytest.fixture(scope="module")
def tiny_net():
    torch.manual_seed(0)
    return ChessNet(NetConfig(blocks=1, channels=16)).eval()


# ---------------------------------------------------------------- encoding
SPECIAL = [
    "8/1P4P1/8/8/8/8/1p4p1/K6k w - - 0 1",  # promotions incl. underpromotions
    "8/1P4P1/8/8/8/8/1p4p1/K6k b - - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",  # castling both sides
    "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",  # en passant
]


@pytest.mark.parametrize("fen", SPECIAL)
def test_v2_indices_unique_and_invertible_special(fen):
    board = chess.Board(fen)
    idx = {move_to_index_v2(m, board.turn): m for m in board.legal_moves}
    assert len(idx) == board.legal_moves.count()
    for i, m in idx.items():
        assert 0 <= i < 4672
        assert index_to_move_v2(i, board) == m


def test_v2_indices_unique_random():
    for board in random_boards():
        idx = [move_to_index_v2(m, board.turn) for m in board.legal_moves]
        assert len(set(idx)) == len(idx)


def test_v2_black_frame_is_vertical_mirror():
    """1.e4 for White and 1...e5 for Black are the same move in the side-to-move frame."""
    w = move_to_index_v2(chess.Move.from_uci("e2e4"), chess.WHITE)
    b = move_to_index_v2(chess.Move.from_uci("e7e5"), chess.BLACK)
    assert w == b
    start = encode_board_v2(chess.Board())
    black_start = chess.Board()
    black_start.turn = chess.BLACK
    assert np.array_equal(start[:12], encode_board_v2(black_start)[:12])


def test_mirror_index_is_involution():
    for i in range(4672):
        assert mirror_index_v2(mirror_index_v2(i)) == i


def test_feature_planes():
    b = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2")
    p = encode_board_v2(b)
    assert p[18].sum() == 1 and p[18, 5, 3] == 1  # d6
    assert p[14:18].sum() == 0
    c = encode_board_v2(chess.Board())
    assert c[14:18].all()
    rep = chess.Board()
    for u in ["g1f3", "g8f6", "f3g1", "f6g8"]:
        rep.push_uci(u)
    assert encode_board_v2(rep)[12].all() and not encode_board_v2(rep)[13].any()


def test_pack_roundtrip():
    planes = np.stack([encode_board_v2(b) for b in random_boards(50)])
    bits, half = pack_planes(planes)
    assert bits.shape == (50, 152)
    assert np.array_equal(unpack_planes(bits, half), planes)


# ---------------------------------------------------------------- model
def test_checkpoint_roundtrip(tmp_path, tiny_net):
    path = tmp_path / "net.pt"
    save_checkpoint(path, tiny_net, meta={"stage": "test"})
    loaded = load_any(path)
    assert loaded.encoding is EncodingV2 and loaded.meta["stage"] == "test"
    x = EncodingV2.to_tensor(encode_board_v2(chess.Board())[None])
    with torch.no_grad():
        a, b = tiny_net(x)[0], loaded.model(x)[0]
    assert torch.allclose(a, b)


# ---------------------------------------------------------------- search
@pytest.mark.parametrize(
    "fen,mate",
    [("6k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1", "d1d8"), ("3q2k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1", "d8d1")],
)
def test_search_finds_mate_in_one(tiny_net, fen, mate):
    eng = Engine(tiny_net, EncodingV2, playouts=300)
    a = eng.analyse(chess.Board(fen))
    assert a.best_move == chess.Move.from_uci(mate)
    assert a.value > 0.5


def test_batched_search_over_many_trees(tiny_net):
    ev = Evaluator(tiny_net, EncodingV2)
    trees = [Tree(b, EncodingV2) for b in random_boards(6, seed=3) if not b.is_game_over()]
    run_search(trees, ev, 64, leaves_per_tree=8)
    for t in trees:
        assert t.playouts == 64
        assert sum(t.visit_counts().values()) == t.root.N - 1  # root's first visit expands it
        assert all(not ch.pending for ch in t.root.children.values())


def test_tree_reuse_keeps_subtree(tiny_net):
    ev = Evaluator(tiny_net, EncodingV2)
    t = Tree(chess.Board(), EncodingV2)
    run_search([t], ev, 200)
    mv = t.best_move()
    kept = t.root.children[mv].N
    t.advance(mv)
    assert t.root.N == kept and t.board.move_stack == [mv]


# ---------------------------------------------------------------- self-play & arena
def test_selfplay_samples_are_consistent(tiny_net):
    from az.selfplay import SelfPlayConfig, play_games

    cfg = SelfPlayConfig(games=3, full_playouts=16, fast_playouts=8, full_prob=1.0, max_plies=12)
    samples, st = play_games(Evaluator(tiny_net, EncodingV2), 3, cfg, log=lambda *_: None)
    assert st["games"] == 3 and len(samples) == st["samples"] > 0
    for planes, idx, probs, z in samples:
        assert planes.shape == (21, 8, 8)
        assert abs(probs.sum() - 1) < 1e-5 and len(idx) == len(probs)
        assert z in (-1.0, 0.0, 1.0)


def test_arena_runs(tiny_net):
    from az.arena import match

    ev = Evaluator(tiny_net, EncodingV2)
    score, wdl = match(ev, ev, games=2, playouts=8, max_plies=10)
    assert 0.0 <= score <= 1.0 and sum(wdl.values()) == 2


def test_engine_loads_legacy_checkpoint(supervised_model):
    from config.paths import SUPERVISED_MODEL_PATH

    eng = Engine.from_checkpoint(SUPERVISED_MODEL_PATH, device="cpu", playouts=50)
    assert eng.encoding.name == "v1"
    assert eng.best_move(chess.Board()) in chess.Board().legal_moves
