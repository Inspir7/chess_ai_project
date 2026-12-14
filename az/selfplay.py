"""Self-play: many games at once, one batched network call per search step.

Each move uses "playout cap randomization" (from KataGo): most moves get a quick
search and are not recorded; a fraction get a full search and become training
samples. This yields many more games for the same compute.

Output: .npz chunks with
    bits (N,152) uint8, halfmove (N,) uint8, value (N,) float32,
    pol_idx (M,) int16, pol_p (M,) float16, pol_off (N+1,) int64   (sparse visit distributions)
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import chess
import numpy as np

from az.encoding import EncodingV2, pack_planes
from az.mcts import Tree, run_search


@dataclass
class SelfPlayConfig:
    games: int = 64  # games in flight at once (batching width)
    full_playouts: int = 400
    fast_playouts: int = 100
    full_prob: float = 0.25
    temp_plies: int = 30  # sample moves from the visit distribution for this many plies
    max_plies: int = 400
    resign_threshold: float = -0.95  # root value for the side to move
    resign_disabled_frac: float = 0.1  # keep some games unresigned to check for false resigns
    c_puct: float = 2.0
    leaves_per_tree: int = 8


@dataclass
class _Game:
    tree: Tree
    samples: list = field(default_factory=list)  # (planes, idx, probs, turn)
    resign_ok: bool = True
    low_value_streak: int = 0
    result: str | None = None


def _outcome(board: chess.Board) -> str | None:
    o = board.outcome(claim_draw=True)
    return o.result() if o else None


def play_games(evaluator, n_games: int, cfg: SelfPlayConfig, log=print):
    """Play `n_games` games; returns (samples, stats)."""
    enc = evaluator.encoding
    assert enc is EncodingV2, "self-play writes v2 data; use a v2 network"
    done, all_samples, false_resign_checks = [], [], []
    started = 0
    games: list[_Game] = []
    t0 = time.time()

    def new_game():
        nonlocal started
        started += 1
        g = _Game(Tree(chess.Board(), enc, c_puct=cfg.c_puct, add_noise=True))
        g.resign_ok = random.random() >= cfg.resign_disabled_frac
        return g

    while games or started < n_games:
        while len(games) < cfg.games and started < n_games:
            games.append(new_game())

        full = [random.random() < cfg.full_prob for _ in games]
        run_search([g.tree for g in games], evaluator, cfg.fast_playouts, cfg.leaves_per_tree)
        extra = cfg.full_playouts - cfg.fast_playouts
        if extra > 0:
            run_search([g.tree for g, f in zip(games, full) if f], evaluator, extra, cfg.leaves_per_tree)

        still = []
        for g, f in zip(games, full):
            board = g.tree.board
            ply = len(board.move_stack)
            if f:
                counts = g.tree.visit_counts()
                moves = list(counts)
                n = np.array([counts[m] for m in moves], dtype=np.float32)
                if n.sum() > 0:
                    idx = np.array([enc.move_index(m, board.turn) for m in moves], dtype=np.int16)
                    g.samples.append((enc.encode(board), idx, n / n.sum(), board.turn))

            # resignation
            v = g.tree.root_value()
            g.low_value_streak = g.low_value_streak + 1 if v < cfg.resign_threshold else 0
            if g.low_value_streak >= 2:
                if g.resign_ok:
                    g.result = "0-1" if board.turn == chess.WHITE else "1-0"
                else:
                    false_resign_checks.append((board.turn, g))

            if g.result is None:
                temp = 1.0 if ply < cfg.temp_plies else 0.0
                pol = g.tree.policy(temp)
                move = (random.choices(list(pol), weights=list(pol.values()))[0] if temp > 0
                        else g.tree.best_move())
                g.tree.advance(move)
                g.result = _outcome(g.tree.board)
                if g.result is None and len(g.tree.board.move_stack) >= cfg.max_plies:
                    g.result = "1/2-1/2"

            if g.result is None:
                still.append(g)
            else:
                done.append(g)
                z = {"1-0": 1.0, "0-1": -1.0}.get(g.result, 0.0)
                for planes, idx, probs, turn in g.samples:
                    all_samples.append((planes, idx, probs, z if turn == chess.WHITE else -z))
                if len(done) % 10 == 0:
                    log(f"  {len(done)}/{n_games} games, {len(all_samples):,} samples, "
                        f"{time.time() - t0:.0f}s, {evaluator.positions_evaluated:,} evals")
        games = still

    # how often would a resignation have been wrong?
    checked = {id(g): (turn, g) for turn, g in false_resign_checks}
    wrong = sum(1 for turn, g in checked.values()
                if g.result == ("1-0" if turn == chess.WHITE else "0-1") or g.result == "1/2-1/2")
    results = [g.result for g in done]
    stats = {
        "games": len(done),
        "white": results.count("1-0"),
        "black": results.count("0-1"),
        "draws": results.count("1/2-1/2"),
        "avg_plies": float(np.mean([len(g.tree.board.move_stack) for g in done])) if done else 0.0,
        "samples": len(all_samples),
        "resign_checked": len(checked),
        "resign_wrong": wrong,
        "seconds": time.time() - t0,
    }
    return all_samples, stats


def save_chunk(samples, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    planes = np.stack([s[0] for s in samples])
    bits, half = pack_planes(planes)
    lens = [len(s[1]) for s in samples]
    np.savez(
        path,
        bits=bits,
        halfmove=half,
        value=np.array([s[3] for s in samples], dtype=np.float32),
        pol_idx=np.concatenate([s[1] for s in samples]).astype(np.int16),
        pol_p=np.concatenate([s[2] for s in samples]).astype(np.float16),
        pol_off=np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
    )
