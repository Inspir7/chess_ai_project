"""Matches between two networks, and against Stockfish.

    python -m az.arena match A.pt B.pt --games 40 --playouts 200
    python -m az.arena stockfish A.pt --stockfish /usr/games/stockfish --elo 1350 1600 1800 --games 20
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import chess
import chess.engine

from az.engine import Engine
from az.evaluator import Evaluator
from az.mcts import Tree, run_search
from az.model import load_any

# Short, common openings (UCI) so games are not all identical; each is played with both colours.
OPENINGS = [
    "", "e2e4 e7e5", "e2e4 c7c5", "d2d4 d7d5", "d2d4 g8f6", "c2c4 e7e5", "g1f3 d7d5", "e2e4 e7e6",
    "e2e4 c7c6", "d2d4 g8f6 c2c4 e7e6", "e2e4 e7e5 g1f3 b8c6", "e2e4 c7c5 g1f3 d7d6", "d2d4 d7d5 c2c4 c7c6",
    "e2e4 d7d5", "d2d4 f7f5", "c2c4 c7c5", "e2e4 g7g6", "d2d4 g8f6 c2c4 g7g6", "e2e4 e7e5 f2f4", "b2b3 e7e5",
]


def elo_diff(score: float) -> float:
    score = min(max(score, 1e-3), 1 - 1e-3)
    return -400 * math.log10(1 / score - 1)


def match(eval_a: Evaluator, eval_b: Evaluator, games: int = 40, playouts: int = 200, max_plies: int = 300):
    """Play `games` games (A and B alternate colours). Returns (score of A, W/D/L dict)."""
    setups = []
    for i in range(games):
        opening = OPENINGS[(i // 2) % len(OPENINGS)]
        a_white = i % 2 == 0
        board = chess.Board()
        for u in opening.split():
            board.push_uci(u)
        setups.append((board, a_white))

    trees = {}
    for i, (board, a_white) in enumerate(setups):
        trees[i] = {
            "board": board,
            "a_white": a_white,
            "A": Tree(board, eval_a.encoding, add_noise=False),
            "B": Tree(board, eval_b.encoding, add_noise=False),
        }
    results = {}
    while len(results) < games:
        groups = {"A": [], "B": []}
        for i, g in trees.items():
            if i in results:
                continue
            side = "A" if (g["board"].turn == chess.WHITE) == g["a_white"] else "B"
            groups[side].append(g)
        for side, ev in (("A", eval_a), ("B", eval_b)):
            if groups[side]:
                run_search([g[side] for g in groups[side]], ev, playouts)
        for i, g in trees.items():
            if i in results:
                continue
            side = "A" if (g["board"].turn == chess.WHITE) == g["a_white"] else "B"
            move = g[side].best_move()
            g["board"].push(move)
            g["A"].advance(move)  # both trees follow the game (and keep reusable subtrees)
            g["B"].advance(move)
            o = g["board"].outcome(claim_draw=True)
            if o or len(g["board"].move_stack) >= max_plies:
                r = o.result() if o else "1/2-1/2"
                a_score = {"1-0": 1.0, "0-1": 0.0}.get(r, 0.5)
                results[i] = a_score if g["a_white"] else 1 - a_score
    wdl = {
        "win": sum(1 for s in results.values() if s == 1.0),
        "draw": sum(1 for s in results.values() if s == 0.5),
        "loss": sum(1 for s in results.values() if s == 0.0),
    }
    return sum(results.values()) / games, wdl


def vs_stockfish(engine: Engine, stockfish_path: str, elo: int, games: int = 20, playouts: int = 400,
                 move_time: float = 0.1, max_plies: int = 300):
    """Score of `engine` against Stockfish limited to `elo` (UCI_LimitStrength)."""
    score = 0.0
    with chess.engine.SimpleEngine.popen_uci(stockfish_path) as sf:
        sf.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
        for i in range(games):
            board = chess.Board()
            for u in OPENINGS[(i // 2) % len(OPENINGS)].split():
                board.push_uci(u)
            we_white = i % 2 == 0
            while not board.is_game_over(claim_draw=True) and len(board.move_stack) < max_plies:
                if (board.turn == chess.WHITE) == we_white:
                    board.push(engine.best_move(board, playouts))
                else:
                    board.push(sf.play(board, chess.engine.Limit(time=move_time)).move)
            r = board.result(claim_draw=True)
            s = {"1-0": 1.0, "0-1": 0.0}.get(r, 0.5)
            score += s if we_white else 1 - s
    return score / games


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("match")
    m.add_argument("a", type=Path)
    m.add_argument("b", type=Path)
    m.add_argument("--games", type=int, default=40)
    m.add_argument("--playouts", type=int, default=200)
    s = sub.add_parser("stockfish")
    s.add_argument("model", type=Path)
    s.add_argument("--stockfish", default="stockfish")
    s.add_argument("--elo", type=int, nargs="+", default=[1350, 1600, 1800, 2000])
    s.add_argument("--games", type=int, default=20)
    s.add_argument("--playouts", type=int, default=400)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.cmd == "match":
        la, lb = load_any(args.a, device), load_any(args.b, device)
        score, wdl = match(Evaluator(la.model, la.encoding, device), Evaluator(lb.model, lb.encoding, device),
                           args.games, args.playouts)
        print(f"A score {score:.3f} {wdl}  -> Elo(A) - Elo(B) ~ {elo_diff(score):+.0f}")
    else:
        eng = Engine.from_checkpoint(args.model, device, args.playouts)
        for elo in args.elo:
            sc = vs_stockfish(eng, args.stockfish, elo, args.games, args.playouts)
            print(f"vs Stockfish {elo}: score {sc:.3f} -> estimated Elo ~ {elo + elo_diff(sc):.0f}", flush=True)


if __name__ == "__main__":
    main()
