"""High-level engine API: load weights once, ask for moves and analysis.

Used by the GUI now and by the UCI wrapper / web service later.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from pathlib import Path

import chess
import torch

from az.evaluator import Evaluator
from az.mcts import Tree, run_search
from az.model import load_any


@dataclass
class MoveInfo:
    move: chess.Move
    san: str
    visits: int
    prob: float  # share of root visits
    q: float  # expected result for the side to move after this move, in [-1, 1]


@dataclass
class Analysis:
    best_move: chess.Move | None
    value: float  # expected result for the side to move, in [-1, 1]
    playouts: int
    top_moves: list[MoveInfo] = field(default_factory=list)

    @property
    def entropy(self) -> float:
        return -sum(m.prob * math.log(m.prob) for m in self.top_moves if m.prob > 0)


class Engine:
    def __init__(self, model, encoding, device="cpu", playouts: int = 800, c_puct: float = 2.0):
        self.device = torch.device(device)
        self.evaluator = Evaluator(model, encoding, self.device)
        self.encoding = encoding
        self.playouts = playouts
        self.c_puct = c_puct
        self._lock = threading.Lock()

    @classmethod
    def from_checkpoint(cls, path, device=None, playouts: int = 800) -> "Engine":
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        loaded = load_any(Path(path), device)
        return cls(loaded.model, loaded.encoding, device, playouts)

    def analyse(self, board: chess.Board, playouts: int | None = None, top_n: int = 8) -> Analysis:
        with self._lock:
            tree = Tree(board, self.encoding, c_puct=self.c_puct, add_noise=False)
            run_search([tree], self.evaluator, playouts or self.playouts)
            total = sum(ch.N for ch in tree.root.children.values()) or 1
            moves = sorted(tree.root.children.items(), key=lambda kv: -kv[1].N)
            top = [
                MoveInfo(m, board.san(m), ch.N, ch.N / total, ch.Q if ch.N else 0.0)
                for m, ch in moves[:top_n]
            ]
            return Analysis(tree.best_move(), tree.root_value(), tree.playouts, top)

    def best_move(self, board: chess.Board, playouts: int | None = None) -> chess.Move | None:
        return self.analyse(board, playouts, top_n=0).best_move
