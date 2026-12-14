"""Batched Monte Carlo Tree Search.

Design
------
* Nodes store only statistics; the board is rebuilt by pushing moves from the root
  during selection and popping them afterwards, so the tree stays small and the
  board keeps its full history (needed for repetition planes and draw detection).
* `Tree.select_leaf()` walks to a leaf, applies a virtual loss along the path and
  returns a `Pending` item (encoded planes + legal moves). Several leaves per tree, and
  leaves from many trees, are evaluated in one network call, then completed with
  `Tree.complete()`. `run_search()` drives this loop.
* Value convention: `node.W` is the sum of results from the point of view of the
  player who made the move leading to `node`. The parent therefore maximizes W/N.
* Inside the tree a repeated position (twofold) counts as a draw; this stops the
  search from wandering into repetition cycles. The real game uses threefold.
"""
from __future__ import annotations

import math

import chess
import numpy as np


class Node:
    __slots__ = ("prior", "N", "W", "children", "expanded", "pending", "terminal")

    def __init__(self, prior: float = 0.0):
        self.prior = prior
        self.N = 0
        self.W = 0.0
        self.children: dict[chess.Move, Node] = {}
        self.expanded = False
        self.pending = False
        self.terminal: float | None = None  # value for the side to move at this node

    @property
    def Q(self) -> float:
        return self.W / self.N if self.N else 0.0


class Pending:
    __slots__ = ("tree", "path", "planes", "legal_moves", "legal_idx", "terminal_value")

    def __init__(self, tree, path, planes=None, legal_moves=None, legal_idx=None, terminal_value=None):
        self.tree = tree
        self.path = path
        self.planes = planes
        self.legal_moves = legal_moves
        self.legal_idx = legal_idx
        self.terminal_value = terminal_value


def _terminal_value(board: chess.Board, legal_moves, at_root: bool) -> float | None:
    """Value for the side to move if the position is over, else None."""
    if not legal_moves:
        return -1.0 if board.is_check() else 0.0
    if board.is_insufficient_material() or board.halfmove_clock >= 100:
        return 0.0
    if board.is_repetition(3 if at_root else 2):
        return 0.0
    return None


class Tree:
    def __init__(
        self,
        board: chess.Board,
        encoding,
        c_puct: float = 2.0,
        fpu_reduction: float = 0.25,
        virtual_loss: int = 3,
        add_noise: bool = False,
        dirichlet_alpha: float = 0.3,
        dirichlet_eps: float = 0.25,
    ):
        self.board = board.copy()  # keeps the move stack
        self.encoding = encoding
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.vl = virtual_loss
        self.add_noise = add_noise
        self.alpha = dirichlet_alpha
        self.eps = dirichlet_eps
        self.root = Node(1.0)
        self.noise_applied = False
        self.playouts = 0

    # ---------------------------------------------------------------- selection
    def _select_child(self, node: Node):
        sqrt_n = math.sqrt(max(1, node.N))
        # Unvisited children get the parent's value minus a reduction (from the
        # chooser's point of view). Parent W is from the opponent's point of view.
        parent_q = -node.Q if node.N else 0.0
        fpu = parent_q - self.fpu_reduction
        best, best_score = None, -1e9
        c = self.c_puct
        for mv, ch in node.children.items():
            q = ch.W / ch.N if ch.N else fpu
            score = q + c * ch.prior * sqrt_n / (1 + ch.N)
            if score > best_score:
                best, best_score = (mv, ch), score
        return best

    def select_leaf(self) -> Pending | None:
        """Walk to a leaf. Returns None on a collision with an in-flight leaf."""
        node = self.root
        path = [node]
        pushed = 0
        board = self.board
        try:
            while node.expanded and node.terminal is None:
                mv, node = self._select_child(node)
                board.push(mv)
                pushed += 1
                path.append(node)

            if node.pending:
                return None  # another selection in this batch already waits on it

            for n in path:
                n.N += self.vl
                n.W -= self.vl

            if node.terminal is not None:
                return Pending(self, path, terminal_value=node.terminal)

            legal = list(board.legal_moves)
            tv = _terminal_value(board, legal, at_root=(pushed == 0))
            if tv is not None:
                node.terminal = tv
                return Pending(self, path, terminal_value=tv)

            node.pending = True
            turn = board.turn
            idx = np.fromiter((self.encoding.move_index(m, turn) for m in legal), dtype=np.int64, count=len(legal))
            return Pending(self, path, self.encoding.encode(board), legal, idx)
        finally:
            for _ in range(pushed):
                board.pop()

    # ---------------------------------------------------------------- backup
    def _backup(self, path, value: float):
        """value: result for the side to move at the leaf."""
        v = -value  # leaf.W is from the point of view of the player who moved into it
        for n in reversed(path):
            n.N += 1 - self.vl
            n.W += v + self.vl
            v = -v
        self.playouts += 1

    def complete(self, p: Pending, priors=None, value: float | None = None):
        leaf = p.path[-1]
        if p.terminal_value is not None:
            self._backup(p.path, p.terminal_value)
            return
        leaf.pending = False
        if not leaf.expanded:
            leaf.children = {m: Node(float(pr)) for m, pr in zip(p.legal_moves, priors)}
            leaf.expanded = True
            if leaf is self.root:
                self._maybe_noise()
        self._backup(p.path, value)

    # ---------------------------------------------------------------- root helpers
    def _maybe_noise(self):
        if self.add_noise and not self.noise_applied and self.root.children:
            kids = list(self.root.children.values())
            noise = np.random.dirichlet([self.alpha] * len(kids))
            for ch, n in zip(kids, noise):
                ch.prior = (1 - self.eps) * ch.prior + self.eps * float(n)
            self.noise_applied = True

    def visit_counts(self) -> dict[chess.Move, int]:
        return {m: ch.N for m, ch in self.root.children.items()}

    def policy(self, temperature: float = 1.0) -> dict[chess.Move, float]:
        counts = self.visit_counts()
        if not counts:
            return {}
        moves = list(counts)
        n = np.array([counts[m] for m in moves], dtype=np.float64)
        if temperature <= 1e-3 or n.sum() == 0:
            p = np.zeros_like(n)
            p[int(n.argmax())] = 1.0
        else:
            p = n ** (1.0 / temperature)
            p /= p.sum()
        return dict(zip(moves, p))

    def best_move(self) -> chess.Move | None:
        if not self.root.children:
            return None
        return max(self.root.children.items(), key=lambda kv: (kv[1].N, kv[1].Q))[0]

    def root_value(self) -> float:
        """Expected result for the side to move at the root, from the search."""
        return -self.root.Q if self.root.N else 0.0

    def advance(self, move: chess.Move):
        """Play `move` and keep its subtree for the next search."""
        child = self.root.children.get(move)
        self.board.push(move)
        if child is None or child.pending or child.terminal is not None:
            # A terminal flag set inside the tree may come from the in-tree twofold
            # repetition rule, which does not end the real game; search it afresh.
            child = Node(1.0)
        self.root = child
        self.noise_applied = False
        self.playouts = 0
        self._maybe_noise()


def run_search(trees, evaluator, playouts: int, leaves_per_tree: int = 8):
    """Run `playouts` new playouts on every tree, batching evaluations across trees."""
    targets = {id(t): t.playouts + playouts for t in trees}
    active = [t for t in trees if t.playouts < targets[id(t)]]
    while active:
        batch = []
        for t in active:
            remaining = targets[id(t)] - t.playouts
            for _ in range(min(leaves_per_tree, remaining)):
                p = t.select_leaf()
                if p is None:
                    break
                if p.terminal_value is not None:
                    t.complete(p)
                else:
                    batch.append(p)
        if batch:
            results = evaluator.evaluate([(p.planes, p.legal_idx) for p in batch])
            for p, (priors, value) in zip(batch, results):
                p.tree.complete(p, priors, value)
        active = [t for t in active if t.playouts < targets[id(t)]]
