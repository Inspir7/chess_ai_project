"""Build supervised training shards from game databases.

Sources
-------
* Lichess monthly dumps (https://database.lichess.org/), .pgn or .pgn.zst. Games are
  filtered on rating and time control before full parsing, which skips most of the
  cost for filtered-out games.
* The project's own SQLite DB (data/datachess_games.db, table `games(moves_uci, result)`).

Shard layout (one folder per shard, memory-mappable .npy files):
    bits.npy      (N, 152) uint8   bit-packed binary input planes (see az.encoding)
    halfmove.npy  (N,)     uint8
    policy.npy    (N,)     int16   index of the move played
    value.npy     (N,)     int8    game result for the side to move: 1, 0, -1

Usage
-----
    python -m az.data lichess lichess_db_standard_rated_2024-01.pgn.zst --out datasets/v2 --max-games 200000
    python -m az.data sqlite data/datachess_games.db --out datasets/v2_sqlite
"""
from __future__ import annotations

import argparse
import io
import multiprocessing as mp
import re
import sqlite3
from pathlib import Path

import chess
import chess.pgn
import numpy as np

from az.encoding import encode_board_v2, move_to_index_v2, pack_planes

_HEADER = re.compile(r'^\[(\w+) "([^"]*)"\]', re.M)
_RESULT_Z = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}


# ------------------------------------------------------------------ game -> samples
def game_samples(moves, result: str, skip_plies: int = 0):
    """Encode every position of a game (list of chess.Move) with its target move and result."""
    z_white = _RESULT_Z[result]
    board = chess.Board()
    planes, policy, value = [], [], []
    for ply, mv in enumerate(moves):
        if ply >= skip_plies:
            planes.append(encode_board_v2(board))
            policy.append(move_to_index_v2(mv, board.turn))
            value.append(z_white if board.turn == chess.WHITE else -z_white)
        board.push(mv)
    return planes, policy, value


def _passes_filter(headers: dict, min_elo: int, min_base_seconds: int) -> bool:
    if headers.get("Result") not in _RESULT_Z:
        return False
    if "Variant" in headers and headers["Variant"] != "Standard":
        return False
    try:
        if min(int(headers.get("WhiteElo", 0)), int(headers.get("BlackElo", 0))) < min_elo:
            return False
    except ValueError:
        return False
    tc = headers.get("TimeControl", "-")
    if tc == "-":
        return min_base_seconds <= 0
    try:
        base, inc = (int(x) for x in tc.split("+"))
    except ValueError:
        return False
    return base + 40 * inc >= min_base_seconds


def _parse_pgn_game(args):
    text, min_elo, min_base, min_plies = args
    headers = dict(_HEADER.findall(text[:2000]))
    if not _passes_filter(headers, min_elo, min_base):
        return None
    game = chess.pgn.read_game(io.StringIO(text))
    if game is None or game.errors:
        return None
    moves = list(game.mainline_moves())
    if len(moves) < min_plies:
        return None
    return game_samples(moves, headers["Result"])


def _sqlite_game(args):
    moves_uci, result, min_plies = args
    if result not in _RESULT_Z or not moves_uci:
        return None
    try:
        board = chess.Board()
        moves = []
        for u in moves_uci.split():
            mv = chess.Move.from_uci(u)
            if mv not in board.legal_moves:
                return None
            board.push(mv)
            moves.append(mv)
    except ValueError:
        return None
    if len(moves) < min_plies:
        return None
    return game_samples(moves, result)


# ------------------------------------------------------------------ PGN streaming
def iter_pgn_texts(path: Path):
    """Yield the raw text of each game in a .pgn or .pgn.zst file."""
    if path.suffix == ".zst":
        import zstandard

        fh = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(open(path, "rb")), encoding="utf-8")
    else:
        fh = open(path, encoding="utf-8", errors="replace")
    buf = []
    with fh:
        for line in fh:
            if line.startswith("[Event ") and buf:
                yield "".join(buf)
                buf = []
            buf.append(line)
    if buf:
        yield "".join(buf)


# ------------------------------------------------------------------ shard writer
class ShardWriter:
    def __init__(self, out: Path, shard_size: int):
        self.out = out
        self.shard_size = shard_size
        self.n_shards = 0
        self.total = 0
        self._planes, self._policy, self._value = [], [], []
        out.mkdir(parents=True, exist_ok=True)
        self.n_shards = len([p for p in out.iterdir() if p.name.startswith("shard_")])

    def add(self, planes, policy, value):
        self._planes += planes
        self._policy += policy
        self._value += value
        if len(self._policy) >= self.shard_size:
            self.flush()

    def flush(self):
        if not self._policy:
            return
        d = self.out / f"shard_{self.n_shards:05d}"
        d.mkdir(parents=True, exist_ok=True)
        bits, half = pack_planes(np.stack(self._planes))
        np.save(d / "bits.npy", bits)
        np.save(d / "halfmove.npy", half)
        np.save(d / "policy.npy", np.asarray(self._policy, dtype=np.int16))
        np.save(d / "value.npy", np.asarray(self._value, dtype=np.int8))
        self.total += len(self._policy)
        print(f"  wrote {d} ({len(self._policy):,} positions, {self.total:,} total)", flush=True)
        self.n_shards += 1
        self._planes, self._policy, self._value = [], [], []


def _write_results(results, out: Path, shard_size: int, val_every: int, max_games: int | None):
    train = ShardWriter(out / "train", shard_size)
    val = ShardWriter(out / "val", shard_size)
    games = 0
    for r in results:
        if r is None:
            continue
        (val if val_every and games % val_every == 0 else train).add(*r)
        games += 1
        if games % 10000 == 0:
            print(f"{games:,} games", flush=True)
        if max_games and games >= max_games:
            break
    train.flush()
    val.flush()
    print(f"done: {games:,} games, {train.total:,} train / {val.total:,} val positions")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["lichess", "sqlite"])
    ap.add_argument("path", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--min-elo", type=int, default=1800)
    ap.add_argument("--min-base-seconds", type=int, default=300, help="base + 40*increment; 300 drops bullet/blitz < 5 min")
    ap.add_argument("--min-plies", type=int, default=20)
    ap.add_argument("--shard-size", type=int, default=1_000_000)
    ap.add_argument("--val-every", type=int, default=50, help="every Nth kept game goes to validation")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    args = ap.parse_args(argv)

    with mp.Pool(args.workers) as pool:
        if args.source == "lichess":
            jobs = ((t, args.min_elo, args.min_base_seconds, args.min_plies) for t in iter_pgn_texts(args.path))
            results = pool.imap(_parse_pgn_game, jobs, chunksize=64)
        else:
            con = sqlite3.connect(args.path)
            rows = con.execute("SELECT moves_uci, result FROM games WHERE moves_uci IS NOT NULL")
            results = pool.imap(_sqlite_game, ((m, r, args.min_plies) for m, r in rows), chunksize=64)
        _write_results(results, args.out, args.shard_size, args.val_every, args.max_games)
        pool.terminate()


if __name__ == "__main__":
    main()
