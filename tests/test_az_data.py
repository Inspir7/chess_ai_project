import chess
import chess.pgn
import numpy as np

from az.data import main as data_main
from az.dataset import ShardSet
from az.encoding import index_to_move_v2, unpack_planes

PGN = """[Event "t"]
[Result "1-0"]
[WhiteElo "2100"]
[BlackElo "2000"]
[TimeControl "600+5"]

1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0

[Event "t"]
[Result "1/2-1/2"]
[WhiteElo "1200"]
[BlackElo "1200"]
[TimeControl "600+5"]

1. d4 d5 1/2-1/2

"""


def test_lichess_pipeline_end_to_end(tmp_path):
    pgn = tmp_path / "g.pgn"
    pgn.write_text(PGN)
    out = tmp_path / "shards"
    data_main(["lichess", str(pgn), "--out", str(out), "--min-plies", "2", "--val-every", "0", "--workers", "1"])
    s = ShardSet(out / "train")
    assert len(s) == 7  # only the rated-2000 game passes the Elo filter
    planes, pol, val = s.batch(np.arange(7))

    board = chess.Board()
    for i, u in enumerate(["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"]):
        mv = chess.Move.from_uci(u)
        assert index_to_move_v2(int(pol[i]), board) == mv
        assert val[i] == (1 if board.turn == chess.WHITE else -1)
        board.push(mv)
    assert planes.dtype == np.uint8 and planes.shape == (7, 21, 8, 8)
    assert np.array_equal(unpack_planes(s.bits[0][:1], s.half[0][:1]), planes[:1])
