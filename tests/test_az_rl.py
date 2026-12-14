import json

import torch

from az.model import ChessNet, NetConfig, save_checkpoint
from az.rl import main as rl_main


def test_rl_loop_runs_and_resumes(tmp_path):
    torch.manual_seed(0)
    init = tmp_path / "init.pt"
    save_checkpoint(init, ChessNet(NetConfig(blocks=1, channels=16)))
    work = tmp_path / "rl"
    common = ["--work", str(work), "--games", "2", "--parallel", "2", "--full-playouts", "8",
              "--fast-playouts", "4", "--steps", "2", "--batch", "16", "--gate-games", "2", "--gate-playouts", "4",
              "--device", "cpu"]
    rl_main(["--init", str(init), "--iterations", "1", *common])
    assert json.loads((work / "state.json").read_text())["iteration"] == 1
    rl_main(["--iterations", "2", *common])  # resumes without --init
    assert json.loads((work / "state.json").read_text())["iteration"] == 2
    assert len(list((work / "selfplay").glob("iter_*.npz"))) == 2
    assert (work / "rl_log.csv").read_text().count("\n") == 3  # header + 2 rows
