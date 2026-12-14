"""Self-play reinforcement learning loop with gating.

    python -m az.rl --init training/v2/supervised.pt --work training/v2/rl --iterations 100

Each iteration:
  1. play `--games` self-play games with the current best network
  2. train a candidate on a sliding window of recent self-play positions
     (optionally mixed with supervised data, to avoid forgetting)
  3. play the candidate against the best network; promote it if it scores >= --gate
Everything is checkpointed in --work, and the loop resumes where it stopped.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from az.arena import elo_diff, match
from az.dataset import RandomBatches
from az.encoding import POLICY_SIZE, unpack_planes
from az.evaluator import Evaluator
from az.model import load_any, save_checkpoint
from az.selfplay import SelfPlayConfig, play_games, save_chunk
from az.train import losses


class ReplayWindow:
    """The most recent self-play chunks, kept sparse in memory."""

    def __init__(self, files):
        bits, half, val, idx, p, off = [], [], [], [], [], [0]
        for f in files:
            d = np.load(f)
            bits.append(d["bits"])
            half.append(d["halfmove"])
            val.append(d["value"])
            idx.append(d["pol_idx"])
            p.append(d["pol_p"])
            off.extend((d["pol_off"][1:] + off[-1]).tolist())
        self.bits = np.concatenate(bits)
        self.half = np.concatenate(half)
        self.value = np.concatenate(val).astype(np.float32)
        self.pol_idx = np.concatenate(idx).astype(np.int64)
        self.pol_p = np.concatenate(p).astype(np.float32)
        self.pol_off = np.array(off, dtype=np.int64)

    def __len__(self):
        return len(self.value)

    def batch(self, rng, n):
        i = rng.integers(0, len(self), n)
        planes = unpack_planes(self.bits[i], self.half[i])
        dense = np.zeros((n, POLICY_SIZE), dtype=np.float32)
        for row, k in enumerate(i):
            a, b = self.pol_off[k], self.pol_off[k + 1]
            dense[row, self.pol_idx[a:b]] = self.pol_p[a:b]
        return torch.from_numpy(planes), torch.from_numpy(dense), torch.from_numpy(self.value[i])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", type=Path, help="v2 checkpoint to start from (first run only)")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--games", type=int, default=256, help="self-play games per iteration")
    ap.add_argument("--parallel", type=int, default=128, help="games in flight at once")
    ap.add_argument("--full-playouts", type=int, default=400)
    ap.add_argument("--fast-playouts", type=int, default=100)
    ap.add_argument("--window", type=int, default=500_000, help="positions in the replay window")
    ap.add_argument("--steps", type=int, default=1000, help="training steps per iteration")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--supervised", type=Path, default=None, help="shard folder (train/) to mix in")
    ap.add_argument("--supervised-frac", type=float, default=0.25)
    ap.add_argument("--gate-games", type=int, default=40)
    ap.add_argument("--gate-playouts", type=int, default=200)
    ap.add_argument("--gate", type=float, default=0.55)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    work = args.work
    (work / "selfplay").mkdir(parents=True, exist_ok=True)
    best_path = work / "best.pt"
    state_path = work / "state.json"
    if not best_path.exists():
        if not args.init:
            raise SystemExit("--init is required for the first run (a v2 supervised checkpoint)")
        shutil.copy(args.init, best_path)
    state = json.loads(state_path.read_text()) if state_path.exists() else {"iteration": 0, "promotions": 0}
    log_path = work / "rl_log.csv"
    new_log = not log_path.exists()
    log_file = open(log_path, "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["iteration", "games", "white", "black", "draws", "avg_plies", "samples", "selfplay_s",
                      "policy_loss", "value_loss", "acc", "gate_score", "promoted"])

    sup_iter = None
    if args.supervised:
        sup_iter = iter(RandomBatches(args.supervised, max(1, int(args.batch * args.supervised_frac))))
    rng = np.random.default_rng()
    sp_cfg = SelfPlayConfig(games=args.parallel, full_playouts=args.full_playouts, fast_playouts=args.fast_playouts)

    while state["iteration"] < args.iterations:
        it = state["iteration"] + 1
        print(f"\n=== iteration {it} ===", flush=True)
        best = load_any(best_path, device)

        # 1. self-play
        samples, st = play_games(Evaluator(best.model, best.encoding, device), args.games, sp_cfg)
        save_chunk(samples, work / "selfplay" / f"iter_{it:05d}.npz")
        print(f"self-play: {json.dumps(st)}", flush=True)

        # 2. train a candidate on the newest chunks
        files = sorted((work / "selfplay").glob("iter_*.npz"))
        chosen, total = [], 0
        for f in reversed(files):
            chosen.append(f)
            total += len(np.load(f)["value"])
            if total >= args.window:
                break
        window = ReplayWindow(chosen)
        cand = load_any(best_path, device).model
        cand.train()
        opt = torch.optim.AdamW(cand.parameters(), lr=args.lr, weight_decay=1e-4)
        scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
        sp_n = args.batch - (int(args.batch * args.supervised_frac) if sup_iter else 0)
        t0, agg = time.time(), np.zeros(3)
        for _ in range(args.steps):
            planes, pol, val = window.batch(rng, sp_n)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                p_loss, v_loss, acc = losses(cand, planes, pol, val, device, soft_policy=True)
                loss = p_loss + v_loss
                if sup_iter:
                    sp_planes, sp_pol, sp_val = next(sup_iter)
                    sp_p, sp_v, _ = losses(cand, sp_planes, sp_pol, sp_val, device)
                    loss = loss + args.supervised_frac * (sp_p + sp_v)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(cand.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            agg += [p_loss.item(), v_loss.item(), acc.item()]
        agg /= args.steps
        cand_path = work / f"candidate_{it:05d}.pt"
        save_checkpoint(cand_path, cand, meta={"stage": "rl", "iteration": it})
        print(f"train: policy {agg[0]:.3f} value {agg[1]:.3f} acc {agg[2]:.3f} "
              f"on {len(window):,} positions ({time.time() - t0:.0f}s)", flush=True)

        # 3. gate
        cand.eval()
        score, wdl = match(Evaluator(cand, best.encoding, device), Evaluator(best.model, best.encoding, device),
                           args.gate_games, args.gate_playouts)
        promoted = score >= args.gate
        print(f"gate: candidate scored {score:.3f} {wdl} (Elo {elo_diff(score):+.0f}) -> "
              f"{'PROMOTED' if promoted else 'kept best'}", flush=True)
        if promoted:
            shutil.copy(cand_path, best_path)
            shutil.copy(cand_path, work / f"best_{it:05d}.pt")
            state["promotions"] += 1
        cand_path.unlink()

        log.writerow([it, st["games"], st["white"], st["black"], st["draws"], st["avg_plies"], st["samples"],
                      round(st["seconds"]), *np.round(agg, 4), round(score, 3), int(promoted)])
        log_file.flush()
        state["iteration"] = it
        state_path.write_text(json.dumps(state))


if __name__ == "__main__":
    main()
