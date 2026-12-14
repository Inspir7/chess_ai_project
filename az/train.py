"""Supervised training on shards built by az.data.

    python -m az.train --data datasets/v2 --out training/v2/supervised.pt --blocks 6 --channels 64 --steps 100000

Writes a v2 checkpoint (see az.model) every --save-every steps and at the end,
plus a CSV log next to it.
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from az.dataset import RandomBatches, fixed_batches
from az.encoding import EncodingV2
from az.model import ChessNet, NetConfig, load_any, save_checkpoint


def losses(model, planes, target, value, device, soft_policy=False):
    x = EncodingV2.to_tensor(planes.to(device, non_blocking=True))
    logits, v = model(x)
    logits = logits.float()
    target = target.to(device, non_blocking=True)
    if soft_policy:  # target is a probability vector (self-play)
        p_loss = -(target * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        acc = (logits.argmax(1) == target.argmax(1)).float().mean()
    else:  # target is the index of the move played (supervised)
        p_loss = F.cross_entropy(logits, target)
        acc = (logits.argmax(1) == target).float().mean()
    v_loss = F.mse_loss(v.float().view(-1), value.to(device, non_blocking=True))
    return p_loss, v_loss, acc


def lr_at(step, total, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return peak * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * t)))


@torch.no_grad()
def validate(model, val_root, device, n=20000, batch=1024):
    model.eval()
    tot = {"policy": 0.0, "value": 0.0, "acc": 0.0}
    k = 0
    for planes, pol, val in fixed_batches(val_root, n, batch):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            p, v, a = losses(model, planes, pol, val, device)
        for key, x in zip(tot, (p, v, a)):
            tot[key] += x.item()
        k += 1
    model.train()
    return {key: x / max(1, k) for key, x in tot.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="folder with train/ and val/ shards")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init", type=Path, default=None, help="start from this v2 checkpoint")
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    if args.init:
        model = load_any(args.init, device).model
    else:
        model = ChessNet(NetConfig(blocks=args.blocks, channels=args.channels)).to(device)
    model.train()
    print(f"model: {sum(p.numel() for p in model.parameters()):,} parameters on {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loader = DataLoader(
        RandomBatches(args.data / "train", args.batch),
        batch_size=None,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    log_path = args.out.with_suffix(".csv")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    log = csv.writer(open(log_path, "a", newline=""))
    log.writerow(["step", "lr", "policy", "value", "acc", "val_policy", "val_value", "val_acc", "pos_per_s"])

    t0, seen = time.time(), 0
    run = {"policy": 0.0, "value": 0.0, "acc": 0.0}
    it = iter(loader)
    for step in range(args.steps):
        lr = lr_at(step, args.steps, args.lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        planes, pol, val = next(it)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            p_loss, v_loss, acc = losses(model, planes, pol, val, device)
            loss = p_loss + args.value_weight * v_loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()

        seen += len(val)
        for k, x in zip(run, (p_loss, v_loss, acc)):
            run[k] += x.item()
        last = step + 1 == args.steps
        if (step + 1) % args.log_every == 0 or last:
            n = args.log_every if not last else (step % args.log_every) + 1
            rate = seen / (time.time() - t0)
            vm = validate(model, args.data / "val", device) if ((step + 1) % args.save_every == 0 or last) else {}
            print(
                f"step {step + 1:>7} lr {lr:.2e} policy {run['policy'] / n:.3f} value {run['value'] / n:.3f} "
                f"acc {run['acc'] / n:.3f} {rate:,.0f} pos/s"
                + (f" | val policy {vm['policy']:.3f} value {vm['value']:.3f} acc {vm['acc']:.3f}" if vm else ""),
                flush=True,
            )
            log.writerow([step + 1, lr, run["policy"] / n, run["value"] / n, run["acc"] / n,
                          vm.get("policy"), vm.get("value"), vm.get("acc"), round(rate)])
            run = {k: 0.0 for k in run}
        if (step + 1) % args.save_every == 0 or last:
            save_checkpoint(args.out, model, meta={"stage": "supervised", "steps": step + 1, "data": str(args.data)},
                            optimizer=opt)
            print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
