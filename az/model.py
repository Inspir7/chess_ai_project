"""Residual policy/value network and checkpoint I/O.

A v2 checkpoint is a dict:
    {"format": "az-v2", "config": {...}, "model_state_dict": ..., "meta": {...}}
so it can be loaded without knowing its size. Anything else is treated as a legacy
(v1) state_dict for models/AlphaZero.py.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from az.encoding import ENCODINGS, NUM_PLANES_V2, POLICY_SIZE


@dataclass
class NetConfig:
    blocks: int = 6
    channels: int = 64
    in_planes: int = NUM_PLANES_V2
    value_hidden: int = 128
    se: bool = True  # squeeze-excitation in each block
    encoding: str = "v2"


class SqueezeExcite(nn.Module):
    def __init__(self, c: int, r: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(c, c // r)
        self.fc2 = nn.Linear(c // r, 2 * c)

    def forward(self, x):
        b, c, _, _ = x.shape
        s = x.mean(dim=(2, 3))
        s = self.fc2(F.relu(self.fc1(s)))
        w, bias = s.split(c, dim=1)
        return x * torch.sigmoid(w)[:, :, None, None] + bias[:, :, None, None]


class ResBlock(nn.Module):
    def __init__(self, c: int, se: bool):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)
        self.se = SqueezeExcite(c) if se else nn.Identity()

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.se(self.bn2(self.conv2(y)))
        return F.relu(x + y)


class ChessNet(nn.Module):
    def __init__(self, cfg: NetConfig | None = None):
        super().__init__()
        self.cfg = cfg or NetConfig()
        c = self.cfg.channels
        self.stem = nn.Sequential(
            nn.Conv2d(self.cfg.in_planes, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU()
        )
        self.blocks = nn.Sequential(*[ResBlock(c, self.cfg.se) for _ in range(self.cfg.blocks)])
        # Policy: 73 move-type planes per from-square -> 4672 logits (plane * 64 + square)
        self.policy = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(), nn.Conv2d(c, 73, 1)
        )
        self.value_conv = nn.Sequential(nn.Conv2d(c, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU())
        self.value_fc = nn.Sequential(
            nn.Linear(32 * 64, self.cfg.value_hidden), nn.ReLU(), nn.Linear(self.cfg.value_hidden, 1), nn.Tanh()
        )

    def forward(self, x):
        x = self.blocks(self.stem(x))
        policy = self.policy(x).flatten(1)
        value = self.value_fc(self.value_conv(x).flatten(1))
        return policy, value


assert POLICY_SIZE == 73 * 64


# ------------------------------------------------------------------ checkpoints
def save_checkpoint(path, model: ChessNet, meta: dict | None = None, optimizer=None, extra: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "format": "az-v2",
        "config": asdict(model.cfg),
        "model_state_dict": model.state_dict(),
        "meta": meta or {},
    }
    if optimizer is not None:
        ckpt["optimizer_state_dict"] = optimizer.state_dict()
    if extra:
        ckpt.update(extra)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(path)  # atomic: a crash never leaves a half-written checkpoint


@dataclass
class LoadedModel:
    model: nn.Module
    encoding: type
    config: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    raw: dict | None = None


def load_any(path, device="cpu") -> LoadedModel:
    """Load a v2 checkpoint or a legacy v1 state_dict, in eval mode."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model weights not found at {path}. Put a checkpoint there or set CHESS_AI_MODEL to its path."
        )
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and ckpt.get("format") == "az-v2":
        cfg = NetConfig(**ckpt["config"])
        model = ChessNet(cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return LoadedModel(model, ENCODINGS[cfg.encoding], ckpt["config"], ckpt.get("meta", {}), ckpt)

    from models.AlphaZero import AlphaZeroModel

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        ckpt = ckpt["model_state_dict"]
    model = AlphaZeroModel().to(device)
    model.load_state_dict(ckpt)
    model.eval()
    return LoadedModel(model, ENCODINGS["v1"], {"encoding": "v1"}, {})
