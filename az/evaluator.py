"""Batched network evaluation restricted to legal moves."""
from __future__ import annotations

import numpy as np
import torch


class Evaluator:
    """Runs the network on many positions at once.

    `evaluate(items)` takes a list of (planes, legal_indices) and returns a list of
    (priors over those legal moves, value for the side to move).
    """

    def __init__(self, model, encoding, device="cpu", use_amp: bool | None = None):
        self.model = model.eval()
        self.encoding = encoding
        self.device = torch.device(device)
        self.use_amp = (self.device.type == "cuda") if use_amp is None else use_amp
        self.positions_evaluated = 0

    @torch.inference_mode()
    def evaluate(self, items):
        if not items:
            return []
        planes = np.stack([p for p, _ in items])
        x = self.encoding.to_tensor(planes, device=self.device)
        with torch.autocast(self.device.type, enabled=self.use_amp):
            logits, values = self.model(x)
        logits = logits.float().cpu().numpy()
        values = values.float().view(-1).cpu().numpy()
        self.positions_evaluated += len(items)

        out = []
        for row, (_, legal_idx), v in zip(logits, items, values):
            if len(legal_idx) == 0:
                out.append((np.zeros(0, dtype=np.float32), float(v)))
                continue
            sel = row[legal_idx]
            sel = np.exp(sel - sel.max())
            out.append(((sel / sel.sum()).astype(np.float32), float(v)))
        return out
