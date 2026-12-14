"""Random-access batches from supervised shards (az.data) and self-play chunks (az.selfplay)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from az.encoding import POLICY_SIZE, unpack_planes


class ShardSet:
    """All shards under a folder, memory-mapped, addressable by a global index."""

    def __init__(self, root: Path):
        self.dirs = sorted(p for p in Path(root).glob("shard_*") if (p / "policy.npy").exists())
        if not self.dirs:
            raise FileNotFoundError(f"No shards found under {root}. Run `python -m az.data ...` first.")
        self.bits = [np.load(d / "bits.npy", mmap_mode="r") for d in self.dirs]
        self.half = [np.load(d / "halfmove.npy", mmap_mode="r") for d in self.dirs]
        self.policy = [np.load(d / "policy.npy", mmap_mode="r") for d in self.dirs]
        self.value = [np.load(d / "value.npy", mmap_mode="r") for d in self.dirs]
        sizes = np.array([len(p) for p in self.policy])
        self.offsets = np.concatenate([[0], np.cumsum(sizes)])
        self.size = int(self.offsets[-1])

    def __len__(self):
        return self.size

    def batch(self, idx: np.ndarray):
        idx = np.sort(idx)
        shard = np.searchsorted(self.offsets, idx, side="right") - 1
        bits, half, pol, val = [], [], [], []
        for s in np.unique(shard):
            local = idx[shard == s] - self.offsets[s]
            bits.append(self.bits[s][local])
            half.append(self.half[s][local])
            pol.append(self.policy[s][local])
            val.append(self.value[s][local])
        planes = unpack_planes(np.concatenate(bits), np.concatenate(half))
        return planes, np.concatenate(pol).astype(np.int64), np.concatenate(val).astype(np.float32)


class RandomBatches(IterableDataset):
    """Endless stream of uniformly sampled batches: (planes uint8, policy index, value)."""

    def __init__(self, root: Path, batch_size: int, seed: int = 0):
        self.root = Path(root)
        self.batch_size = batch_size
        self.seed = seed

    def __iter__(self):
        info = get_worker_info()
        wid = info.id if info else 0
        rng = np.random.default_rng(self.seed + 1000 * wid)
        data = ShardSet(self.root)
        while True:
            planes, pol, val = data.batch(rng.integers(0, len(data), self.batch_size))
            yield torch.from_numpy(planes), torch.from_numpy(pol), torch.from_numpy(val)


def fixed_batches(root: Path, n: int, batch_size: int, seed: int = 123):
    """Deterministic sample for validation."""
    data = ShardSet(root)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(data), size=min(n, len(data)), replace=False)
    for i in range(0, len(idx), batch_size):
        planes, pol, val = data.batch(idx[i : i + batch_size])
        yield torch.from_numpy(planes), torch.from_numpy(pol), torch.from_numpy(val)


# ------------------------------------------------------------------ self-play chunks
def load_selfplay_chunks(files):
    """Concatenate self-play chunk files into (planes uint8, dense policy f32, value f32)."""
    planes, pols, vals = [], [], []
    for f in files:
        d = np.load(f)
        n = len(d["value"])
        dense = np.zeros((n, POLICY_SIZE), dtype=np.float32)
        off = d["pol_off"]
        for i in range(n):
            a, b = off[i], off[i + 1]
            dense[i, d["pol_idx"][a:b]] = d["pol_p"][a:b]
        planes.append(unpack_planes(d["bits"], d["halfmove"]))
        pols.append(dense)
        vals.append(d["value"].astype(np.float32))
    return np.concatenate(planes), np.concatenate(pols), np.concatenate(vals)
