"""Replay buffer for RL self-play samples.

Policies are stored sparsely (indices + probabilities of the moves MCTS visited),
because a dense 4,672-float vector per position needs about 19 KB, which adds up
to tens of GB at the buffer sizes used for RL.
"""
import random
from collections import deque

import numpy as np
import torch

from training.move_encoding import get_total_move_count


class ReplayBuffer:
    """
    Stores (state, policy, value) tuples.
      state:  (15, 8, 8) array (an (8, 8, 15) array is transposed on the way in)
      policy: dense vector of length TOTAL_MOVES
      value:  float (None is treated as 0.0)

    API: push, sample, sample_as_tensors, clear, __len__.
    """

    def __init__(self, max_size: int = 50000):
        self.max_size = max_size
        self.total_moves = get_total_move_count()
        self.buffer = deque(maxlen=max_size)

    @staticmethod
    def _to_numpy(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def push(self, state, policy_vector, value):
        state = self._to_numpy(state).astype(np.float32, copy=False)
        if state.ndim == 3 and state.shape[-1] == 15 and state.shape[0] != 15:
            state = state.transpose(2, 0, 1)
        state = np.ascontiguousarray(state, dtype=np.float32)

        policy = self._to_numpy(policy_vector).astype(np.float32, copy=False).reshape(-1)
        idx = np.flatnonzero(policy).astype(np.int32)
        probs = policy[idx].astype(np.float32)

        v = 0.0 if value is None else float(value)
        self.buffer.append((state, idx, probs, v))

    def _densify(self, idx, probs):
        p = np.zeros(self.total_moves, dtype=np.float32)
        p[idx] = probs
        return p

    def sample(self, batch_size):
        """Return (states, policies, values): lists of tensors and a (B, 1) value tensor."""
        if not self.buffer:
            return [], [], torch.zeros((0, 1))
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states = [torch.from_numpy(s) for s, _, _, _ in batch]
        policies = [torch.from_numpy(self._densify(i, p)) for _, i, p, _ in batch]
        values = torch.tensor([v for _, _, _, v in batch], dtype=torch.float32).unsqueeze(1)
        return states, policies, values

    def sample_as_tensors(self, batch_size: int, device=None):
        states_list, policies_list, values = self.sample(batch_size)
        states = torch.stack(states_list).float()
        policies = torch.stack(policies_list)
        values = values.view(-1).float()
        if device is not None:
            states, policies, values = states.to(device), policies.to(device), values.to(device)
        return states, policies, values

    def clear(self):
        self.buffer.clear()

    def __len__(self):
        return len(self.buffer)
