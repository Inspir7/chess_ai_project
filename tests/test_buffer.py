import numpy as np

from training.buffer import ReplayBuffer


def test_buffer_round_trip_and_capacity():
    buf = ReplayBuffer(max_size=3)
    for i in range(5):
        pi = np.zeros(4672, dtype=np.float32)
        pi[i] = 0.75
        pi[100 + i] = 0.25
        buf.push(np.full((8, 8, 15), i, dtype=np.float32), pi, float(i) / 10)
    assert len(buf) == 3

    states, policies, values = buf.sample_as_tensors(3)
    assert states.shape == (3, 15, 8, 8)
    assert policies.shape == (3, 4672)
    assert np.allclose(policies.sum(dim=1).numpy(), 1.0)
    assert sorted(round(v, 1) for v in values.tolist()) == [0.2, 0.3, 0.4]
