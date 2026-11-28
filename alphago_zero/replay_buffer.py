"""Fixed-capacity replay buffer for self-play experiences."""
from __future__ import annotations

import numpy as np


class ReplayBuffer:
    """Stores ``(observation, pi, z)`` samples and supports random sampling.

    Once full, the oldest samples are overwritten (FIFO), matching AlphaGo
    Zero's sliding window over recent self-play games.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.observations = []
        self.policies = []
        self.values = []
        self._size = 0
        self._next = 0

    def __len__(self) -> int:
        return self._size

    def add(self, observation, pi, z) -> None:
        observation = np.asarray(observation, dtype=np.float32)
        pi = np.asarray(pi, dtype=np.float32)
        z = np.float32(z)

        if self._size < self.capacity:
            self.observations.append(observation)
            self.policies.append(pi)
            self.values.append(z)
            self._size += 1
        else:
            i = self._next % self.capacity
            self.observations[i] = observation
            self.policies[i] = pi
            self.values[i] = z
        self._next += 1

    def add_episode(self, episode) -> None:
        """Add a whole episode (a list of ``(observation, pi, z)`` tuples)."""
        for observation, pi, z in episode:
            self.add(observation, pi, z)

    def sample(self, batch_size: int):
        """Sample ``batch_size`` examples as ``(obs, pi, z)`` numpy arrays."""
        indices = np.random.randint(0, self._size, size=batch_size)
        obs = np.stack([self.observations[i] for i in indices])
        pi = np.stack([self.policies[i] for i in indices])
        z = np.stack([self.values[i] for i in indices])
        return obs, pi, z
