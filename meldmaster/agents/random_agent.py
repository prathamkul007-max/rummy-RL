from __future__ import annotations

import numpy as np

from meldmaster.agents.base import BaseAgent


class RandomAgent(BaseAgent):

    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def act(self, observation: dict[str, np.ndarray]) -> int:
        mask = observation["action_mask"]
        legal = np.where(mask)[0]
        return int(self._rng.choice(legal))
