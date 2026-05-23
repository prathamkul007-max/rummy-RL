from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from meldmaster.agents.obs_utils import ACTION_DISCARD_BASE, card_value_from_index


class BaseAgent(ABC):

    @abstractmethod
    def act(self, observation: dict[str, np.ndarray]) -> int:
        ...

    def observe(self, observation: dict[str, np.ndarray], reward: float, done: bool) -> None:
        pass

    def reset(self) -> None:
        pass

    @staticmethod
    def _fallback_discard(mask: np.ndarray, hand: list[int]) -> int:
        best_action = ACTION_DISCARD_BASE + hand[0]
        best_val = -1
        for ci in hand:
            a = ACTION_DISCARD_BASE + ci
            if mask[a]:
                v = card_value_from_index(ci)
                if v > best_val:
                    best_val = v
                    best_action = a
        return best_action
