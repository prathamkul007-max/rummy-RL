from __future__ import annotations

import numpy as np
from numpy.random import Generator

from meldmaster.types import NUM_CARDS


class Deck:

    def __init__(self, rng: Generator) -> None:
        self._cards: list[int] = list(range(NUM_CARDS))
        rng.shuffle(self._cards)

    def draw(self) -> int:
        return self._cards.pop()

    def __len__(self) -> int:
        return len(self._cards)

    @property
    def empty(self) -> bool:
        return len(self._cards) == 0
