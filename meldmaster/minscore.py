from __future__ import annotations

from typing import Sequence

import numpy as np

from meldmaster._numba_core import jit_minscore


def minscore(hand_indices: Sequence[int], wildcard_rank: int | None) -> int:
    if len(hand_indices) != 13:
        raise ValueError(f"Expected 13 cards, got {len(hand_indices)}")
    hand = np.array(hand_indices, dtype=np.int32)
    has_wc = wildcard_rank is not None
    wc = wildcard_rank if has_wc else 0
    return int(jit_minscore(hand, wc, has_wc))
