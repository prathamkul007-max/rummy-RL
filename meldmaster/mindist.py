from __future__ import annotations

from typing import Sequence

import numpy as np

from meldmaster._numba_core import jit_mindist, jit_mindist_all14, jit_mindist_best10, jit_minscore_best10


def mindist(hand_indices: Sequence[int], wildcard_rank: int | None) -> int:
    if len(hand_indices) != 13:
        raise ValueError(f"Expected 13 cards, got {len(hand_indices)}")
    hand = np.array(hand_indices, dtype=np.int32)
    has_wc = wildcard_rank is not None
    wc = wildcard_rank if has_wc else 0
    return int(jit_mindist(hand, wc, has_wc))


def mindist_all14(hand_indices: Sequence[int], wildcard_rank: int | None) -> np.ndarray:
    if len(hand_indices) != 14:
        raise ValueError(f"Expected 14 cards, got {len(hand_indices)}")
    hand = np.array(hand_indices, dtype=np.int32)
    has_wc = wildcard_rank is not None
    wc = wildcard_rank if has_wc else 0
    return jit_mindist_all14(hand, wc, has_wc)


def mindist_best10(hand_indices: Sequence[int], wildcard_rank: int | None) -> tuple[int, int]:
    if len(hand_indices) != 14:
        raise ValueError(f"Expected 14 cards, got {len(hand_indices)}")
    hand = np.array(hand_indices, dtype=np.int32)
    has_wc = wildcard_rank is not None
    wc = wildcard_rank if has_wc else 0
    dist, card = jit_mindist_best10(hand, wc, has_wc)
    return int(dist), int(card)


def minscore_best10(hand_indices: Sequence[int], wildcard_rank: int | None) -> tuple[int, int]:
    if len(hand_indices) != 14:
        raise ValueError(f"Expected 14 cards, got {len(hand_indices)}")
    hand = np.array(hand_indices, dtype=np.int32)
    has_wc = wildcard_rank is not None
    wc = wildcard_rank if has_wc else 0
    score, card = jit_minscore_best10(hand, wc, has_wc)
    return int(score), int(card)
