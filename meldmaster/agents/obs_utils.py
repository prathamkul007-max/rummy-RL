from __future__ import annotations

import numpy as np

from meldmaster.env import NUM_CHANNELS, SCALAR_DIM

NUM_SUITS = 4
NUM_RANKS = 13
NUM_CARDS = NUM_SUITS * NUM_RANKS
SCALAR_OFFSET = NUM_CHANNELS * NUM_CARDS

CH_MY_HAND = 0
CH_OPEN_PILE_TOP = 1
CH_MY_DISCARDS = 2
CH_OPP_DISCARDS = 3
CH_OPP_PICKS = 4
CH_WILDCARD_MASK = 5
CH_CARDS_SEEN = 6

ACTION_DRAW_OPEN = 0
ACTION_DRAW_CLOSED = 1
ACTION_DISCARD_BASE = 2
ACTION_DECLARE = 54


def _channel_indices(obs: np.ndarray, channel: int) -> list[int]:
    start = channel * NUM_CARDS
    segment = obs[start : start + NUM_CARDS]
    return list(np.where(segment > 0.5)[0])


def get_hand_indices(obs: np.ndarray) -> list[int]:
    return _channel_indices(obs, CH_MY_HAND)


def get_open_pile_card(obs: np.ndarray) -> int | None:
    indices = _channel_indices(obs, CH_OPEN_PILE_TOP)
    return indices[0] if indices else None


def get_wildcard_rank(obs: np.ndarray) -> int:
    indices = _channel_indices(obs, CH_WILDCARD_MASK)
    return indices[0] % NUM_RANKS


def get_opponent_discards(obs: np.ndarray) -> list[int]:
    return _channel_indices(obs, CH_OPP_DISCARDS)


def get_opponent_picks(obs: np.ndarray) -> list[int]:
    return _channel_indices(obs, CH_OPP_PICKS)


def get_phase(obs: np.ndarray) -> str:
    return "draw" if obs[SCALAR_OFFSET + 2] < 0.5 else "discard"


def card_value_from_index(ci: int) -> int:
    rank = ci % NUM_RANKS
    if rank == 0:
        return 10
    if rank >= 9:
        return 10
    return rank + 1


def safety_score(card_idx: int, opp_discards: list[int], opp_picks: list[int]) -> int:
    suit = card_idx // NUM_RANKS
    rank = card_idx % NUM_RANKS
    score = 0

    opp_discard_ranks: set[int] = set()
    opp_discard_sr: set[tuple[int, int]] = set()
    for ci in opp_discards:
        s, r = ci // NUM_RANKS, ci % NUM_RANKS
        opp_discard_ranks.add(r)
        opp_discard_sr.add((s, r))

    opp_pick_ranks: set[int] = set()
    opp_pick_sr: set[tuple[int, int]] = set()
    for ci in opp_picks:
        s, r = ci // NUM_RANKS, ci % NUM_RANKS
        opp_pick_ranks.add(r)
        opp_pick_sr.add((s, r))

    if rank in opp_discard_ranks:
        score += 2
    for dr in (-1, 1):
        nr = rank + dr
        if 0 <= nr <= 12 and (suit, nr) in opp_discard_sr:
            score += 2

    if rank in opp_pick_ranks:
        score -= 3
    for dr in (-1, 1):
        nr = rank + dr
        if 0 <= nr <= 12 and (suit, nr) in opp_pick_sr:
            score -= 3

    return score
