from __future__ import annotations

import numpy as np

from meldmaster._numba_core import _enumerate_melds
from meldmaster.types import NUM_RANKS, NUM_SUITS, NUM_CARDS


def _deadwood_value(card_index: int) -> int:
    rank = card_index % NUM_RANKS
    if rank == 0 or rank >= 9:
        return 10
    return rank + 1


def compute_meld_structure(hand: list[int], wildcard_rank: int) -> dict:
    n = len(hand)
    hand_arr = np.array(hand, dtype=np.int32)
    has_wildcard = wildcard_rank >= 0

    melds3_mask, melds3_pure, _, n3, melds4_mask, melds4_pure, _, n4 = _enumerate_melds(
        hand_arr, n, wildcard_rank, has_wildcard
    )

    used_mask = 0
    chosen_melds: list[tuple] = []
    for i in range(n4):
        m = int(melds4_mask[i])
        if m & used_mask == 0:
            chosen_melds.append((4, m, bool(melds4_pure[i])))
            used_mask |= m
    for i in range(n3):
        m = int(melds3_mask[i])
        if m & used_mask == 0:
            chosen_melds.append((3, m, bool(melds3_pure[i])))
            used_mask |= m

    meld_cards = np.zeros(NUM_CARDS, dtype=bool)
    n_complete_melds = len(chosen_melds)
    has_pure_seq = False
    for _size, mask, pure in chosen_melds:
        if pure:
            has_pure_seq = True
        for pos in range(n):
            if mask & (1 << pos):
                meld_cards[hand[pos]] = True

    uncovered: list[int] = []
    dw = 0
    for pos in range(n):
        if not (used_mask & (1 << pos)):
            ci = hand[pos]
            uncovered.append(ci)
            dw += _deadwood_value(ci)

    partials: list[tuple] = []
    partial_meld_cards = np.zeros(NUM_CARDS, dtype=bool)
    for i in range(len(uncovered)):
        ci = uncovered[i]
        si, ri = divmod(ci, NUM_RANKS)
        for j in range(i + 1, len(uncovered)):
            cj = uncovered[j]
            sj, rj = divmod(cj, NUM_RANKS)
            if si == sj:
                diff = abs(ri - rj)
                if diff == 1 or diff == 2:
                    partials.append(("seq", (ci, cj), si, min(ri, rj), max(ri, rj)))
                elif {ri, rj} == {0, 12}:
                    partials.append(("seq", (ci, cj), si, 0, 12))
                elif {ri, rj} == {0, 11}:
                    partials.append(("seq", (ci, cj), si, 0, 11))
            if ri == rj and si != sj:
                partials.append(("set", (ci, cj), ri, si, sj))
    for partial in partials:
        for c in partial[1]:
            partial_meld_cards[c] = True

    return {
        "meld_cards_mask":    meld_cards,
        "n_complete_melds":   n_complete_melds,
        "has_pure_seq":       has_pure_seq,
        "partial_meld_cards": partial_meld_cards,
        "n_partial_melds":    len(partials),
        "uncovered_cards":    uncovered,
        "partials":           partials,
        "meld_deadwood":      dw,
    }


def compute_live_outs(
    partials: list,
    hand_set: set[int],
    cards_seen: set[int],
) -> tuple[np.ndarray, int]:
    live_outs = np.zeros(NUM_CARDS, dtype=bool)
    for partial in partials:
        ptype = partial[0]
        if ptype == "seq":
            _, _, suit, rmin, rmax = partial
            candidates = []
            if rmin > 0:
                candidates.append(suit * NUM_RANKS + rmin - 1)
            if rmax < NUM_RANKS - 1:
                candidates.append(suit * NUM_RANKS + rmax + 1)
            if rmax - rmin == 2:
                candidates.append(suit * NUM_RANKS + rmin + 1)
            if rmin == 0 and rmax == 12:
                candidates.append(suit * NUM_RANKS + 11)
            elif rmin == 0 and rmax == 11:
                candidates.append(suit * NUM_RANKS + 12)
            for c in candidates:
                if 0 <= c < NUM_CARDS and c not in hand_set and c not in cards_seen:
                    live_outs[c] = True
        elif ptype == "set":
            _, _, rank, s1, s2 = partial
            for s in range(NUM_SUITS):
                if s != s1 and s != s2:
                    c = s * NUM_RANKS + rank
                    if c not in hand_set and c not in cards_seen:
                        live_outs[c] = True
    return live_outs, int(live_outs.sum())


def meld_deadwood(hand: list[int], wildcard_rank: int) -> int:
    return compute_meld_structure(hand, wildcard_rank)["meld_deadwood"]


def compute_hand_features(
    hand: list[int],
    wildcard_rank: int,
    cards_seen: set[int],
) -> dict:
    ms = compute_meld_structure(hand, wildcard_rank)
    hand_set = set(hand)
    live_outs, n_live_outs = compute_live_outs(ms["partials"], hand_set, cards_seen)
    return {
        "meld_cards_mask":    ms["meld_cards_mask"],
        "live_outs_mask":     live_outs,
        "partial_meld_cards": ms["partial_meld_cards"],
        "n_complete_melds":   ms["n_complete_melds"],
        "has_pure_seq":       ms["has_pure_seq"],
        "n_live_outs":        n_live_outs,
        "n_partial_melds":    ms["n_partial_melds"],
    }
