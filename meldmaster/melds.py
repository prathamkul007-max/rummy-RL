from __future__ import annotations

from typing import Sequence

import numpy as np

from meldmaster._numba_core import (
    jit_find_valid_discard,
    jit_is_valid_declaration,
)
from meldmaster.types import Card, NUM_RANKS

PARTITION_SIZES: tuple[int, ...] = (4, 3, 3, 3)
_FULL_13 = (1 << 13) - 1
_FULL_14 = (1 << 14) - 1


def _is_pure_sequence_fast(ranks: list[int]) -> bool:
    n = len(ranks)
    if all(ranks[i] - ranks[i - 1] == 1 for i in range(1, n)):
        return True
    if ranks[0] == 0 and ranks[-1] == 12:
        high = sorted(r if r != 0 else 13 for r in ranks)
        return all(high[i] - high[i - 1] == 1 for i in range(1, n))
    return False


def _is_sequence_fast(suits: list[int], ranks: list[int], n_wild: int) -> bool:
    n_nat = len(suits)
    if n_nat + n_wild < 3:
        return False
    if n_nat == 0:
        return False

    s0 = suits[0]
    if any(s != s0 for s in suits):
        return False

    sorted_ranks = sorted(ranks)
    if len(set(sorted_ranks)) != n_nat:
        return False

    total = n_nat + n_wild
    if _can_fill_run(sorted_ranks, n_wild, total):
        return True
    if 0 in sorted_ranks:
        high = sorted(r if r != 0 else 13 for r in sorted_ranks)
        if _can_fill_run(high, n_wild, total):
            return True
    return False


def _can_fill_run(sr: list[int], wildcards: int, total: int) -> bool:
    gaps = 0
    for i in range(1, len(sr)):
        g = sr[i] - sr[i - 1] - 1
        if g < 0:
            return False
        gaps += g
    if gaps > wildcards:
        return False
    span = sr[-1] - sr[0] + 1
    return span + (wildcards - gaps) == total


def _is_set_fast(suits: list[int], ranks: list[int], n_wild: int, group_size: int) -> bool:
    n_nat = len(suits)
    if n_nat == 0:
        return False
    if group_size < 3 or group_size > 4:
        return False
    r0 = ranks[0]
    if any(r != r0 for r in ranks):
        return False
    if len(set(suits)) != n_nat:
        return False
    return True


def _check_group(card_indices: tuple[int, ...] | list[int], wildcard_rank: int | None) -> tuple[bool, bool, bool]:
    suits: list[int] = []
    ranks: list[int] = []
    n_wild = 0
    for ci in card_indices:
        s = ci // NUM_RANKS
        r = ci % NUM_RANKS
        if wildcard_rank is not None and r == wildcard_rank:
            n_wild += 1
        else:
            suits.append(s)
            ranks.append(r)

    n_nat = len(suits)
    if n_nat == 0:
        return False, False, False

    group_size = n_nat + n_wild
    is_pure = False
    if n_wild == 0 and n_nat >= 3:
        if len(set(suits)) == 1:
            sr = sorted(ranks)
            if len(set(sr)) == n_nat:
                is_pure = _is_pure_sequence_fast(sr)

    if _is_sequence_fast(suits, ranks, n_wild):
        return True, is_pure, True

    if _is_set_fast(suits, ranks, n_wild, group_size):
        return True, False, False

    return False, False, False


def _enumerate_melds(
    hand: list[int], wildcard_rank: int | None, n: int
) -> tuple[list[int], list[int], list[int], list[int], list[int], list[int]]:
    melds3_mask: list[int] = []
    melds3_pure: list[int] = []
    melds3_seq: list[int] = []
    melds4_mask: list[int] = []
    melds4_pure: list[int] = []
    melds4_seq: list[int] = []

    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                valid, pure, seq = _check_group(
                    (hand[i], hand[j], hand[k]), wildcard_rank
                )
                if valid:
                    mask = (1 << i) | (1 << j) | (1 << k)
                    melds3_mask.append(mask)
                    melds3_pure.append(1 if pure else 0)
                    melds3_seq.append(1 if seq else 0)

    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                for l in range(k + 1, n):
                    valid, pure, seq = _check_group(
                        (hand[i], hand[j], hand[k], hand[l]), wildcard_rank
                    )
                    if valid:
                        mask = (1 << i) | (1 << j) | (1 << k) | (1 << l)
                        melds4_mask.append(mask)
                        melds4_pure.append(1 if pure else 0)
                        melds4_seq.append(1 if seq else 0)

    return melds3_mask, melds3_pure, melds3_seq, melds4_mask, melds4_pure, melds4_seq


def _has_exact_cover(
    melds3_mask: list[int],
    melds3_pure: list[int],
    melds3_seq: list[int],
    n3: int,
    melds4_mask: list[int],
    melds4_pure: list[int],
    melds4_seq: list[int],
    n4: int,
    full_mask: int,
) -> bool:
    for i4 in range(n4):
        m4 = melds4_mask[i4]
        p4 = melds4_pure[i4]
        s4 = melds4_seq[i4]
        remain = full_mask ^ m4
        for ia in range(n3):
            m3a = melds3_mask[ia]
            if m3a & remain != m3a:
                continue
            p3a = melds3_pure[ia]
            s3a = melds3_seq[ia]
            remain_a = remain ^ m3a
            for ib in range(ia + 1, n3):
                m3b = melds3_mask[ib]
                if m3b & remain_a != m3b:
                    continue
                p3b = melds3_pure[ib]
                s3b = melds3_seq[ib]
                remain_b = remain_a ^ m3b
                for ic in range(ib + 1, n3):
                    if melds3_mask[ic] != remain_b:
                        continue
                    p3c = melds3_pure[ic]
                    s3c = melds3_seq[ic]
                    has_pure = p4 or p3a or p3b or p3c
                    n_seq = s4 + s3a + s3b + s3c
                    if has_pure and n_seq >= 2:
                        return True
    return False


def is_valid_declaration(
    hand_indices: Sequence[int], wildcard_rank: int | None
) -> bool:
    if len(hand_indices) != 13:
        return False
    hand = np.array(hand_indices, dtype=np.int32)
    has_wc = wildcard_rank is not None
    wc = wildcard_rank if has_wc else 0
    return jit_is_valid_declaration(hand, wc, has_wc)


def find_valid_discard(
    hand_indices: list[int], wildcard_rank: int | None
) -> int | None:
    if len(hand_indices) != 14:
        return None
    hand = np.array(hand_indices, dtype=np.int32)
    has_wc = wildcard_rank is not None
    wc = wildcard_rank if has_wc else 0
    result = jit_find_valid_discard(hand, wc, has_wc)
    return result if result >= 0 else None


def can_declare(hand_indices: list[int], wildcard_rank: int | None) -> bool:
    return find_valid_discard(hand_indices, wildcard_rank) is not None


def is_pure_sequence(cards: Sequence[Card]) -> bool:
    if len(cards) < 3:
        return False
    suits = {c.suit for c in cards}
    if len(suits) != 1:
        return False
    ranks = sorted(c.rank for c in cards)
    return _is_pure_sequence_fast(ranks)


def is_sequence_with_wildcards(
    cards: Sequence[Card], wildcard_rank: int | None
) -> bool:
    if len(cards) < 3:
        return False
    suits_l: list[int] = []
    ranks_l: list[int] = []
    n_wild = 0
    for c in cards:
        if wildcard_rank is not None and c.rank == wildcard_rank:
            n_wild += 1
        else:
            suits_l.append(int(c.suit))
            ranks_l.append(int(c.rank))
    return _is_sequence_fast(suits_l, ranks_l, n_wild)


def is_set(cards: Sequence[Card], wildcard_rank: int | None) -> bool:
    if len(cards) < 3 or len(cards) > 4:
        return False
    suits_l: list[int] = []
    ranks_l: list[int] = []
    n_wild = 0
    for c in cards:
        if wildcard_rank is not None and c.rank == wildcard_rank:
            n_wild += 1
        else:
            suits_l.append(int(c.suit))
            ranks_l.append(int(c.rank))
    if not suits_l:
        return False
    return _is_set_fast(suits_l, ranks_l, n_wild, len(cards))


def is_valid_meld(cards: Sequence[Card], wildcard_rank: int | None) -> bool:
    return is_sequence_with_wildcards(cards, wildcard_rank) or is_set(cards, wildcard_rank)
