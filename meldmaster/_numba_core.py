from __future__ import annotations

import numpy as np
from numba import njit

NUM_RANKS = 13


@njit(cache=True)
def _insertion_sort(arr, n):
    for i in range(1, n):
        key = arr[i]
        j = i - 1
        while j >= 0 and arr[j] > key:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key


@njit(cache=True)
def _is_pure_sequence_fast(ranks, n):
    consec = True
    for i in range(1, n):
        if ranks[i] - ranks[i - 1] != 1:
            consec = False
            break
    if consec:
        return True
    if ranks[0] == 0 and ranks[n - 1] == 12:
        high = np.empty(n, dtype=np.int32)
        for i in range(n):
            if ranks[i] == 0:
                high[i] = 13
            else:
                high[i] = ranks[i]
        _insertion_sort(high, n)
        consec2 = True
        for i in range(1, n):
            if high[i] - high[i - 1] != 1:
                consec2 = False
                break
        return consec2
    return False


@njit(cache=True)
def _can_fill_run(sr, n_sr, wildcards, total):
    gaps = 0
    for i in range(1, n_sr):
        g = sr[i] - sr[i - 1] - 1
        if g < 0:
            return False
        gaps += g
    if gaps > wildcards:
        return False
    span = sr[n_sr - 1] - sr[0] + 1
    return span + (wildcards - gaps) == total


@njit(cache=True)
def _is_sequence_fast(suits, ranks, n_nat, n_wild):
    if n_nat + n_wild < 3:
        return False
    if n_nat == 0:
        return False
    s0 = suits[0]
    for i in range(1, n_nat):
        if suits[i] != s0:
            return False
    sorted_ranks = np.empty(n_nat, dtype=np.int32)
    for i in range(n_nat):
        sorted_ranks[i] = ranks[i]
    _insertion_sort(sorted_ranks, n_nat)
    for i in range(1, n_nat):
        if sorted_ranks[i] == sorted_ranks[i - 1]:
            return False
    total = n_nat + n_wild
    if _can_fill_run(sorted_ranks, n_nat, n_wild, total):
        return True
    has_ace = False
    for i in range(n_nat):
        if sorted_ranks[i] == 0:
            has_ace = True
            break
    if has_ace:
        high = np.empty(n_nat, dtype=np.int32)
        for i in range(n_nat):
            if sorted_ranks[i] == 0:
                high[i] = 13
            else:
                high[i] = sorted_ranks[i]
        _insertion_sort(high, n_nat)
        if _can_fill_run(high, n_nat, n_wild, total):
            return True
    return False


@njit(cache=True)
def _is_set_fast(suits, ranks, n_nat, n_wild, group_size):
    if n_nat == 0:
        return False
    if group_size < 3 or group_size > 4:
        return False
    r0 = ranks[0]
    for i in range(1, n_nat):
        if ranks[i] != r0:
            return False
    for i in range(n_nat):
        for j in range(i + 1, n_nat):
            if suits[i] == suits[j]:
                return False
    return True


@njit(cache=True)
def _check_group(card_indices, n_cards, wildcard_rank, has_wildcard):
    suits = np.empty(n_cards, dtype=np.int32)
    ranks = np.empty(n_cards, dtype=np.int32)
    n_wild = 0
    n_nat = 0
    for i in range(n_cards):
        ci = card_indices[i]
        s = ci // NUM_RANKS
        r = ci % NUM_RANKS
        if has_wildcard and r == wildcard_rank:
            n_wild += 1
        else:
            suits[n_nat] = s
            ranks[n_nat] = r
            n_nat += 1
    if n_nat == 0:
        return 0, 0, 0
    group_size = n_nat + n_wild
    is_pure = 0
    if n_wild == 0 and n_nat >= 3:
        all_same_suit = True
        for i in range(1, n_nat):
            if suits[i] != suits[0]:
                all_same_suit = False
                break
        if all_same_suit:
            sr = np.empty(n_nat, dtype=np.int32)
            for i in range(n_nat):
                sr[i] = ranks[i]
            _insertion_sort(sr, n_nat)
            no_dup = True
            for i in range(1, n_nat):
                if sr[i] == sr[i - 1]:
                    no_dup = False
                    break
            if no_dup:
                if _is_pure_sequence_fast(sr, n_nat):
                    is_pure = 1
    if _is_sequence_fast(suits, ranks, n_nat, n_wild):
        return 1, is_pure, 1
    if _is_set_fast(suits, ranks, n_nat, n_wild, group_size):
        return 1, 0, 0
    return 0, 0, 0


@njit(cache=True)
def _enumerate_melds(hand, n, wildcard_rank, has_wildcard):
    max3 = 400
    max4 = 1050
    melds3_mask = np.empty(max3, dtype=np.int32)
    melds3_pure = np.empty(max3, dtype=np.int32)
    melds3_seq = np.empty(max3, dtype=np.int32)
    melds4_mask = np.empty(max4, dtype=np.int32)
    melds4_pure = np.empty(max4, dtype=np.int32)
    melds4_seq = np.empty(max4, dtype=np.int32)
    n3 = 0
    n4 = 0
    group = np.empty(4, dtype=np.int32)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                group[0] = hand[i]
                group[1] = hand[j]
                group[2] = hand[k]
                valid, pure, seq = _check_group(group, 3, wildcard_rank, has_wildcard)
                if valid:
                    mask = (1 << i) | (1 << j) | (1 << k)
                    melds3_mask[n3] = mask
                    melds3_pure[n3] = pure
                    melds3_seq[n3] = seq
                    n3 += 1
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                for l in range(k + 1, n):
                    group[0] = hand[i]
                    group[1] = hand[j]
                    group[2] = hand[k]
                    group[3] = hand[l]
                    valid, pure, seq = _check_group(group, 4, wildcard_rank, has_wildcard)
                    if valid:
                        mask = (1 << i) | (1 << j) | (1 << k) | (1 << l)
                        melds4_mask[n4] = mask
                        melds4_pure[n4] = pure
                        melds4_seq[n4] = seq
                        n4 += 1
    return melds3_mask, melds3_pure, melds3_seq, n3, melds4_mask, melds4_pure, melds4_seq, n4


@njit(cache=True)
def _has_exact_cover(m3_mask, m3_pure, m3_seq, n3, m4_mask, m4_pure, m4_seq, n4, full_mask):
    for i4 in range(n4):
        m4 = m4_mask[i4]
        p4 = m4_pure[i4]
        s4 = m4_seq[i4]
        remain = full_mask ^ m4
        for ia in range(n3):
            m3a = m3_mask[ia]
            if m3a & remain != m3a:
                continue
            p3a = m3_pure[ia]
            s3a = m3_seq[ia]
            remain_a = remain ^ m3a
            for ib in range(ia + 1, n3):
                m3b = m3_mask[ib]
                if m3b & remain_a != m3b:
                    continue
                p3b = m3_pure[ib]
                s3b = m3_seq[ib]
                remain_b = remain_a ^ m3b
                for ic in range(ib + 1, n3):
                    if m3_mask[ic] != remain_b:
                        continue
                    p3c = m3_pure[ic]
                    s3c = m3_seq[ic]
                    has_pure = p4 or p3a or p3b or p3c
                    n_seq = s4 + s3a + s3b + s3c
                    if has_pure and n_seq >= 2:
                        return True
    return False


@njit(cache=True)
def jit_is_valid_declaration(hand, wildcard_rank, has_wildcard):
    m3_mask, m3_pure, m3_seq, n3, m4_mask, m4_pure, m4_seq, n4 = _enumerate_melds(
        hand, 13, wildcard_rank, has_wildcard
    )
    if n4 == 0 or n3 < 3:
        return False
    full = (1 << 13) - 1
    return _has_exact_cover(m3_mask, m3_pure, m3_seq, n3, m4_mask, m4_pure, m4_seq, n4, full)


@njit(cache=True)
def jit_find_valid_discard(hand, wildcard_rank, has_wildcard):
    m3_mask, m3_pure, m3_seq, n3, m4_mask, m4_pure, m4_seq, n4 = _enumerate_melds(
        hand, 14, wildcard_rank, has_wildcard
    )
    if n4 == 0 or n3 < 3:
        return -1
    full_14 = (1 << 14) - 1
    for discard_pos in range(14):
        discard_bit = 1 << discard_pos
        f3_mask = np.empty(n3, dtype=np.int32)
        f3_pure = np.empty(n3, dtype=np.int32)
        f3_seq = np.empty(n3, dtype=np.int32)
        fn3 = 0
        for idx in range(n3):
            if not (m3_mask[idx] & discard_bit):
                f3_mask[fn3] = m3_mask[idx]
                f3_pure[fn3] = m3_pure[idx]
                f3_seq[fn3] = m3_seq[idx]
                fn3 += 1
        if fn3 < 3:
            continue
        f4_mask = np.empty(n4, dtype=np.int32)
        f4_pure = np.empty(n4, dtype=np.int32)
        f4_seq = np.empty(n4, dtype=np.int32)
        fn4 = 0
        for idx in range(n4):
            if not (m4_mask[idx] & discard_bit):
                f4_mask[fn4] = m4_mask[idx]
                f4_pure[fn4] = m4_pure[idx]
                f4_seq[fn4] = m4_seq[idx]
                fn4 += 1
        if fn4 == 0:
            continue
        target = full_14 ^ discard_bit
        if _has_exact_cover(f3_mask, f3_pure, f3_seq, fn3, f4_mask, f4_pure, f4_seq, fn4, target):
            return hand[discard_pos]
    return -1


@njit(cache=True)
def _card_value_from_index(ci):
    rank = ci % NUM_RANKS
    if rank == 0:
        return 10
    if rank >= 9:
        return 10
    return rank + 1


@njit(cache=True)
def jit_minscore(hand, wildcard_rank, has_wildcard):
    full = (1 << 13) - 1
    values = np.empty(13, dtype=np.int32)
    for i in range(13):
        values[i] = _card_value_from_index(hand[i])
    deadwood_of = np.zeros(full + 1, dtype=np.int32)
    for i in range(13):
        bit = 1 << i
        for mask in range(full + 1):
            if mask & bit:
                deadwood_of[mask] = deadwood_of[mask ^ bit] + values[i]
    m3_mask, m3_pure, m3_seq, n3, m4_mask, m4_pure, m4_seq, n4 = _enumerate_melds(
        hand, 13, wildcard_rank, has_wildcard
    )
    n_melds = n3 + n4
    if n_melds == 0:
        return deadwood_of[full]
    all_meld_masks = np.empty(n_melds, dtype=np.int32)
    for i in range(n3):
        all_meld_masks[i] = m3_mask[i]
    for i in range(n4):
        all_meld_masks[n3 + i] = m4_mask[i]
    dp = np.copy(deadwood_of)
    for mask in range(1, full + 1):
        for mi in range(n_melds):
            m = all_meld_masks[mi]
            if (mask & m) == m:
                remaining = mask ^ m
                candidate = dp[remaining]
                if candidate < dp[mask]:
                    dp[mask] = candidate
                    if dp[mask] == 0:
                        break
    return dp[full]


@njit(cache=True)
def jit_minscore_best10(hand14, wildcard_rank, has_wildcard):
    vals14 = np.empty(14, dtype=np.int32)
    for i in range(14):
        vals14[i] = _card_value_from_index(hand14[i])
    full14 = (1 << 14) - 1
    deadwood14 = np.zeros(full14 + 1, dtype=np.int32)
    for i in range(14):
        bit = 1 << i
        for mask in range(full14 + 1):
            if mask & bit:
                deadwood14[mask] = deadwood14[mask ^ bit] + vals14[i]
    m3, _, _, n3, m4, _, _, n4 = _enumerate_melds(hand14, 14, wildcard_rank, has_wildcard)
    n_melds = n3 + n4
    all_masks14 = np.empty(n_melds, dtype=np.int32)
    for i in range(n3):
        all_masks14[i] = m3[i]
    for i in range(n4):
        all_masks14[n3 + i] = m4[i]
    best_score = 9999
    best_card = hand14[0]
    dp = np.empty(full14 + 1, dtype=np.int32)
    filtered = np.empty(n_melds, dtype=np.int32)
    for drop_pos in range(14):
        drop_bit = 1 << drop_pos
        full13_in_14 = full14 ^ drop_bit
        nf = 0
        for mi in range(n_melds):
            if not (all_masks14[mi] & drop_bit):
                filtered[nf] = all_masks14[mi]
                nf += 1
        for mask in range(full14 + 1):
            if not (mask & drop_bit):
                dp[mask] = deadwood14[mask]
        for mask in range(1, full14 + 1):
            if mask & drop_bit:
                continue
            for mi in range(nf):
                m = filtered[mi]
                if (mask & m) == m:
                    remaining = mask ^ m
                    if dp[remaining] < dp[mask]:
                        dp[mask] = dp[remaining]
                        if dp[mask] == 0:
                            break
        s = dp[full13_in_14]
        if s < best_score:
            best_score = s
            best_card = hand14[drop_pos]
    return best_score, best_card


SUPER_SENTINEL = 99


@njit(cache=True)
def _popcount(x):
    c = 0
    while x:
        c += x & 1
        x >>= 1
    return c


@njit(cache=True)
def _can_fill_run_bounded(sr, n_sr, wildcards, total):
    if n_sr == 0:
        return wildcards >= total and total >= 3
    gaps = 0
    for i in range(1, n_sr):
        g = sr[i] - sr[i - 1] - 1
        if g < 0:
            return False
        gaps += g
    if gaps > wildcards:
        return False
    span = sr[n_sr - 1] - sr[0] + 1
    if span + (wildcards - gaps) != total:
        return False
    surplus = wildcards - gaps
    max_left = sr[0]
    max_right = 12 - sr[n_sr - 1]
    return surplus <= max_left + max_right


@njit(cache=True)
def _check_group_super(card_indices, n_cards, wildcard_rank, has_wildcard):
    suits = np.empty(n_cards, dtype=np.int32)
    ranks = np.empty(n_cards, dtype=np.int32)
    n_wild = 0
    n_super = 0
    n_nat = 0
    for i in range(n_cards):
        ci = card_indices[i]
        if ci == SUPER_SENTINEL:
            n_super += 1
            continue
        s = ci // NUM_RANKS
        r = ci % NUM_RANKS
        if has_wildcard and r == wildcard_rank:
            n_wild += 1
        else:
            suits[n_nat] = s
            ranks[n_nat] = r
            n_nat += 1
    group_size = n_nat + n_wild + n_super
    if group_size < 3:
        return 0, 0, 0
    if n_nat == 0:
        return 1, 1, 1
    total_flex = n_wild + n_super
    all_same_suit = True
    s0 = suits[0]
    for i in range(1, n_nat):
        if suits[i] != s0:
            all_same_suit = False
            break
    is_pure = 0
    if all_same_suit:
        sorted_ranks = np.empty(n_nat, dtype=np.int32)
        for i in range(n_nat):
            sorted_ranks[i] = ranks[i]
        _insertion_sort(sorted_ranks, n_nat)
        no_dup = True
        for i in range(1, n_nat):
            if sorted_ranks[i] == sorted_ranks[i - 1]:
                no_dup = False
                break
        if no_dup:
            if n_wild == 0:
                if _can_fill_run_bounded(sorted_ranks, n_nat, n_super, group_size):
                    is_pure = 1
            if _can_fill_run_bounded(sorted_ranks, n_nat, total_flex, group_size):
                return 1, is_pure, 1
            has_ace = False
            for i in range(n_nat):
                if sorted_ranks[i] == 0:
                    has_ace = True
                    break
            if has_ace:
                high = np.empty(n_nat, dtype=np.int32)
                for i in range(n_nat):
                    if sorted_ranks[i] == 0:
                        high[i] = 13
                    else:
                        high[i] = sorted_ranks[i]
                _insertion_sort(high, n_nat)
                if n_wild == 0:
                    if _can_fill_run_bounded(high, n_nat, n_super, group_size):
                        is_pure = 1
                if _can_fill_run_bounded(high, n_nat, total_flex, group_size):
                    return 1, is_pure, 1
    r0 = ranks[0]
    all_same_rank = True
    for i in range(1, n_nat):
        if ranks[i] != r0:
            all_same_rank = False
            break
    if all_same_rank and group_size <= 4:
        no_dup_suit = True
        for i in range(n_nat):
            for j in range(i + 1, n_nat):
                if suits[i] == suits[j]:
                    no_dup_suit = False
                    break
            if not no_dup_suit:
                break
        if no_dup_suit:
            return 1, 0, 0
    return 0, 0, 0


@njit(cache=True)
def _enumerate_melds_super(hand, n, wildcard_rank, has_wildcard):
    max3 = 300
    max4 = 750
    melds3_mask = np.empty(max3, dtype=np.int32)
    melds3_pure = np.empty(max3, dtype=np.int32)
    melds3_seq = np.empty(max3, dtype=np.int32)
    melds4_mask = np.empty(max4, dtype=np.int32)
    melds4_pure = np.empty(max4, dtype=np.int32)
    melds4_seq = np.empty(max4, dtype=np.int32)
    n3 = 0
    n4 = 0
    group = np.empty(4, dtype=np.int32)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                group[0] = hand[i]
                group[1] = hand[j]
                group[2] = hand[k]
                valid, pure, seq = _check_group_super(group, 3, wildcard_rank, has_wildcard)
                if valid:
                    mask = (1 << i) | (1 << j) | (1 << k)
                    melds3_mask[n3] = mask
                    melds3_pure[n3] = pure
                    melds3_seq[n3] = seq
                    n3 += 1
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                for l in range(k + 1, n):
                    group[0] = hand[i]
                    group[1] = hand[j]
                    group[2] = hand[k]
                    group[3] = hand[l]
                    valid, pure, seq = _check_group_super(group, 4, wildcard_rank, has_wildcard)
                    if valid:
                        mask = (1 << i) | (1 << j) | (1 << k) | (1 << l)
                        melds4_mask[n4] = mask
                        melds4_pure[n4] = pure
                        melds4_seq[n4] = seq
                        n4 += 1
    return melds3_mask, melds3_pure, melds3_seq, n3, melds4_mask, melds4_pure, melds4_seq, n4


@njit(cache=True)
def _is_valid_declaration_super(hand, wildcard_rank, has_wildcard):
    m3_mask, m3_pure, m3_seq, n3, m4_mask, m4_pure, m4_seq, n4 = _enumerate_melds_super(
        hand, 13, wildcard_rank, has_wildcard
    )
    if n4 == 0 or n3 < 3:
        return False
    full = (1 << 13) - 1
    return _has_exact_cover(m3_mask, m3_pure, m3_seq, n3, m4_mask, m4_pure, m4_seq, n4, full)


@njit(cache=True)
def _try_mindist_d(hand, wildcard_rank, has_wildcard, d):
    modified = np.empty(13, dtype=np.int32)
    full = (1 << 13) - 1
    for replace_mask in range(1, full + 1):
        if _popcount(replace_mask) != d:
            continue
        for i in range(13):
            if replace_mask & (1 << i):
                modified[i] = SUPER_SENTINEL
            else:
                modified[i] = hand[i]
        if _is_valid_declaration_super(modified, wildcard_rank, has_wildcard):
            return True
    return False


@njit(cache=True)
def jit_mindist(hand, wildcard_rank, has_wildcard):
    if jit_is_valid_declaration(hand, wildcard_rank, has_wildcard):
        return 0
    for d in range(1, 10):
        if _try_mindist_d(hand, wildcard_rank, has_wildcard, d):
            return d
    return 10


@njit(cache=True)
def jit_mindist_all14(hand14, wildcard_rank, has_wildcard):
    dists = np.empty(14, dtype=np.int32)
    remaining = np.empty(13, dtype=np.int32)
    for drop_pos in range(14):
        idx = 0
        for j in range(14):
            if j != drop_pos:
                remaining[idx] = hand14[j]
                idx += 1
        dists[drop_pos] = jit_mindist(remaining, wildcard_rank, has_wildcard)
    return dists


@njit(cache=True)
def jit_mindist_best10(hand14, wildcard_rank, has_wildcard):
    best_dist = 99
    best_card = hand14[0]
    remaining = np.empty(13, dtype=np.int32)
    for drop_pos in range(14):
        idx = 0
        for j in range(14):
            if j != drop_pos:
                remaining[idx] = hand14[j]
                idx += 1
        d = jit_mindist(remaining, wildcard_rank, has_wildcard)
        if d < best_dist:
            best_dist = d
            best_card = hand14[drop_pos]
    return best_dist, best_card


def warmup():
    hand13 = np.array([0, 1, 2, 13, 14, 15, 26, 27, 28, 39, 40, 41, 42], dtype=np.int32)
    hand14 = np.array([0, 1, 2, 13, 14, 15, 26, 27, 28, 39, 40, 41, 42, 43], dtype=np.int32)
    jit_is_valid_declaration(hand13, 0, False)
    jit_find_valid_discard(hand14, 0, False)
    jit_minscore(hand13, 0, False)
    jit_minscore_best10(hand14, 0, False)
    jit_mindist(hand13, 0, False)
    jit_mindist_all14(hand14, 0, False)
    jit_mindist_best10(hand14, 0, False)
