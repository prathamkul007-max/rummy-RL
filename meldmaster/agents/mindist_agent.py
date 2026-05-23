from __future__ import annotations

import numpy as np

from meldmaster.agents.base import BaseAgent
from meldmaster.agents.obs_utils import (
    ACTION_DECLARE,
    ACTION_DISCARD_BASE,
    ACTION_DRAW_CLOSED,
    ACTION_DRAW_OPEN,
    card_value_from_index,
    get_hand_indices,
    get_open_pile_card,
    get_phase,
    get_wildcard_rank,
)
from meldmaster.mindist import mindist, mindist_all14, mindist_best10


class MinDistBaseAgent(BaseAgent):

    def _draw(self, obs: np.ndarray, mask: np.ndarray) -> int:
        hand = get_hand_indices(obs)
        wc = get_wildcard_rank(obs)
        dist_current = mindist(hand, wc)

        open_card = get_open_pile_card(obs)
        if open_card is not None and mask[ACTION_DRAW_OPEN]:
            hand_with_open = hand + [open_card]
            dist_with_open, _ = mindist_best10(hand_with_open, wc)
            if dist_with_open < dist_current:
                return ACTION_DRAW_OPEN

        if mask[ACTION_DRAW_CLOSED]:
            return ACTION_DRAW_CLOSED
        return ACTION_DRAW_OPEN


class MinDistAgent(MinDistBaseAgent):

    def act(self, observation: dict[str, np.ndarray]) -> int:
        obs = observation["observation"]
        mask = observation["action_mask"]
        phase = get_phase(obs)

        if phase == "draw":
            return self._draw(obs, mask)
        return self._discard(obs, mask)

    def _discard(self, obs: np.ndarray, mask: np.ndarray) -> int:
        if mask[ACTION_DECLARE]:
            return ACTION_DECLARE

        hand = get_hand_indices(obs)
        wc = get_wildcard_rank(obs)
        dists = mindist_all14(hand, wc)
        best_d = int(dists.min())

        best_val = -1
        best_action = -1
        for pos in range(len(hand)):
            if int(dists[pos]) != best_d:
                continue
            ci = hand[pos]
            a = ACTION_DISCARD_BASE + ci
            if not mask[a]:
                continue
            v = card_value_from_index(ci)
            if v > best_val:
                best_val = v
                best_action = a

        if best_action >= 0:
            return best_action
        return self._fallback_discard(mask, hand)
