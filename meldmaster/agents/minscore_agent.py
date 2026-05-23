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
from meldmaster.mindist import minscore_best10
from meldmaster.minscore import minscore


class MinScoreBaseAgent(BaseAgent):

    def _draw(self, obs: np.ndarray, mask: np.ndarray) -> int:
        hand = get_hand_indices(obs)
        wc = get_wildcard_rank(obs)
        score_current = minscore(hand, wc)

        open_card = get_open_pile_card(obs)
        if open_card is not None and mask[ACTION_DRAW_OPEN]:
            hand_with_open = hand + [open_card]
            score_with_open, _ = minscore_best10(hand_with_open, wc)
            if score_with_open < score_current:
                return ACTION_DRAW_OPEN

        if mask[ACTION_DRAW_CLOSED]:
            return ACTION_DRAW_CLOSED
        return ACTION_DRAW_OPEN


class MinScoreAgent(MinScoreBaseAgent):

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
        _, best_discard = minscore_best10(hand, wc)

        action = ACTION_DISCARD_BASE + best_discard
        if mask[action]:
            return action

        return self._fallback_discard(mask, hand)
