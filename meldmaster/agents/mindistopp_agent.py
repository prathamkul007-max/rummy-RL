from __future__ import annotations

import numpy as np

from meldmaster.agents.mindist_agent import MinDistBaseAgent
from meldmaster.agents.obs_utils import (
    ACTION_DECLARE,
    ACTION_DISCARD_BASE,
    card_value_from_index,
    get_hand_indices,
    get_opponent_discards,
    get_opponent_picks,
    get_phase,
    get_wildcard_rank,
    safety_score,
)
from meldmaster.mindist import mindist_all14


class MinDistOppAgent(MinDistBaseAgent):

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
        opp_discards = get_opponent_discards(obs)
        opp_picks = get_opponent_picks(obs)

        dists = mindist_all14(hand, wc)
        best_d = int(dists.min())

        candidates: list[tuple[int, int, int]] = []
        for pos in range(len(hand)):
            if int(dists[pos]) != best_d:
                continue
            ci = hand[pos]
            a = ACTION_DISCARD_BASE + ci
            if not mask[a]:
                continue
            safe = safety_score(ci, opp_discards, opp_picks)
            val = card_value_from_index(ci)
            candidates.append((-safe, -val, ci))

        if candidates:
            candidates.sort()
            return ACTION_DISCARD_BASE + candidates[0][2]

        return self._fallback_discard(mask, hand)
