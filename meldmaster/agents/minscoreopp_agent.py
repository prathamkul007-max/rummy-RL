from __future__ import annotations

import numpy as np

from meldmaster.agents.minscore_agent import MinScoreBaseAgent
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
from meldmaster.minscore import minscore


class MinScoreOppAgent(MinScoreBaseAgent):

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

        candidates: list[tuple[int, int, int, int]] = []
        for ci in hand:
            a = ACTION_DISCARD_BASE + ci
            if not mask[a]:
                continue
            remaining = [c for c in hand if c != ci]
            s = minscore(remaining, wc)
            safe = safety_score(ci, opp_discards, opp_picks)
            val = card_value_from_index(ci)
            candidates.append((s, -safe, val, ci))

        candidates.sort()
        return ACTION_DISCARD_BASE + candidates[0][3]
