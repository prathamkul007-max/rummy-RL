from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces

from pettingzoo import AECEnv
from pettingzoo.utils.agent_selector import agent_selector

from meldmaster.deck import Deck
from meldmaster.hand_features import (
    compute_hand_features,
    compute_meld_structure,
    compute_live_outs,
)
from meldmaster.melds import find_valid_discard
from meldmaster.types import NUM_CARDS, NUM_RANKS, NUM_SUITS, card_from_index

ACTION_DRAW_OPEN = 0
ACTION_DRAW_CLOSED = 1
ACTION_DISCARD_BASE = 2
ACTION_DECLARE = 54
NUM_ACTIONS = 55

NUM_CHANNELS = 10
SCALAR_DIM = 7
OBS_DIM = NUM_CHANNELS * NUM_CARDS + SCALAR_DIM
# Privileged info for training only (oracle critic + belief targets): opponent hand, closed deck.
ORACLE_DIM = 2 * NUM_CARDS

_SHAPING_SCALE = 130.0

MAX_TURNS = 100

PLAYERS = ["player_0", "player_1"]
HAND_SIZE = 13


def _card_deadwood(ci: int) -> int:
    rank = ci % 13
    if rank == 0 or rank >= 9:
        return 10
    return rank + 1


def _simple_deadwood(hand: list[int]) -> int:
    return sum(_card_deadwood(ci) for ci in hand)


def _count_partial_pairs(hand: list[int], wildcard_rank: int) -> int:
    count = 0
    n = len(hand)
    for i in range(n):
        si, ri = divmod(hand[i], 13)
        for j in range(i + 1, n):
            sj, rj = divmod(hand[j], 13)
            if si == sj and abs(ri - rj) <= 2 and not (ri == wildcard_rank and rj == wildcard_rank):
                count += 1
            elif ri == rj and si != sj and ri != wildcard_rank:
                count += 1
    return count


def _count_wildcards(hand: list[int], wildcard_rank: int) -> int:
    return sum(1 for ci in hand if ci % 13 == wildcard_rank)


class RummyEnv(AECEnv):

    metadata = {"name": "rummy_v0", "is_parallelizable": False}

    def __init__(self, seed: int | None = None, reward_shaping: bool = True) -> None:
        super().__init__()
        self._reward_shaping = reward_shaping
        self.possible_agents = list(PLAYERS)
        self._rng = np.random.default_rng(seed)

        self.action_spaces = {
            agent: spaces.Discrete(NUM_ACTIONS) for agent in self.possible_agents
        }
        self.observation_spaces = {
            agent: spaces.Dict(
                {
                    "observation": spaces.Box(
                        low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32,
                    ),
                    "action_mask": spaces.MultiBinary(NUM_ACTIONS),
                    # training-only privileged info; agents must not read it at play time
                    "oracle": spaces.MultiBinary(ORACLE_DIM),
                }
            )
            for agent in self.possible_agents
        }

        self.reset()


    def reset(self, seed: int | None = None, options: dict | None = None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self.agents = list(self.possible_agents)
        self._agent_selector = agent_selector(self.agents)
        self.agent_selection = self._agent_selector.reset()

        self.rewards = {a: 0.0 for a in self.agents}
        self._cumulative_rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos: dict[str, dict[str, Any]] = {a: {} for a in self.agents}

        self._deck = Deck(self._rng)

        self._hands: dict[str, list[int]] = {a: [] for a in self.agents}
        for _ in range(HAND_SIZE):
            for agent in self.agents:
                self._hands[agent].append(self._deck.draw())

        self._wildcard_card: int = self._deck.draw()
        self._wildcard_rank: int = card_from_index(self._wildcard_card).rank

        self._open_pile: list[int] = [self._deck.draw()]

        self._my_discards: dict[str, set[int]] = {a: set() for a in self.agents}
        self._opponent_picks: dict[str, set[int]] = {a: set() for a in self.agents}
        self._cards_seen: dict[str, set[int]] = {a: set() for a in self.agents}

        for agent in self.agents:
            self._cards_seen[agent].add(self._wildcard_card)
            self._cards_seen[agent].add(self._open_pile[0])
            self._cards_seen[agent].update(self._hands[agent])

        self._phase: dict[str, str] = {a: "draw" for a in self.agents}
        self._turn_number = 0
        self._game_over = False
        self._declare_cache: dict[str, bool | None] = {a: None for a in self.agents}
        self._declare_discard: dict[str, int | None] = {a: None for a in self.agents}
        self._meld_dw_cache: dict[str, int] = {a: 0 for a in self.agents}
        self._ms_cache: dict[str, dict | None] = {a: None for a in self.agents}

    def observation(self, agent: str) -> dict[str, np.ndarray]:
        return self._build_observation(agent)

    def observe(self, agent: str) -> dict[str, np.ndarray]:
        return self._build_observation(agent)

    def action_space(self, agent: str) -> spaces.Discrete:
        return self.action_spaces[agent]

    def observation_space(self, agent: str) -> spaces.Dict:
        return self.observation_spaces[agent]

    def step(self, action: int) -> None:
        agent = self.agent_selection

        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            return

        self.rewards[agent] = 0.0

        mask = self._action_mask(agent)
        if not mask[action]:
            raise ValueError(
                f"Illegal action {action} for {agent} in phase {self._phase[agent]}. "
                f"Legal actions: {np.where(mask)[0].tolist()}"
            )

        opponent = self._opponent(agent)

        if self._phase[agent] == "draw":
            self._step_draw(agent, action)
        else:
            self._step_discard(agent, action, opponent)

        self._accumulate_rewards()

        if not self._game_over:
            if self._phase[agent] == "draw":
                self.agent_selection = self._agent_selector.next()


    def _step_draw(self, agent: str, action: int) -> None:
        old_dw = self._meld_dw_cache[agent]

        if action == ACTION_DRAW_OPEN:
            card = self._open_pile.pop()
            self._hands[agent].append(card)
            self._opponent_picks[agent].add(card)
            for viewer in self.agents:
                self._cards_seen[viewer].add(card)
        elif action == ACTION_DRAW_CLOSED:
            if self._deck.empty:
                self._end_game_draw()
                return
            card = self._deck.draw()
            self._hands[agent].append(card)
            self._cards_seen[agent].add(card)
        else:
            raise ValueError(f"Invalid draw action: {action}")

        ms = compute_meld_structure(self._hands[agent], self._wildcard_rank)
        self._ms_cache[agent] = ms
        new_dw = ms["meld_deadwood"]
        self._meld_dw_cache[agent] = new_dw
        if self._reward_shaping:
            self.rewards[agent] = (old_dw - new_dw) / _SHAPING_SCALE

        self._phase[agent] = "discard"
        self._declare_cache[agent] = None
        self._declare_discard[agent] = None


    def _step_discard(self, agent: str, action: int, opponent: str) -> None:
        if action == ACTION_DECLARE:
            ci = self._declare_discard.get(agent)
            if ci is None:
                ci = find_valid_discard(self._hands[agent], self._wildcard_rank)
            if ci is not None:
                self._hands[agent].remove(ci)
                self._open_pile.append(ci)
                self._my_discards[agent].add(ci)
                for viewer in self.agents:
                    self._cards_seen[viewer].add(ci)
                self._end_game_win(agent)
            else:
                self._end_game_win(opponent)
            return

        old_dw = self._meld_dw_cache[agent]

        card_idx = action - ACTION_DISCARD_BASE
        if card_idx not in self._hands[agent]:
            raise ValueError(f"Card {card_idx} not in {agent}'s hand")

        self._hands[agent].remove(card_idx)
        self._open_pile.append(card_idx)
        self._my_discards[agent].add(card_idx)
        for viewer in self.agents:
            self._cards_seen[viewer].add(card_idx)

        self._phase[agent] = "draw"
        self._turn_number += 1

        if self._turn_number >= MAX_TURNS:
            self._end_game_draw()
            return

        ms = compute_meld_structure(self._hands[agent], self._wildcard_rank)
        self._ms_cache[agent] = ms
        new_dw = ms["meld_deadwood"]
        self._meld_dw_cache[agent] = new_dw
        if self._reward_shaping:
            self.rewards[agent] = (old_dw - new_dw) / _SHAPING_SCALE


    def _end_game_win(self, winner: str) -> None:
        loser = self._opponent(winner)
        self.rewards[winner] = 1.0
        self.rewards[loser] = -1.0
        self._terminate_all()

    def _end_game_draw(self) -> None:
        for a in self.agents:
            self.rewards[a] = 0.0
        self._terminate_all()

    def _terminate_all(self) -> None:
        self._game_over = True
        for a in self.agents:
            self.terminations[a] = True
        self.agent_selection = self.agents[0]


    def _build_observation(self, agent: str) -> dict[str, np.ndarray]:
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        opponent = self._opponent(agent)

        for ci in self._hands[agent]:
            obs[ci] = 1.0

        base = NUM_CARDS
        if self._open_pile:
            obs[base + self._open_pile[-1]] = 1.0

        base = 2 * NUM_CARDS
        for ci in self._my_discards[agent]:
            obs[base + ci] = 1.0

        base = 3 * NUM_CARDS
        for ci in self._my_discards[opponent]:
            obs[base + ci] = 1.0

        base = 4 * NUM_CARDS
        for ci in self._opponent_picks[opponent]:
            obs[base + ci] = 1.0

        base = 5 * NUM_CARDS
        for suit in range(NUM_SUITS):
            obs[base + suit * NUM_RANKS + self._wildcard_rank] = 1.0

        base = 6 * NUM_CARDS
        for ci in self._cards_seen[agent]:
            obs[base + ci] = 1.0

        ms = self._ms_cache[agent]
        self._ms_cache[agent] = None
        if ms is None:
            ms = compute_meld_structure(self._hands[agent], self._wildcard_rank)
            self._meld_dw_cache[agent] = ms["meld_deadwood"]

        hand_set = set(self._hands[agent])
        live_outs, n_live_outs = compute_live_outs(
            ms["partials"], hand_set, self._cards_seen[agent]
        )

        base = 7 * NUM_CARDS
        obs[base : base + NUM_CARDS] = ms["meld_cards_mask"].astype(np.float32)
        base = 8 * NUM_CARDS
        obs[base : base + NUM_CARDS] = live_outs.astype(np.float32)
        base = 9 * NUM_CARDS
        obs[base : base + NUM_CARDS] = ms["partial_meld_cards"].astype(np.float32)

        s = NUM_CHANNELS * NUM_CARDS
        max_deck = NUM_CARDS - 2 * HAND_SIZE - 2
        obs[s]     = len(self._deck) / max(max_deck, 1)
        obs[s + 1] = self._turn_number / MAX_TURNS
        obs[s + 2] = 0.0 if self._phase[agent] == "draw" else 1.0
        obs[s + 3] = 1.0 if ms["has_pure_seq"] else 0.0
        obs[s + 4] = ms["n_complete_melds"] / 4.0
        obs[s + 5] = n_live_outs / 20.0
        obs[s + 6] = ms["n_partial_melds"] / 20.0

        return {
            "observation": obs,
            "action_mask": self._action_mask(agent),
            "oracle": self._oracle(agent),
        }

    def _oracle(self, agent: str) -> np.ndarray:
        oracle = np.zeros(ORACLE_DIM, dtype=np.float32)
        oracle[self._hands[self._opponent(agent)]] = 1.0
        oracle[NUM_CARDS + np.asarray(self._deck._cards, dtype=np.int64)] = 1.0
        return oracle

    def _action_mask(self, agent: str) -> np.ndarray:
        mask = np.zeros(NUM_ACTIONS, dtype=np.int8)

        if self._game_over or self.terminations[agent]:
            return mask

        if self._phase[agent] == "draw":
            if not self._deck.empty:
                mask[ACTION_DRAW_CLOSED] = 1
            if self._open_pile:
                mask[ACTION_DRAW_OPEN] = 1
            if not mask.any():
                self._end_game_draw()
        else:
            for ci in self._hands[agent]:
                mask[ACTION_DISCARD_BASE + ci] = 1

            if self._declare_cache[agent] is None:
                discard_ci = find_valid_discard(self._hands[agent], self._wildcard_rank)
                self._declare_cache[agent] = discard_ci is not None
                self._declare_discard[agent] = discard_ci
            if self._declare_cache[agent]:
                mask[ACTION_DECLARE] = 1

        return mask


    def _opponent(self, agent: str) -> str:
        return self.agents[1] if agent == self.agents[0] else self.agents[0]

    def _accumulate_rewards(self) -> None:
        for a in self.agents:
            self._cumulative_rewards[a] += self.rewards[a]
