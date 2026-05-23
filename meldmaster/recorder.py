from __future__ import annotations

from typing import Any

from meldmaster.env import (
    ACTION_DECLARE,
    ACTION_DISCARD_BASE,
    ACTION_DRAW_CLOSED,
    ACTION_DRAW_OPEN,
    RummyEnv,
)
from meldmaster.format import Action, GameHistory


class RecordingEnv(RummyEnv):

    def __init__(self, seed: int | None = None, **kwargs) -> None:
        self._recording_active = False
        self._recorded_actions: list[Action] = []
        self._initial_seed: int | None = seed
        self._initial_p0_hand: list[int] = []
        self._initial_p1_hand: list[int] = []
        self._initial_open_card: int = 0
        self._initial_wildcard_card: int = 0

        super().__init__(seed=seed, **kwargs)

    def reset(self, seed: int | None = None, options: dict | None = None) -> None:
        super().reset(seed=seed, options=options)

        self._recording_active = True
        self._recorded_actions = []
        self._initial_seed = seed if seed is not None else self._initial_seed

        self._initial_p0_hand = list(self._hands["player_0"])
        self._initial_p1_hand = list(self._hands["player_1"])
        self._initial_open_card = self._open_pile[0]
        self._initial_wildcard_card = self._wildcard_card

    def step(self, action: int) -> None:
        if not self._recording_active:
            super().step(action)
            return

        agent = self.agent_selection
        phase = self._phase[agent]
        hand_before = list(self._hands[agent])

        super().step(action)

        recorded_action = self._record_action(action, phase, agent, hand_before)
        if recorded_action is not None:
            self._recorded_actions.append(recorded_action)

    def _record_action(
        self,
        action: int,
        phase: str,
        agent: str,
        hand_before: list[int],
    ) -> Action | None:
        if phase == "draw":
            if action == ACTION_DRAW_OPEN:
                return Action("draw_open", None)
            elif action == ACTION_DRAW_CLOSED:
                hand_after = self._hands[agent]
                before_set = set(hand_before)
                drawn_cards = [ci for ci in hand_after if ci not in before_set]
                if len(drawn_cards) == 1:
                    return Action("draw_closed", drawn_cards[0])
                return Action("draw_closed", None)
        else:
            if action == ACTION_DECLARE:
                return Action("declare", None)
            else:
                card_idx = action - ACTION_DISCARD_BASE
                return Action("discard", card_idx)

        return None

    def get_history(
        self,
        p0_name: str | None = None,
        p1_name: str | None = None,
        event: str | None = None,
        date: str | None = None,
    ) -> GameHistory:
        if not self._recording_active:
            raise ValueError("Recording not active. Call reset() first.")

        if not all(self.terminations.values()):
            raise ValueError("Game is not finished yet.")

        if self.rewards["player_0"] == 1.0:
            result = 1.0
        elif self.rewards["player_0"] == -1.0:
            result = -1.0
        else:
            result = 0.0

        return GameHistory(
            seed=self._initial_seed or 0,
            wildcard_rank=self._wildcard_rank,
            result=result,
            p0_hand=self._initial_p0_hand,
            p1_hand=self._initial_p1_hand,
            open_card=self._initial_open_card,
            wildcard_card=self._initial_wildcard_card,
            actions=self._recorded_actions,
            p0_name=p0_name,
            p1_name=p1_name,
            event=event,
            date=date,
        )


def record_game(
    env: RummyEnv | RecordingEnv,
    agents: dict[str, Any],
    seed: int | None = None,
    max_steps: int = 500,
    **metadata,
) -> GameHistory:
    if not isinstance(env, RecordingEnv):
        recording_env = RecordingEnv(seed=seed)
    else:
        recording_env = env
        recording_env.reset(seed=seed)

    step = 0
    while not all(recording_env.terminations.values()) and step < max_steps:
        agent = recording_env.agent_selection
        obs = recording_env.observe(agent)
        action = agents[agent].act(obs)
        recording_env.step(action)
        step += 1

    if step >= max_steps:
        raise ValueError(f"Game did not finish in {max_steps} steps")

    return recording_env.get_history(**metadata)


def record_multiple_games(
    num_games: int,
    agent_factory: callable,
    seed_start: int = 0,
    max_steps: int = 500,
    verbose: bool = False,
    **metadata,
) -> list[GameHistory]:
    histories = []

    for i in range(num_games):
        if verbose and i % 10 == 0:
            print(f"Recording game {i+1}/{num_games}...")

        env = RecordingEnv(seed=seed_start + i)
        agents = agent_factory()

        game_metadata = {k: v.format(i=i) if isinstance(v, str) else v for k, v in metadata.items()}

        try:
            history = record_game(env, agents, seed=seed_start + i, max_steps=max_steps, **game_metadata)
            histories.append(history)
        except Exception as e:
            if verbose:
                print(f"Failed to record game {i}: {e}")

    if verbose:
        print(f"Recorded {len(histories)}/{num_games} games successfully")

    return histories
