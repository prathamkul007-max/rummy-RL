from __future__ import annotations

from typing import Iterable

import numpy as np

from meldmaster.env import (
    ACTION_DECLARE,
    ACTION_DISCARD_BASE,
    ACTION_DRAW_CLOSED,
    ACTION_DRAW_OPEN,
    RummyEnv,
)
from meldmaster.format import Action, GameHistory


def action_to_index(action: Action) -> int:
    if action.type == "draw_open":
        return ACTION_DRAW_OPEN
    if action.type == "draw_closed":
        return ACTION_DRAW_CLOSED
    if action.type == "discard":
        if action.card is None:
            raise ValueError("discard action must include card index")
        return ACTION_DISCARD_BASE + action.card
    if action.type == "declare":
        return ACTION_DECLARE
    raise ValueError(f"Unknown action type: {action.type}")


def extract_bc_samples(game: GameHistory) -> dict[str, np.ndarray]:
    env = RummyEnv(seed=game.seed)

    observations: list[np.ndarray] = []
    action_masks: list[np.ndarray] = []
    oracles: list[np.ndarray] = []
    actions: list[int] = []
    agent_ids: list[int] = []

    for action in game.actions:
        agent = env.agent_selection
        agent_id = 0 if agent == "player_0" else 1

        obs = env.observe(agent)
        action_idx = action_to_index(action)

        if obs["action_mask"][action_idx] == 0:
            raise ValueError(
                f"Recorded action is illegal during replay: agent={agent}, action={action_idx}"
            )

        observations.append(obs["observation"].copy())
        action_masks.append(obs["action_mask"].copy())
        oracles.append(obs["oracle"])
        actions.append(action_idx)
        agent_ids.append(agent_id)

        env.step(action_idx)

    outcomes = np.empty(len(agent_ids), dtype=np.float32)
    for i, aid in enumerate(agent_ids):
        if aid == 0:
            outcomes[i] = game.result
        else:
            outcomes[i] = -game.result

    if not observations:
        return {
            "observations": np.empty((0, 367), dtype=np.float32),
            "action_masks": np.empty((0, 55), dtype=np.int8),
            "oracles": np.empty((0, 104), dtype=np.float32),
            "actions": np.empty((0,), dtype=np.int64),
            "agent_ids": np.empty((0,), dtype=np.int8),
            "outcomes": np.empty((0,), dtype=np.float32),
        }

    return {
        "observations": np.stack(observations).astype(np.float32, copy=False),
        "action_masks": np.stack(action_masks).astype(np.int8, copy=False),
        "oracles": np.stack(oracles),
        "actions": np.asarray(actions, dtype=np.int64),
        "agent_ids": np.asarray(agent_ids, dtype=np.int8),
        "outcomes": outcomes,
    }


def extract_bc_samples_many(games: Iterable[GameHistory]) -> dict[str, np.ndarray]:
    all_obs: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []
    all_oracles: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    all_agent_ids: list[np.ndarray] = []
    all_outcomes: list[np.ndarray] = []

    for game in games:
        batch = extract_bc_samples(game)
        if batch["actions"].size == 0:
            continue
        all_obs.append(batch["observations"])
        all_masks.append(batch["action_masks"])
        all_oracles.append(batch["oracles"])
        all_actions.append(batch["actions"])
        all_agent_ids.append(batch["agent_ids"])
        all_outcomes.append(batch["outcomes"])

    if not all_actions:
        return {
            "observations": np.empty((0, 367), dtype=np.float32),
            "action_masks": np.empty((0, 55), dtype=np.int8),
            "oracles": np.empty((0, 104), dtype=np.float32),
            "actions": np.empty((0,), dtype=np.int64),
            "agent_ids": np.empty((0,), dtype=np.int8),
            "outcomes": np.empty((0,), dtype=np.float32),
        }

    return {
        "observations": np.concatenate(all_obs, axis=0),
        "action_masks": np.concatenate(all_masks, axis=0),
        "oracles": np.concatenate(all_oracles, axis=0),
        "actions": np.concatenate(all_actions, axis=0),
        "agent_ids": np.concatenate(all_agent_ids, axis=0),
        "outcomes": np.concatenate(all_outcomes, axis=0),
    }
