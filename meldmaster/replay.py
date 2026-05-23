from __future__ import annotations

from pathlib import Path

from meldmaster.env import (
    ACTION_DECLARE,
    ACTION_DISCARD_BASE,
    ACTION_DRAW_CLOSED,
    ACTION_DRAW_OPEN,
    RummyEnv,
)
from meldmaster.format import GameHistory, load_games
from meldmaster.types import card_from_index


def replay_game(game: GameHistory, verbose: bool = False) -> RummyEnv:
    env = RummyEnv(seed=game.seed)

    _verify_initial_state(env, game)

    if verbose:
        print(f"=== Replaying game (seed={game.seed}, wildcard_rank={game.wildcard_rank}) ===")
        print(f"P0 hand: {_format_cards(game.p0_hand)}")
        print(f"P1 hand: {_format_cards(game.p1_hand)}")
        print(f"Open: {card_from_index(game.open_card)}")
        print(f"Wildcard: {card_from_index(game.wildcard_card)}")
        print()

    for i, action in enumerate(game.actions):
        agent = env.agent_selection
        action_idx = _action_to_index(action, env)

        if verbose:
            turn = i // 2 + 1
            phase = "draw" if i % 2 == 0 else "discard"
            print(f"Turn {turn} ({agent}, {phase}): {action}")

        try:
            env.step(action_idx)
        except Exception as e:
            raise ValueError(
                f"Failed to replay action {i} ({action}) for {agent}: {e}"
            ) from e

    if verbose:
        print()
        print(f"Game ended: result={game.result}")
        winner = "P0" if game.result == 1.0 else "P1" if game.result == -1.0 else "Draw"
        print(f"Winner: {winner}")

    return env


def replay_from_file(
    path: str | Path,
    game_idx: int = 0,
    verbose: bool = False,
) -> RummyEnv:
    games = load_games(path, game_idx=game_idx if Path(path).suffix == ".rummyb" else None)
    if game_idx >= len(games):
        raise ValueError(f"Game index {game_idx} out of range (total: {len(games)})")

    game = games[game_idx]
    return replay_game(game, verbose=verbose)


def verify_game(game: GameHistory) -> tuple[bool, str]:
    try:
        env = replay_game(game, verbose=False)

        if not all(env.terminations.values()):
            return False, "Game did not terminate"

        if game.result == 1.0:
            expected_rewards = {"player_0": 1.0, "player_1": -1.0}
        elif game.result == -1.0:
            expected_rewards = {"player_0": -1.0, "player_1": 1.0}
        else:
            expected_rewards = {"player_0": 0.0, "player_1": 0.0}

        for agent, expected_reward in expected_rewards.items():
            if abs(env.rewards[agent] - expected_reward) > 1e-6:
                return False, f"Reward mismatch for {agent}: {env.rewards[agent]} != {expected_reward}"

        return True, "Valid"

    except Exception as e:
        return False, str(e)


def _verify_initial_state(env: RummyEnv, game: GameHistory) -> None:
    for i, agent in enumerate(env.agents):
        expected_hand = game.p0_hand if i == 0 else game.p1_hand
        actual_hand = sorted(env._hands[agent])
        expected_hand = sorted(expected_hand)
        if actual_hand != expected_hand:
            raise ValueError(
                f"Hand mismatch for {agent}: {_format_cards(actual_hand)} != {_format_cards(expected_hand)}"
            )

    if env._wildcard_rank != game.wildcard_rank:
        raise ValueError(
            f"Wildcard mismatch: {env._wildcard_rank} != {game.wildcard_rank}"
        )

    if env._open_pile[0] != game.open_card:
        raise ValueError(
            f"Open pile mismatch: {card_from_index(env._open_pile[0])} != {card_from_index(game.open_card)}"
        )


def _action_to_index(action, env: RummyEnv) -> int:
    if action.type == "draw_open":
        return ACTION_DRAW_OPEN
    elif action.type == "draw_closed":
        return ACTION_DRAW_CLOSED
    elif action.type == "discard":
        return ACTION_DISCARD_BASE + action.card
    elif action.type == "declare":
        return ACTION_DECLARE
    else:
        raise ValueError(f"Unknown action type: {action.type}")


def _format_cards(cards: list[int]) -> str:
    return " ".join(str(card_from_index(c)) for c in cards)
