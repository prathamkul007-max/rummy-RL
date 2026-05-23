from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time

from tqdm import tqdm

from meldmaster.env import RummyEnv

from _evaluator import AGENT_MAP, STAT_CSV_FIELDS, _BaseEvaluator, aggregate

ALL_AGENTS = list(AGENT_MAP.keys())

CSV_FIELDS = ["agent", "opponent"] + STAT_CSV_FIELDS


def _play_one_game(args: tuple) -> dict:
    agent_a_name, agent_b_name, game_idx, seed, max_steps = args

    env = RummyEnv(seed=seed)
    env.reset()

    a_is_p0 = game_idx % 2 == 0
    p0_name = agent_a_name if a_is_p0 else agent_b_name
    p1_name = agent_b_name if a_is_p0 else agent_a_name

    agent_p0 = AGENT_MAP[p0_name]()
    agent_p1 = AGENT_MAP[p1_name]()

    timing: dict[str, list[int]] = {"player_0": [], "player_1": []}

    steps = 0
    while not all(env.terminations.values()) and steps < max_steps:
        agent_id = env.agent_selection
        obs_dict = env.observe(agent_id)
        actor = agent_p0 if agent_id == "player_0" else agent_p1

        t0 = time.perf_counter_ns()
        action = actor.act(obs_dict)
        t1 = time.perf_counter_ns()
        timing[agent_id].append(t1 - t0)

        env.step(action)
        steps += 1

    timeout = not all(env.terminations.values())
    a_id = "player_0" if a_is_p0 else "player_1"
    b_id = "player_1" if a_is_p0 else "player_0"
    r = env.rewards.get(a_id, 0.0)

    return {
        "won": r > 0,
        "lost": r < 0,
        "draw": r == 0 and not timeout,
        "steps": steps,
        "timeout": timeout,
        "a_is_p0": a_is_p0,
        "a_step_times_ns": timing[a_id],
        "b_step_times_ns": timing[b_id],
    }


class EvalBaselines(_BaseEvaluator):
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args

    def run(self) -> list[dict]:
        args = self.args
        matchups = [(a, b) for a in ALL_AGENTS for b in ALL_AGENTS]
        total_games = len(matchups) * args.games
        rows: list[dict] = []

        print(f"Running {len(matchups)} matchups × {args.games} games = {total_games} games total")
        print(f"Workers: {args.workers}\n")

        with mp.Pool(processes=args.workers) as pool:
            with tqdm(total=total_games, desc="Overall", unit="game") as overall_pbar:
                for matchup_idx, (agent_name, opp_name) in enumerate(matchups):
                    tasks = [
                        (agent_name, opp_name, g,
                         args.seed + matchup_idx * args.games + g, args.max_steps)
                        for g in range(args.games)
                    ]
                    desc = f"{agent_name} vs {opp_name}"
                    game_results = self._run_matchup(
                        tasks, _play_one_game, pool, args.games, desc, args.workers
                    )
                    overall_pbar.update(len(game_results))

                    agg = aggregate(game_results, args.games)
                    row = {
                        "agent": agent_name,
                        "opponent": opp_name,
                        "games": int(agg["games"]),
                        "win_rate": round(agg["win_rate"], 4),
                        "loss_rate": round(agg["loss_rate"], 4),
                        "draw_rate": round(agg["draw_rate"], 4),
                        "score_rate": round(agg["score_rate"], 4),
                        "score_ci95": round(agg["score_ci95"], 6),
                        "avg_steps": round(agg["avg_steps"], 3),
                        "timeout_rate": round(agg["timeout_rate"], 4),
                        "first_mover_win_rate": round(agg["first_mover_win_rate"], 4),
                        "second_mover_win_rate": round(agg["second_mover_win_rate"], 4),
                        "first_mover_games": int(agg["first_mover_games"]),
                        "second_mover_games": int(agg["second_mover_games"]),
                        "agent_act_mean_ms": agg["agent_act_mean_ms"],
                        "agent_act_std_ms": agg["agent_act_std_ms"],
                        "opponent_act_mean_ms": agg["opponent_act_mean_ms"],
                        "opponent_act_std_ms": agg["opponent_act_std_ms"],
                    }
                    rows.append(row)
                    tqdm.write(
                        f"{agent_name:20s} vs {opp_name:20s} | "
                        f"wr={row['win_rate']:.3f} lr={row['loss_rate']:.3f} "
                        f"score={row['score_rate']:.3f} ±{row['score_ci95']:.4f} | "
                        f"act={row['agent_act_mean_ms']:.3f}ms"
                    )

        return rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="6x6 heuristic baseline matrix evaluation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--games", type=int, default=1000, help="Games per matchup")
    p.add_argument("--seed", type=int, default=9999, help="Base random seed")
    p.add_argument("--max-steps", type=int, default=500, help="Max steps per game")
    p.add_argument("--csv", type=str, default="", help="Output CSV path")
    p.add_argument(
        "--workers",
        type=int,
        default=min(32, max(1, os.cpu_count() or 1)),
        help="Parallel worker processes",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ev = EvalBaselines(args)
    rows = ev.run()
    if args.csv:
        ev.write_csv(args.csv, rows, CSV_FIELDS)
    else:
        print("\nNo --csv path given; results not saved.")


if __name__ == "__main__":
    main()
