from __future__ import annotations

import abc
import csv
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np
from tqdm import tqdm

from meldmaster.agents.mindist_agent import MinDistAgent
from meldmaster.agents.mindistopp_agent import MinDistOppAgent
from meldmaster.agents.mindistscore_agent import MinDistScoreAgent
from meldmaster.agents.minscore_agent import MinScoreAgent
from meldmaster.agents.minscoreopp_agent import MinScoreOppAgent
from meldmaster.agents.random_agent import RandomAgent

AGENT_MAP: dict[str, type] = {
    "RandomAgent": RandomAgent,
    "MinScoreAgent": MinScoreAgent,
    "MinScoreOppAgent": MinScoreOppAgent,
    "MinDistAgent": MinDistAgent,
    "MinDistScoreAgent": MinDistScoreAgent,
    "MinDistOppAgent": MinDistOppAgent,
}


def score_ci95(wins: float, draws: float, games: int) -> float:
    if games <= 1:
        return 0.0
    ex = (wins + 0.5 * draws) / games
    ex2 = (wins + 0.25 * draws) / games
    var = max(0.0, ex2 - ex * ex)
    se = math.sqrt(var / games)
    return 1.96 * se


def aggregate(game_results: list[dict], n_games: int) -> dict:
    wins = sum(r["won"] for r in game_results)
    losses = sum(r["lost"] for r in game_results)
    draws = sum(r["draw"] for r in game_results)
    timeouts = sum(r["timeout"] for r in game_results)
    total_steps = sum(r["steps"] for r in game_results)
    fm = [r for r in game_results if r["a_is_p0"]]
    sm = [r for r in game_results if not r["a_is_p0"]]
    total = max(n_games, 1)

    a_times_ns = [t for r in game_results for t in r["a_step_times_ns"]]
    b_times_ns = [t for r in game_results for t in r["b_step_times_ns"]]

    def _mean_ms(ts: list[int]) -> float:
        return float(np.mean(ts)) / 1e6 if ts else 0.0

    def _std_ms(ts: list[int]) -> float:
        return float(np.std(ts)) / 1e6 if ts else 0.0

    return {
        "games": total,
        "wins": float(wins),
        "losses": float(losses),
        "draws": float(draws),
        "win_rate": wins / total,
        "loss_rate": losses / total,
        "draw_rate": draws / total,
        "score_rate": (wins + 0.5 * draws) / total,
        "score_ci95": score_ci95(wins, draws, total),
        "avg_steps": total_steps / total,
        "timeout_rate": timeouts / total,
        "first_mover_win_rate": sum(r["won"] for r in fm) / max(len(fm), 1),
        "second_mover_win_rate": sum(r["won"] for r in sm) / max(len(sm), 1),
        "first_mover_games": float(len(fm)),
        "second_mover_games": float(len(sm)),
        "agent_act_mean_ms": round(_mean_ms(a_times_ns), 4),
        "agent_act_std_ms": round(_std_ms(a_times_ns), 4),
        "opponent_act_mean_ms": round(_mean_ms(b_times_ns), 4),
        "opponent_act_std_ms": round(_std_ms(b_times_ns), 4),
    }


STAT_CSV_FIELDS: list[str] = [
    "games",
    "win_rate",
    "loss_rate",
    "draw_rate",
    "score_rate",
    "score_ci95",
    "avg_steps",
    "timeout_rate",
    "first_mover_win_rate",
    "second_mover_win_rate",
    "first_mover_games",
    "second_mover_games",
    "agent_act_mean_ms",
    "agent_act_std_ms",
    "opponent_act_mean_ms",
    "opponent_act_std_ms",
]


class _BaseEvaluator(abc.ABC):

    @staticmethod
    def _run_matchup(
        tasks: list[tuple],
        play_fn,
        pool: mp.Pool | None,
        n_games: int,
        desc: str,
        workers: int,
        chunksize: int = 8,
    ) -> list[dict]:
        game_results: list[dict] = []
        with tqdm(total=n_games, desc=desc, unit="game", leave=False) as pbar:
            if workers == 1 or pool is None:
                for task in tasks:
                    game_results.append(play_fn(task))
                    pbar.update(1)
            else:
                for r in pool.imap_unordered(play_fn, tasks, chunksize=chunksize):
                    game_results.append(r)
                    pbar.update(1)
        return game_results

    @staticmethod
    def write_csv(path: str, rows: list[dict], fields: list[str]) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"\n[saved] {out}")

    @abc.abstractmethod
    def run(self) -> list[dict]:
        ...
